<#
.SYNOPSIS
Run remote GPU verification on Google Colab via google-colab-cli.

.NOTES
Unsupported on native Windows by Google's Colab CLI, which supports Linux
and macOS only. On Windows, prefer running scripts/remote_check/colab.sh
inside WSL unless you have a supported setup.
#>

param(
    [switch]$Quick,
    [string]$Gpu = "T4"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command colab -ErrorAction SilentlyContinue)) {
    Write-Error (@(
        "'colab' command not found on PATH."
        "Note: Google's Colab CLI supports Linux and macOS only (use scripts/remote_check/colab.sh in WSL on Windows)."
        "On a supported OS, install with: uv tool install google-colab-cli"
        "Then sign in before running the remote check."
    ) -join "`n")
    exit 1
}

$pythonExe = $null
$pythonPrefix = @()
if (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonExe = "python"
}
elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
    $pythonExe = "python3"
}
elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonExe = "py"
    $pythonPrefix = @("-3")
}
else {
    Write-Error "Python interpreter ('python', 'python3', or 'py') not found on PATH."
    exit 1
}

function Invoke-Python {
    param([string[]]$Arguments)
    & $pythonExe @pythonPrefix @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE"
    }
}

try {
    Invoke-Python @("-m", "build", "--version") | Out-Null
}
catch {
    Write-Error "Python 'build' module is missing. Install it with: pip install build"
    exit 1
}

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$sessionName = "reapoch-check"
$dateTag = Get-Date -Format "yyyyMMdd-HHmmss"
$outZip = ".\remote-check-results-$dateTag.zip"
$outDir = ".\remote-check-results-$dateTag"

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("reapoch-check-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$sessionActive = $false
$newSucceeded = $false
$jobRc = 0
$dlRc = 0

try {
    $distDir = Join-Path $tmpDir "dist"
    New-Item -ItemType Directory -Path $distDir -Force | Out-Null

    Write-Host "Building wheel into temporary staging directory..."
    Invoke-Python @("-m", "build", "--wheel", "--outdir", $distDir, $repoRoot)

    $wheelFile = Get-ChildItem -Path $distDir -Filter "*.whl" | Select-Object -First 1
    if (-not $wheelFile) {
        throw "Wheel build produced no .whl file in $distDir"
    }
    $wheelName = $wheelFile.Name

    Write-Host "Packing examples/ into examples.zip..."
    $zipScript = @'
from pathlib import Path
import sys, zipfile
src = Path(sys.argv[1])
out = Path(sys.argv[2])
root = src.parent
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(src.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            zf.write(p, arcname=p.relative_to(root).as_posix())
'@
    $examplesZip = Join-Path $tmpDir "examples.zip"
    Invoke-Python @("-c", $zipScript, (Join-Path $repoRoot "examples"), $examplesZip)

    Write-Host "Writing remote job configuration..."
    $cfgScript = @'
import json, sys
cfg = {
    "work": "/content/reapoch_check/work",
    "out": "/content/reapoch_check/results.zip",
    "wheel": f"/content/reapoch_check/{sys.argv[2]}",
    "examples_zip": "/content/reapoch_check/examples.zip",
    "backend": "cuda",
    "quick": sys.argv[3] == "True",
}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as h:
    json.dump(cfg, h, indent=2)
    h.write("\n")
'@
    $configJson = Join-Path $tmpDir "config.json"
    Invoke-Python @("-c", $cfgScript, $configJson, $wheelName, [string]$Quick.IsPresent)

    Write-Host "Starting Colab session '$sessionName' (GPU: $Gpu)..."
    $sessionActive = $true
    & colab new -s $sessionName --gpu $Gpu
    if ($LASTEXITCODE -ne 0) {
        throw "colab new failed with exit code $LASTEXITCODE"
    }
    $newSucceeded = $true

    Write-Host "Preparing /content/reapoch_check directory on Colab..."
    "import os; os.makedirs('/content/reapoch_check', exist_ok=True)" | & colab exec -s $sessionName
    if ($LASTEXITCODE -ne 0) {
        throw "colab exec mkdir failed with exit code $LASTEXITCODE"
    }

    Write-Host "Uploading wheel, examples.zip, and config.json..."
    & colab upload -s $sessionName $wheelFile.FullName "/content/reapoch_check/$wheelName"
    if ($LASTEXITCODE -ne 0) { throw "colab upload wheel failed ($LASTEXITCODE)" }
    & colab upload -s $sessionName $examplesZip "/content/reapoch_check/examples.zip"
    if ($LASTEXITCODE -ne 0) { throw "colab upload examples.zip failed ($LASTEXITCODE)" }
    & colab upload -s $sessionName $configJson "/content/reapoch_check/config.json"
    if ($LASTEXITCODE -ne 0) { throw "colab upload config.json failed ($LASTEXITCODE)" }

    Write-Host "Running remote verification job..."
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & colab exec -s $sessionName --timeout 0 -f (Join-Path $PSScriptRoot "job.py")
    $jobRc = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    Write-Host "Downloading results archive to $outZip..."
    $ErrorActionPreference = "Continue"
    & colab download -s $sessionName "/content/reapoch_check/results.zip" $outZip
    $dlRc = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    if ($dlRc -eq 0 -and (Test-Path -LiteralPath $outZip)) {
        Write-Host ""
        Write-Host "Results saved to $outZip"
        Write-Host ""
        Write-Host "Next commands to unpack, import bundles, and compare locally:"
        Write-Host "  Expand-Archive -Path $outZip -DestinationPath $outDir"
        Write-Host "  Get-ChildItem -Path $outDir\bundles -Filter *.ttrun.zip | ForEach-Object { tt import `$_.FullName }"
        Write-Host "  tt compare cuda-seed0 cuda-seed1 cuda-seed2"
    }
    else {
        Write-Warning "Could not download /content/reapoch_check/results.zip (exit $dlRc)."
    }
}
finally {
    if ($sessionActive) {
        Write-Host "Stopping Colab session '$sessionName'..."
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & colab stop -s $sessionName
        $stopRc = $LASTEXITCODE
        $ErrorActionPreference = $prevPref
        if ($stopRc -eq 0) {
            Write-Host "Confirmed: Colab session '$sessionName' stopped and GPU runtime released."
        }
        elseif ($newSucceeded) {
            Write-Warning "Failed to stop session '$sessionName'; run 'colab stop -s $sessionName' manually."
        }
    }
    if (Test-Path -LiteralPath $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# `colab exec` can end with 0 for a job that failed: job.py ends by raising SystemExit in the
# kernel, which the tool does not pass on. The job's own summary therefore has the last word,
# and an archive without one is not taken for a success. The Python has no double quotes,
# which Windows PowerShell 5.1 would strip from a native command's argument.
if ($jobRc -eq 0 -and $dlRc -eq 0) {
    $summaryScript = @'
import json, sys, zipfile
try:
    with zipfile.ZipFile(sys.argv[1]) as archive:
        summary = json.loads(archive.read('summary.json'))
    failed = [str(s.get('name')) for s in summary.get('steps') or [] if not s.get('passed')]
    passed = bool(summary.get('passed'))
except (OSError, KeyError, ValueError, AttributeError, zipfile.BadZipFile) as error:
    sys.exit(f'Error: no readable summary in the results archive ({error}); not a success.')
if not passed:
    sys.exit('Error: the check failed on Colab' + (': ' + ', '.join(failed) if failed else '') + '.')
'@
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $pythonExe @pythonPrefix -c $summaryScript $outZip
    if ($LASTEXITCODE -ne 0) { $jobRc = 1 }
    $ErrorActionPreference = $prevPref
}

if ($jobRc -ne 0) { exit $jobRc }
if ($dlRc -ne 0) { exit $dlRc }
