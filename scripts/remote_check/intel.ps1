<#
.SYNOPSIS
Checks Reapoch on a Windows PC with an Intel GPU: makes a Python environment in
this folder with the XPU build of PyTorch, runs a short check on the GPU, and
leaves results.zip here.

.NOTES
Run from the folder that holds this script, one reapoch-*.whl, examples.zip
and job.py:
  powershell -ExecutionPolicy Bypass -File .\intel.ps1

It needs no administrator rights, never installs a driver, and writes only
inside this folder.
#>

$ErrorActionPreference = "Stop"

if ([System.Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    [Console]::Error.WriteLine("This check is for Windows.")
    exit 2
}

$arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($arch -ne "AMD64") {
    [Console]::Error.WriteLine("This needs 64-bit Windows (AMD64); PyTorch XPU wheels are not published for this architecture.")
    exit 2
}

function Get-IntelGpuProblem {
    # The lines to print when none of the display adapters will do, and nothing otherwise.
    param([object[]]$Controllers)
    $intelGpus = @($Controllers | Where-Object { $_.Name -match "Intel" })
    if ($intelGpus.Count -eq 0) {
        $foundNames = ($Controllers | ForEach-Object { $_.Name } | Where-Object { $_ }) -join ", "
        if (-not $foundNames) { $foundNames = "none" }
        return "No Intel GPU found (Win32_VideoController names: $foundNames)."
    }
    # Intel's discrete and data-centre GPUs, by the names Windows gives them: Arc, and Data
    # Center GPU Flex and Max. Arc also covers the integrated Arc graphics of Core Ultra
    # processors. Turning UHD and Iris graphics away here saves downloading several GB of
    # PyTorch before finding out that they are not supported. intel.sh accepts the same
    # names, and REAPOCH_ANY_INTEL_GPU=1 lets through a GPU that they miss.
    $supported = @($intelGpus | Where-Object { $_.Name -match '\b(Arc|DG2|Battlemage|Data Center GPU|Ponte Vecchio)\b' })
    if ($supported.Count -gt 0 -or $env:REAPOCH_ANY_INTEL_GPU -eq "1") {
        return
    }
    $intelNames = ($intelGpus | ForEach-Object { $_.Name }) -join "; "
    "Found $intelNames, which this check does not support: it needs an Intel Arc or Data Center GPU, and integrated UHD and Iris graphics are not supported."
    "If this is an Arc or Data Center GPU that Windows names otherwise, run this first, then the script again:  `$env:REAPOCH_ANY_INTEL_GPU = '1'"
}

$problem = @(Get-IntelGpuProblem @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue))
if ($problem.Count -gt 0) {
    $problem | ForEach-Object { [Console]::Error.WriteLine($_) }
    exit 2
}

$winRoot = if ($env:SystemRoot) { $env:SystemRoot } else { "C:\Windows" }
$zeLoader = Join-Path (Join-Path $winRoot "System32") "ze_loader.dll"
$hasLevelZero = (Test-Path -LiteralPath $zeLoader) -or [bool](Get-Command "ze_loader.dll" -ErrorAction SilentlyContinue)
if (-not $hasLevelZero) {
    [Console]::Error.WriteLine("Warning: Intel Level Zero runtime (ze_loader.dll) was not found.")
    [Console]::Error.WriteLine("Install Intel's graphics driver 32.0.101.9033 or newer before running XPU training (this script never installs drivers).")
}

$kit = (Get-Location).Path
# Everything downloaded or configured stays in this folder, so deleting it removes it all.
$env:UV_CACHE_DIR = Join-Path $kit ".uv-cache"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $kit ".uv-python"
$env:PIP_CACHE_DIR = Join-Path $kit ".pip-cache"
$env:XDG_CACHE_HOME = Join-Path $kit ".cache"
$env:PYTHONNOUSERSITE = "1"
$env:TT_HOME = Join-Path $kit ".tt-home"
$env:TT_CONFIG_DIR = Join-Path $kit ".tt-config"
# Removed, not set empty. tt reads an empty TT_PROJECT_DIR as "no project settings" and a
# missing one as "the tt.toml in this folder, or above it up to the top of a git checkout",
# and Windows PowerShell 5.1 cannot set a variable empty (`$env:X = ''` removes it), so
# intel.sh removes it too, and the two scripts agree. job.py turns project settings off for
# everything it runs.
Remove-Item -LiteralPath Env:TT_PROJECT_DIR -ErrorAction SilentlyContinue

$wheels = @(Get-ChildItem -LiteralPath $kit -Filter "reapoch-*.whl" -File)
if (
    $wheels.Count -ne 1 -or
    -not (Test-Path -LiteralPath (Join-Path $kit "examples.zip") -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $kit "job.py") -PathType Leaf)
) {
    [Console]::Error.WriteLine("Put exactly one reapoch wheel, examples.zip and job.py in this folder beside intel.ps1, then run it again.")
    exit 2
}
$wheel = $wheels[0].FullName

function Find-SuitablePython {
    $candidates = @()
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $candidates += ,@("python", @())
    }
    if (Get-Command python3 -ErrorAction SilentlyContinue) {
        $candidates += ,@("python3", @())
    }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $candidates += ,@("py", @("-3"))
    }
    foreach ($entry in $candidates) {
        $exe = $entry[0]
        $prefix = $entry[1]
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $exe @prefix -c "import ensurepip, sys; raise SystemExit(sys.version_info < (3, 11))" 2>$null
        $rc = $LASTEXITCODE
        $ErrorActionPreference = $prevPref
        if ($rc -eq 0) {
            return ,$entry
        }
    }
    return $null
}

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$kitVenv = Join-Path $kit ".kit-venv"
$kitPython = Join-Path $kitVenv "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $kitPython -PathType Leaf)) {
    if ($uvCmd) {
        & uv venv --python 3.12 --seed $kitVenv
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    else {
        $pyInfo = Find-SuitablePython
        if ($null -eq $pyInfo) {
            [Console]::Error.WriteLine("This needs Python 3.11 or newer (with venv/ensurepip), and none was found.")
            [Console]::Error.WriteLine("The quickest fix is uv, which brings its own Python and needs no administrator rights:")
            [Console]::Error.WriteLine("")
            [Console]::Error.WriteLine('    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"')
            [Console]::Error.WriteLine("")
            [Console]::Error.WriteLine("Then open a new PowerShell window, come back to this folder, and run:  powershell -ExecutionPolicy Bypass -File .\intel.ps1")
            exit 2
        }
        $pyExe = $pyInfo[0]
        $pyPrefix = $pyInfo[1]
        & $pyExe @pyPrefix -m venv $kitVenv
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

& $kitPython -m pip install --quiet --no-deps $wheel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

function Invoke-TT {
    param([string[]]$Arguments)
    $kitTT = Join-Path $kitVenv "Scripts\tt.exe"
    if (Test-Path -LiteralPath $kitTT -PathType Leaf) {
        & $kitTT @Arguments
    }
    elseif (Get-Command tt -ErrorAction SilentlyContinue) {
        & tt @Arguments
    }
    else {
        & $kitPython -m training_tracker.launcher.cli @Arguments
    }
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

$venvDir = Join-Path $kit ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
Write-Host "Creating XPU environment in $venvDir (this downloads PyTorch XPU wheels the first time)..."
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    if ($uvCmd) {
        Invoke-TT @("env", "create", "xpu-check", "--tool", "uv", "--python", "3.12", "--torch", "xpu", "--path", $venvDir)
    }
    else {
        Invoke-TT @("env", "create", "xpu-check", "--tool", "venv", "--torch", "xpu", "--path", $venvDir)
    }
}

if ($uvCmd) {
    & uv pip install --quiet --python $venvPython --no-deps $wheel
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
else {
    & $venvPython -m pip install --quiet --no-deps $wheel
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Write-KitConfig {
    param([string]$Python, [string]$Kit)
    # Python gets this from a file, never through `python -c`: Windows PowerShell 5.1 passes
    # the double quotes inside an argument on unescaped, and Python then reads broken code.
    # The file is written with no byte-order mark, and Python writes config.json, also without
    # one: job.py reads it as plain UTF-8, and Python's JSON reader rejects the mark.
    $source = @'
import json
from pathlib import Path

kit = Path(__file__).parent
config = {
    "work": str(kit / "work"),
    "out": str(kit / "results.zip"),
    "examples_zip": str(kit / "examples.zip"),
    "backend": "xpu",
    "quick": True,
}
(kit / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8", newline="\n")
'@
    $scriptPath = Join-Path $Kit "write-config.py"
    [System.IO.File]::WriteAllText($scriptPath, $source, (New-Object System.Text.UTF8Encoding $false))
    & $Python $scriptPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-KitConfig -Python $venvPython -Kit $kit

Write-Host "Running the check. It trains a small model and takes several minutes..."
$logPath = Join-Path $kit "job.log"
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $venvPython (Join-Path $kit "job.py") --config (Join-Path $kit "config.json") 2>&1 | Tee-Object -FilePath $logPath
$status = $LASTEXITCODE
$ErrorActionPreference = $prevPref

Write-Host ""
$resultsZip = Join-Path $kit "results.zip"
if (Test-Path -LiteralPath $resultsZip -PathType Leaf) {
    Write-Host "Done. Results: $resultsZip"
    Write-Host "It holds summary.json, machine.txt, xpu_machine.json, intel_hwmon.json,"
    Write-Host "doctor.txt, smoke.txt, xpu_smoke.json, run reports, and exported bundles."
    Write-Host "Look through machine.txt and doctor.txt inside it before sending it on, if you would like to."
}
else {
    [Console]::Error.WriteLine("No results.zip was made. Please send back job.log instead: $logPath")
}
exit $status
