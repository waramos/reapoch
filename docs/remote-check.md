# Checking Reapoch on another machine

Reapoch was built on one Windows machine with one AMD card. Its automated tests cover NVIDIA cards and the CUDA backend with stand-ins; this kit has since run the real thing on hosted Tesla T4, L4 and A100 cards ([limits.md](limits.md)). `scripts/remote_check/` is a kit that runs the real thing on another machine in one go and brings the evidence back as one zip file.

It has two parts:

- **`job.py`** runs on the machine being checked. It needs only Python and PyTorch there.
- **`colab.sh`** (and `colab.ps1`) run on your own machine. They rent a GPU from Google Colab, send the job, fetch the results and release the GPU.

## What the job checks

| Step | What it shows |
|---|---|
| Machine | Python, operating system, `nvidia-smi`, whether PyTorch sees a GPU |
| Install | The wheel installs with no other packages, and `tt` runs |
| Probes | `tt doctor`, and the NVIDIA telemetry probe's reading beside `nvidia-smi`'s for the same moment |
| Smoke test | `tt doctor --smoke`: a small model trained on the backend and compared with the CPU |
| Benchmark | The [nuclei example](../examples/nuclei_unet/README.md): data prepared, then one run per seed under `tt run` |
| Epoch stop | A run stopped with `tt stop --at epoch` ends by itself with a checkpoint |
| Results | `summarize.py`, `tt compare` and `tt report` on the benchmark runs |
| Bundles | Every run exported with `tt export`, ready for `tt import` on your machine |

A step that fails is recorded with its last lines of output, and the later steps still run. The job exits with 0 only if every step passed.

## On Google Colab, from Linux or macOS

Google's Colab command-line tool supports Linux and macOS only. On a Windows machine, use a Linux installation on it, or the notebook route below.

Once, on that machine:

```bash
gh repo clone waramos/reapoch && cd reapoch     # sign in with `gh auth login` first if the repository is private
curl -LsSf https://astral.sh/uv/install.sh | sh  # uv, if it is not installed
uv tool install google-colab-cli
colab sessions                                   # the first command prints a link: open it, sign in with your Google account, paste the code back
```

Then a quick pass to see that everything is wired up (one seed, two epochs, a small part of the data), and the full check:

```bash
./scripts/remote_check/colab.sh --quick
./scripts/remote_check/colab.sh              # three seeds, twenty epochs each, on a T4
./scripts/remote_check/colab.sh --gpu L4     # another accelerator
```

While the job runs, the driver also follows the session with `tt pull --follow` over `colab ssh`. The check's runs then appear in the local store and dashboard as they train, marked `@colab`, and a last pull after the job copies their final state. `colab ssh` needs an SSH key: pass one with `--identity KEY` or `REAPOCH_COLAB_KEY`, or let `colab` use `~/.ssh/id_ed25519.pub`. Without a key, or with `--no-follow`, the runs come home as bundles as before. The follower's output goes to `remote-check-results-<date>-follow.log`.

The driver builds a wheel of this checkout, creates the runtime, uploads the wheel, a zip of `examples/` and a settings file, runs the job, downloads `remote-check-results-<date>.zip` and **always releases the runtime at the end**, also when a step fails. A runtime that is left running uses up your account's compute allowance, so if the driver itself is killed, run `colab stop -s reapoch-check`.

The driver exits with 0 only when the job's `summary.json` says every step passed. `colab exec` ends with 0 even for a job that failed, so the driver reads the summary in the downloaded archive, and an archive without a readable summary counts as a failure. When the follower ran but the last pull failed, some runs are in the store already, partly copied: the driver then gives `tt import --force` for the bundles, which replaces those copies.

Most of the time goes on preparing the data (a download of 83 MB, then a few minutes reading mask files) and then on training.

`colab.ps1` does the same from PowerShell. Google's tool is not supported on Windows, and that driver has not been run.

## On any Linux machine, without Colab

The job is not tied to Colab. On a machine with PyTorch installed, from a checkout:

```bash
pip install -e .
cat > check.json <<'EOF'
{"work": "/tmp/reapoch_check/work", "backend": "rocm", "quick": true}
EOF
python scripts/remote_check/job.py --config check.json
```

`backend` is `cuda`, `rocm` or `cpu`. With no NVIDIA card the comparison with `nvidia-smi` is skipped, and `doctor.txt` shows which probe is reading the card. The results zip is written beside the work folder.

The job sets `TT_PREFLIGHT=warn` unless you set it yourself: the examples' pre-flight memory check prints and records its estimate (it comes back in the bundles, beside the measured peak) and never stops a training. The check's figures have been compared with real runs on few kinds of machine ([preflight.md](preflight.md)), and this job is there to find out what a machine does.

## In a Colab notebook, in a browser

Build the two files on your own machine:

```bash
uv build --wheel -o dist
python -c "import shutil; shutil.make_archive('dist/examples', 'zip', '.', 'examples')"
```

In a notebook with a GPU runtime, upload the wheel, `examples.zip` and `scripts/remote_check/job.py` to `/content/reapoch_check/` with the Files panel, write the settings and run the job:

```python
import glob, json
json.dump({"wheel": glob.glob("/content/reapoch_check/reapoch-*.whl")[0],
           "examples_zip": "/content/reapoch_check/examples.zip",
           "quick": True}, open("/content/reapoch_check/config.json", "w"))
%run /content/reapoch_check/job.py
```

Download `/content/reapoch_check/results.zip` from the Files panel.

## Reading what comes back

```bash
unzip remote-check-results-*.zip -d remote-check-results
cat remote-check-results/summary.json
for b in remote-check-results/bundles/*.ttrun.zip; do tt import "$b"; done
tt compare cuda-seed0 cuda-seed1 cuda-seed2
```

- `summary.json`: each step, whether it passed, how long it took, and why a failed one failed. Start here.
- `nvml_crosscheck.json`: the probe's reading and `nvidia-smi`'s, quantity by quantity, and whether they agree.
- `stop_check.json`: the stopped run's final state, its checkpoints, and whether it recorded the request.
- `machine.txt`, `doctor.txt`, `smoke.txt`: the machine, the probes and the smoke test.
- `summarize.txt`, `compare.txt`, `report.html`, `report.md`: the benchmark runs.
- `bundles/`: one file per run. After `tt import` they sit in your store beside your local runs, so `tt compare` can put a remote run next to a local one.

A Ctrl+C during `job.py` ends the step that is running and marks it `interrupted` in `summary.json`; the steps after it are listed as not run. A command the step started gets 30 s to stop by itself before it is ended, and a second Ctrl+C ends that wait at once. The exception is the training run that step 7 starts in the background: it is asked to stop at once (`tt run` takes that as a request to stop at the end of the step) and is ended 10 s later if it is still running. `results.zip` is still packed, with `"interrupted": true` in its `summary.json`, and a Ctrl+C while it packs is ignored. The job then prints `VERDICT: INTERRUPTED` and exits with 130; otherwise it exits with 0 when every step passed and 1 when one did not. On Linux and macOS, closing the terminal ends the job the same way, unless it was started under `nohup`.

## What it does not prove

One card model, one session, and a PyTorch build the machine came with. A pass says these parts work there; it says nothing about another card or about behaviour under a different driver.

## Privacy

The wheel holds this project's code and goes to the machine you chose. Nothing from your own run store or settings is sent. The bundles that come back are the shareable form described in [privacy.md](privacy.md). `machine.txt` and `doctor.txt` are raw output from the remote machine; read them before passing the zip on.

## On a Mac

This kit needs an Apple Silicon Mac (M1 or newer) and a terminal that is not
running under Rosetta. It installs the default macOS PyTorch build from PyPI,
which includes MPS, into a folder of its own. Installing and preparing the
data need internet access on that Mac. It uses no administrator rights and
writes only inside the folder it is run from.

It needs Python 3.11 or newer, and the Python that comes with macOS is older.
If [uv](https://docs.astral.sh/uv/) is installed, the script lets uv fetch its
own Python into the kit's folder. Otherwise it uses `python3` if that is new
enough, and if it is not, it prints the one line that installs uv.

The person building the kit, from the repository root:

```sh
uv build --wheel -o dist
python3 -c "import subprocess, zipfile; z = zipfile.ZipFile('dist/examples.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in subprocess.run(['git', 'ls-files', 'examples'], capture_output=True, text=True, check=True).stdout.split()]; z.close()"
cp scripts/remote_check/job.py scripts/remote_check/mac.sh dist/
```

Send the wheel, `examples.zip`, `job.py` and `mac.sh` from `dist/` together.
The person running the kit puts exactly one wheel and those three files in a
new folder, opens a terminal in that folder, and runs:

```sh
sh mac.sh
```

The script creates `.venv`, local package caches, `config.json`, `work/`,
`job.log` and `results.zip` inside that folder. It uses uv if installed, otherwise
`python3 -m venv`. The quick check uses MPS, one seed and two epochs. The job
requires the requested device: it must not silently substitute CPU training.
A failed MPS smoke test skips data preparation, training and result comparison;
other failures are recorded and collection continues. NVIDIA queries are skipped
on macOS, with the reason in `nvml_crosscheck.json`. Skipped step reasons are in
`summary.json`'s `detail` fields.

Before passing results on, read `job.log` and unzip `results.zip`. Start with
`summary.json`, then `machine.txt`, `doctor.txt`, `smoke.txt` and
`stop_check.json` if present. Check that MPS was available and selected, that the
parity and synchronisation checks passed, and whether AMP used a gradient scaler.
Check the backend's `mps_fallback_env` field and any `op_cpu_fallback` events:
`PYTORCH_ENABLE_MPS_FALLBACK=1` permits some operators to run on CPU. An absence of
warnings does not prove every operator ran on MPS. Review the raw machine and
doctor output for identifying details before sharing. If setup fails before the
job starts, send its terminal output; no results archive is guaranteed then.
`mac.sh` exits with `job.py`'s status, and a Ctrl+C during the job still leaves
`results.zip` and a complete `job.log`.

MPS memory is shared with the CPU. `mps_recommended_max_memory_mb` is PyTorch's
recommended working-set limit, not dedicated VRAM. The allocated tensor and driver
memory readings are separate counters; there is no MPS peak counter. The current
dashboard leaves dedicated VRAM blank for MPS.

## On an Intel GPU (XPU)

This kit checks Reapoch on a Linux x86-64 or Windows AMD64 PC with a supported
Intel Arc GPU (Arc A-series, Arc B-series, or Core Ultra integrated Arc
graphics) or an Intel Data Center GPU Flex or Max. The scripts turn away older
UHD and Iris graphics, which PyTorch does not list as supported, before
downloading anything.
It uses no administrator rights, never runs `sudo`, never installs drivers, and
keeps every file, cache and environment inside the folder it is run from. The
kit itself has only been run against fake tools, not on real Intel GPU hardware.

Install the GPU driver before running the kit:

- **Ubuntu:** `libze-intel-gpu1 libze1 intel-opencl-icd` from Intel's package
  archive.
- **Windows:** Intel graphics driver `32.0.101.9033` or newer.

It needs Python 3.11 or newer (or [uv](https://docs.astral.sh/uv/), which
fetches Python 3.12 into the kit folder) and internet access to download the
PyTorch XPU wheels and the benchmark dataset.

The maintainer builds the kit from the repository root:

```sh
uv build --wheel -o dist
python3 -c "import subprocess, zipfile; z = zipfile.ZipFile('dist/examples.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in subprocess.run(['git', 'ls-files', 'examples'], capture_output=True, text=True, check=True).stdout.split()]; z.close()"
cp scripts/remote_check/job.py scripts/remote_check/intel.sh scripts/remote_check/intel.ps1 dist/
```

Zip and send the single `reapoch-*.whl`, `examples.zip`, `job.py`, and
`intel.sh` (Linux) or `intel.ps1` (Windows) together. The person running the
kit unpacks them into a new folder, opens a terminal in that folder, and runs:

- **Linux:** `sh intel.sh`
- **Windows (PowerShell):** `powershell -ExecutionPolicy Bypass -File .\intel.ps1`

The script checks the OS and CPU architecture, checks that an Intel GPU is
present (PCI vendor `0x8086` with a `0x03*` display class in sysfs on Linux;
`Win32_VideoController` name on Windows) and that its name is one the check
accepts (Arc, DG2, Battlemage, Data Center GPU or Ponte Vecchio; on Linux read
with `lspci -nn`, from pciutils; `REAPOCH_ANY_INTEL_GPU=1` skips the name check
for a supported GPU named otherwise), warns with the driver packages needed
if the Level Zero runtime is not found, installs the kit's wheel into
`.kit-venv`, runs `tt env create` with `--torch xpu` to create `.venv` (with
`TT_HOME` and `TT_CONFIG_DIR` inside the kit folder and `TT_PROJECT_DIR`
removed), writes `config.json` with `"backend": "xpu"` (on Windows through a
small `write-config.py` left in the folder, never `python -c`), and runs
`job.py`. `intel.sh` exits with `job.py`'s status, and a Ctrl+C during the job
still leaves `results.zip`. Do not press Ctrl+C under `intel.ps1`: its
`Tee-Object` pipeline is likely to end `job.py` before it packs (seen with
PowerShell 7.7 on Linux, not tried on Windows), and under Windows PowerShell
5.1 it writes `job.log` as UTF-16.

Before passing results on, read `job.log` and unzip `results.zip`. Start with
`summary.json`, then check:

- `machine.txt` and `xpu_machine.json`: `torch.xpu.is_available()`, `device_name`,
  `driver_version`, `has_fp64`, `has_fp16`, `xpu_fallback_env` /
  `xpu_debug_fallback_env`, the raw `mem_get_info` values or error, and whether
  `get_device_properties` is an `object` or a `mapping` with its `fields`.
- `intel_hwmon.json` (and the `intel hwmon` section of `machine.txt`): which
  sensor files exist under the card's `hwmon` directory on Linux, whether each
  is readable without root, and a single value read from each.
- `doctor.txt` and `nvml_crosscheck.json` (skipped when `nvidia-smi` is absent).
- `smoke.txt` and `xpu_smoke.json`: parity and synchronisation checks,
  `grad_scaler_created` and `grad_scaler_why` (plus `direct_grad_scaler_probe`),
  and the exact text of any operator-fallback warnings in `fallback_warnings`
  (and `all_warnings`). On XPU a gradient scaler is created only when the card
  reports float64 support, so `grad_scaler_why` is the place to see what a real
  card reports.
- `stop_check.json`, `summarize.txt`, `compare.txt`, `report.html`,
  `report.md`, and `bundles/*.ttrun.zip`.

Review `machine.txt`, `xpu_machine.json` and `doctor.txt` for identifying
details before sharing `results.zip`. If setup fails before `results.zip` is
created, send `job.log` or the terminal output instead.
