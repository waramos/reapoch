# Checking Reapoch on another machine

Reapoch was built on one Windows machine with one AMD card. Its tests cover NVIDIA cards, Linux and the CUDA backend with stand-ins only. `scripts/remote_check/` is a kit that runs the real thing on another machine in one go and brings the evidence back as one zip file.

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
gh repo clone waramos/reapoch && cd reapoch     # the repository is private: sign in with `gh auth login` first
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

## In a Colab notebook, in a browser

Build the two files on your own machine:

```bash
uv build --wheel -o dist
python -c "import shutil; shutil.make_archive('dist/examples', 'zip', '.', 'examples')"
```

In a notebook with a GPU runtime, upload the wheel, `examples.zip` and `scripts/remote_check/job.py` to `/content/reapoch_check/` with the Files panel, write the settings and run the job:

```python
import json
json.dump({"wheel": "/content/reapoch_check/reapoch-0.1.0-py3-none-any.whl",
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

## What it does not prove

One card model, one session, and a PyTorch build the machine came with. A pass says these parts work there; it says nothing about another card or about behaviour under a different driver.

## Privacy

The wheel holds this project's code and goes to the machine you chose. Nothing from your own run store or settings is sent. The bundles that come back are the shareable form described in [privacy.md](privacy.md). `machine.txt` and `doctor.txt` are raw output from the remote machine; read them before passing the zip on.
