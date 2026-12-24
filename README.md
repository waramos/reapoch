# Reapoch

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lockup_for_dark.svg">
  <img src="assets/brand/lockup_for_light.svg" alt="Reapoch" width="420">
</picture>

Reap what you train.

Reapoch runs the same PyTorch training script in different environments on one machine and records each run there in plain files. It answers three questions about a run: which backend really ran, where the step time went, and whether the model still learned. There is no server to keep running, no account, and nothing leaves the machine. Three of its [examples](#examples) are imaging models trained on public data: cell nuclei in 2D, aneurysms in 3D MR angiography and vessel segments in 3D.

Installed as `reapoch`, imported as `training_tracker`, run as `tt`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/system-dark.webp">
  <img src="assets/screenshots/system-light.webp" alt="The dashboard's System tab for one training run: GPU utilisation, memory, temperature and power over the run, with the peaks as tiles" width="900">
</picture>

The pictures on this page are of the repository's own examples ([`examples/nuclei_unet`](examples/nuclei_unet/README.md)), trained on a rented NVIDIA L4 and read on another machine with `tt pull`.

## Install

The `reapoch` package is not on PyPI yet. Install it from a checkout of this repository for now.

Inside your local checkout, install with [pixi](https://pixi.sh) or `pip`. The `default` pixi environment includes FastAPI and uvicorn, which `tt serve` needs; with `pip`, install the `server` extra before running `tt serve`:

```bash
# With pixi (includes the SDK, tt, and the server dependencies for tt serve):
pixi install
pixi run tt doctor

# Or with pip in an existing Python >= 3.11 environment:
pip install -e .            # SDK and tt CLI only (zero dependencies; no tt serve)
pip install -e ".[server]"  # adds FastAPI and uvicorn for tt serve
```

Three commands give a real result, with no GPU and no download: install as above, then `pixi run tt demo` to train and record a tiny model, then `pixi run tt serve` to see it in the dashboard (without pixi, drop `pixi run`).
The [tutorial](docs/tutorial.md) walks through the first ten minutes. By default runs are kept under `~/.training-tracker`, a folder that keeps the project's earlier name; `tt home` prints the one in use.

## Examples

| Example | Model and data | What ran |
|---|---|---|
| [`nuclei_unet`](examples/nuclei_unet/README.md) | 2D U-Net for cell nuclei (BBBC038: 670 fluorescence and stained-tissue images) | Three seeds on each of three hosted NVIDIA cards (T4, L4, A100) at 32 base channels for 20 epochs: mean final validation Dice 0.901 to 0.905, the cards within seed noise of each other, and lower on bright-background images (0.81 to 0.85) than on dark ones (0.91 to 0.92). One seed at 16 base channels: 0.893 on a Radeon RX 5700 XT (AMD's nightly ROCm build, Linux) and 0.893 on the CPU |
| [`lausanne_mra`](examples/lausanne_mra/README.md) | 3D U-Net for intracranial aneurysms in TOF-MR angiography (OpenNeuro ds003949, 284 subjects), split by subject and scored per lesion on whole scans | Two trainings of seed 0 on a Colab T4. The second found 28 of 35 validation lesions at 7.64 false positives a subject, short of both bars set before the run: not a usable detector |
| [`vessel_3d`](examples/vessel_3d/README.md) | ResNet-18 with ACS convolutions on 3D vessel segments (VesselMNIST3D), from random weights and from an ImageNet checkpoint | One seed per arm on a CPU: test AUC 0.917 from random weights and 0.840 from the checkpoint, against the prediction, written before the runs, that the checkpoint would lead |
| [`mnist_vae`](examples/mnist_vae/), [`finetune_text`](examples/finetune_text/README.md), [`experiment_loop`](examples/experiment_loop/README.md) | A VAE on MNIST; two text fine-tuning tasks; a search that stops when a budget of energy or money is spent | [docs/limits.md](docs/limits.md) |

## One script, two environments

The SDK (`training_tracker`) uses only the Python standard library (3.11+), so the launcher makes it importable in any training environment without modifying that environment. Optional callbacks in `training_tracker.integrations` also track Transformers `Trainer` and Lightning runs without replacing their loops. A complete example with checkpoints and resume is in [examples/mnist_vae/train.py](examples/mnist_vae/train.py).

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import training_tracker as tt
from training_tracker.torch import select_device


def main():
    run = tt.init(project="demo", config={"lr": 1e-3, "batch_size": 64, "epochs": 2, "seed": 0})
    cfg = run.config
    tt.seed_everything(cfg.seed)

    backend = select_device(run)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32)).to(backend.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    dataset = TensorDataset(torch.randn(512, 32))
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    step = 0
    for _ in range(cfg.epochs):
        for (batch,) in run.timed(loader):
            with run.phase("transfer"):
                batch = batch.to(backend.device)
            with run.phase("compute"):
                loss = ((model(batch) - batch) ** 2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            run.log({"train/loss": loss.item()}, step=step)
            step += 1
            if run.should_stop():
                break
        if run.should_stop():  # `break` above left the inner loop only
            break
    run.finish()


if __name__ == "__main__":
    main()
```

Tell Reapoch once which environment holds which backend. This is a machine setting, so it goes in the global settings file or the project's `tt.local.toml`, never in a committed file ([docs/environments.md](docs/environments.md) has the details, and `tt env create` can write it for you):

```toml
[backends.environments]
rocm = { venv = "~/venvs/example" }
cpu  = { pixi = "cpu", manifest = "~/projects/workspace/pixi.toml" }
```

On Windows, a path such as `D:/venvs/example` works the same way, and `directml` (`torch-directml`) is available as a Windows-only backend. Built-in backends support AMD ROCm, NVIDIA CUDA, DirectML, Apple MPS, Intel XPU and CPU; MPS and XPU have not yet run on their hardware.

Then run the same script on each. `--` separates the launcher's flags from the command:

```bash
tt run --backend rocm -- python train.py lr=1e-3
tt run --backend cpu -- python train.py lr=1e-3   # or --backend cuda; --backend directml is Windows only
```

`-e` names an environment for one run instead, for example `tt run -e venv:~/venvs/example -- python train.py`.

## The three questions, answered

The output below is quoted from three demonstration runs (whose device name is a placeholder, `Example Radeon`).

```text
$ tt compare 20261115-063907-9rnl 20261115-063915-qify 20261115-063913-y0rw
what differs: backend


cautions
  20261115-063915-qify (backend): This run changed backend or framework part-way; its step timings are listed per backend.
  20261115-063913-y0rw (backend): Backend not verified: the script never reported which device it used (requested: rocm).
         3907-9rnl  3915-qify                      3913-y0rw   
-------  ---------  -----------------------------  ------------
state    finished   finished                       finished    
backend  rocm       rocm (changed during the run)  not verified
time     0s         4s                             1s          

backend differences
key          3907-9rnl          3915-qify          3913-y0rw
-----------  -----------------  -----------------  ---------
backend      rocm               rocm               -        
framework    torch 2.14.0+rocm  torch 2.14.0+rocm  -        
device_name  Example Radeon     Example Radeon     -        

metrics (last value)
key         3907-9rnl  3915-qify  3913-y0rw
----------  ---------  ---------  ---------
train/loss  0.55756    0.55756    0.55756  

...
```

### 1. Which backend really ran

Read the `backend` row and `backend differences`. Each status means:

- No note (`confirmed`): a small check ran on the device and its result matched the CPU's.
- `reported, not checked` (`reported`): the script registered the device, without that check.
- `failed its device check` (`failed`): that check ran and failed, for example because the torch build has no GPU code for the card.
- `fallback from X` (`fallback`): the requested backend `X` was unavailable and another was used.
- `changed during the run` (`mixed`): a resumed run continued on another backend or framework.
- `not verified` (`unverified`): the script never reported a device.

Operators that the framework announced in warnings as running on the CPU are recorded as reported fallbacks (`op_cpu_fallback`). Before trusting a build, run `tt doctor --smoke`: it trains a small model on each backend, compares the numbers with the CPU's, and times mixed precision against full precision. It measured mixed precision at 0.29 times the speed of full precision on a Radeon RX 5700 XT under one of AMD's nightly ROCm builds for Linux, and at 1.67 times on a hosted T4 ([docs/compatibility.md](docs/compatibility.md)). Each is one card and one build, not a general result.

### 2. Where the step time went

```text
$ tt show 20261115-063915-qify
20261115-063915-qify  resumed-across-backends  [finished]
  project      trust-demo
  started      2026-11-15 06:39   ran 4s
...
step time on directml (mean of 5 profiled steps)
  data            0.00 ms    0.0%
  transfer        5.24 ms   11.5%
  compute        40.32 ms   88.3%
  other           0.09 ms    0.2%
  total          45.65 ms
  wall time      45.65 ms  per step over 45 other steps,
                           with no synchronisation added

step time on rocm (mean of 5 profiled steps)
  data            0.00 ms    0.0%
  transfer        0.50 ms   12.2%
  compute         3.55 ms   86.6%
  other           0.05 ms    1.2%
  total           4.10 ms
  wall time       4.16 ms  per step over 45 other steps,
                           with no synchronisation added
...
```

Profiled steps (every `timing_every` steps, default 50) are sampled and synchronised at the end of each phase (`data`, `transfer`, `compute`, `other`). Wall time per step over the remaining steps has no synchronisation added. A run that changed backend gets a separate block per backend, never an average.

### 3. Whether it still learned

The `metrics (last value)` rows compare final logged metrics (`train/loss`) across runs. Above them, `what differs` and `cautions` state when two runs cannot be shown to have used the same code, data, environment, hardware, or verified backend.

The dashboard shows the same comparison: what differs in a sentence, the curves laid over each other, and the cautions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/compare-dark.webp">
  <img src="assets/screenshots/compare-light.webp" alt="The dashboard comparing three runs: a sentence saying they differ in config, cautions, and their metrics on shared charts" width="900">
</picture>

## Look inside a trained model

`tt analyze <run>` reads a finished run's checkpoints: probes, attribution, dead units, how representations agree between layers, the loss surface around the weights and the path training took across it. A small file beside the training script, the analysis spec, tells it how to rebuild the model ([docs/analysis-spec.md](docs/analysis-spec.md)). The results are stored with the run and drawn in its Analysis tab. On the nuclei U-Net (0.48 million parameters, 256 by 256 images), sixteen analyses took 3.5 minutes on an 8-core CPU with `--option max_batches=2`; on a Radeon RX 5700 XT under AMD's nightly ROCm build for Linux the same, without sharpness, took 18 s.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/analysis-dark.webp">
  <img src="assets/screenshots/analysis-light.webp" alt="The Analysis tab of a segmentation run: the loss surface around the trained weights, with the path training took across it" width="900">
</picture>

## In a browser, or as a file

- `tt serve [--host 127.0.0.1] [--port 8765] [--no-browser] [--allow-actions]`: start the local dashboard at `http://127.0.0.1:8765` (requires the `server` extra or the default `pixi` environment).
- `tt report <run...> [-o PATH]`: write a self-contained HTML report and a Markdown companion.
- `tt export <run> [-o PATH] [--checkpoints] [--include-packages] [--include-logs] [--include-patch] [--keep-local]`: pack a run into a shareable `.ttrun.zip` bundle (`tt import <bundle>` imports it).
- `tt metrics`, `tt logs`, `tt wait`, `tt status` and `tt home`: inspect metric histories, captured logs and tracebacks, completion state and active work on the terminal or as strict `--json`.
- `tt energy <run...>`: integrate recorded `gpu/power_w` telemetry to estimate GPU energy, electricity cost and grid carbon emissions.
- `tt price`: the day's electricity price from a source you name (off until you do), fetched once a day and used for cost. [`examples/experiment_loop/`](examples/experiment_loop/README.md) is a search that stops when a budget of energy or money is used up.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/energy-dark.webp">
  <img src="assets/screenshots/energy-light.webp" alt="A run's Energy tab: energy measured from the GPU's own sensor, its cost and carbon, and the generation mix the electricity came from" width="900">
</picture>

## How it fits together

```mermaid
flowchart TB
    subgraph launch["Launch"]
        envs["envs/<br/>Python environments"]
        probes["probes/<br/>CPU and GPU sensors"]
        launcher["tt run<br/>launcher/ supervisor"]
    end
    subgraph train["Training process"]
        script["Your training script"]
        trainer["trainer/<br/>optional epoch loop"]
        device["torch/, backends/<br/>device, checkpoints"]
        sdk["sdk/<br/>tt.init, run.log"]
    end
    remote["Runs on<br/>another machine"]
    pull["tt pull<br/>remote/"]
    run[("Run directory<br/>JSON, JSONL and logs<br/>layout in store/")]
    subgraph readers["Readers"]
        cli["tt show, compare, logs<br/>launcher/"]
        share["tt report, tt export<br/>report/, store/"]
        server["tt serve<br/>server/"]
        web["Browser dashboard<br/>web/"]
        analysis["tt analyze<br/>analysis/"]
    end

    envs -->|"environment"| launcher
    probes -->|"readings"| launcher
    launcher -->|"starts"| train
    script --> sdk
    script --> trainer
    script --> device
    trainer --> device
    trainer --> sdk
    device --> sdk
    remote -->|"ssh"| pull

    launcher ==>|"status, output, telemetry"| run
    sdk ==>|"config, metrics, checkpoints"| run
    pull ==>|"copies"| run

    run -.-> cli
    run -.-> share
    run -.-> server
    run -.-> analysis
    run -.-> launcher
    run -.->|"stop requests, last checkpoint"| sdk
    server ==>|"stop requests, tags, notes"| run
    analysis ==>|"results"| run
    server <-->|"HTTP, live events"| web
```

Every run is a directory of plain files. Thick arrows write to it, dotted arrows read from it, and thin arrows are everything else. `tt run` and the SDK read it too: that is how a stop request reaches a training. A name that ends in `/` is a folder of `src/training_tracker/`, except `web/`, which is at the top of the repository. Of the readers drawn, only the dashboard's server (stop requests, tags, notes and archiving) and `tt analyze` (its results) write anything back; `tt stop` and `tt tag` write the same two things from the command line. [ARCHITECTURE.md](ARCHITECTURE.md) has the details.

## What does not work yet

Reapoch was built on one Windows 11 machine with a Radeon RX 5700 XT. The short list is below; [docs/limits.md](docs/limits.md) says what was and was not tested for each.

- **Linux has run on one local machine and three hosted NVIDIA cards:** Ubuntu with kernel 7.0 and a Radeon RX 5700 XT (CPU training, and GPU training on AMD's TheRock nightly, in a venv made by hand and in one made by `tt env create --torch rocm --gpu-target gfx1010`; AMD's stable release fails on that card), and a Google Colab T4, L4 and A100 under CUDA. CUDA on Windows and on other NVIDIA cards is untested.
- **`tt env create` has run four real PyTorch installs (and one `--set analysis`)**, all with uv: ROCm on Windows, CPU on Ubuntu, and AMD's ROCm build on Ubuntu twice (stable and nightly). Every other build and tool is planned from its project's documentation and has not been run.
- **GPU sensors are tested on one AMD card and one NVIDIA card.** Temperature, power, fan and clocks are read on Windows for AMD cards and on Windows and Linux for NVIDIA cards. The Windows AMD path ran on one RX 5700 XT at idle. The Linux AMD path read temperature, power, VRAM and utilisation on the same card, idle and under load. The NVIDIA probe's readings agreed with `nvidia-smi` on one Colab T4; on Windows it is tested against fake libraries only.
- **Apple Silicon (MPS) is written and not yet run on a Mac.** The backend and the macOS probes are tested against fakes only.
- **Intel XPU (`xpu`) is tested against fakes only** and has never run on an Intel GPU. A check kit for someone who owns one is in `scripts/remote_check/`.
- **Agent mode (`TT_AGENT=1`), its launch lock and its budgets are tested with stand-in commands on Linux**, never with a real GPU job. On Windows only its refusal of a delete has been tried by hand.
- **ONNX export and Trainer mixed precision are tested on CPU only.**
- **Transformers and Lightning callbacks have run on Linux only**, by hand on the CPU (Transformers 5.23.0 and Lightning 2.6.6) and on hosted NVIDIA cards; Windows, macOS, multi-process runs, PEFT and `pytorch_lightning` are untested.
- **`tt energy` measures the GPU only**, checked against five recorded Linux and Colab runs; it has not been used on Intel, Apple or Windows machines.
- **A search with cuts has run on one model, on a CPU and on a GPU.** `tt sweep --cuts` trains candidates in stages and says how far its answer can be trusted; its sampling is a grid, random, or Optuna when that is installed. In the one GPU search, the one cut it called clear dropped the candidate that was best at the end ([docs/limits.md](docs/limits.md) has the account).
- **Model analyses are exercised on small models**, and cost scales with model and data size (`--option max_batches=N`, `--option points=N`).
- **`tt repro` does not start the training environment** to inspect its installed packages.
- **Not built:** importing TensorBoard or CSV logs, an image, table or histogram type in the SDK (an image is logged as a file with `run.log_artifact(path, step=N)`, and the dashboard previews it), alerts, and a shared or hosted dashboard. Integrations are Transformers and Lightning only.
- **`tt pull` brings at most 256 MiB of one file in one pull.** A file with more than that to send, such as a large checkpoint asked for with `--checkpoints`, is named with its size on standard error and stays on the remote: copy it by another route. A log that grows past that size still sends its new lines.
- **One GPU, one machine to start runs from**: no multi-GPU orchestration or remote authentication. Runs on other machines can be pulled in live with `tt pull` (SSH or Colab); starting them remotely is planned.

## Stability

Reapoch is at `0.1.0a1`, a pre-release of `0.1.0`, so any part of the public surface may change between minor versions (`0.1` to `0.2`). The public surface is the `tt` commands and options, the `--json` schemas of [docs/json.md](docs/json.md), the read-command exit codes, the SDK and local API calls of [docs/api.md](docs/api.md), and the run directory format of [ARCHITECTURE.md section 6](ARCHITECTURE.md#6-run-directory-specification).

Within `0.x`, the project promises that:

- Notable and breaking changes are listed in [CHANGELOG.md](CHANGELOG.md).
- The run directory format carries a `schema_version` (`run.json`), and old runs stay readable.
- Keys in `--json` output are not renamed or removed within a minor version (new keys may appear).
- Before a `tt` command or option is removed, it is marked deprecated in its `--help` output and in [CHANGELOG.md](CHANGELOG.md) for one minor version.

See [docs/stability.md](docs/stability.md) for the full policy.

## Documentation

- [docs/commands.md](docs/commands.md): CLI reference, queue and sweeps, model registry, cleanup, Trainer, ONNX export, analyses, lineage, and development checks.
- [docs/json.md](docs/json.md): Read-command `--json` schemas (`metrics`, `logs`, `wait`, `status`, `home`, `ls`, `show`, `compare`) and error documents.
- [docs/energy.md](docs/energy.md): Estimating GPU energy, electricity cost and grid carbon emissions with `tt energy` and `[energy]` settings.
- [docs/preflight.md](docs/preflight.md): The pre-flight memory check: an estimate, made on the CPU before a training starts, of whether it fits the GPU, host memory and disk; how to read its report; and how it compared with real runs.
- [docs/integrations.md](docs/integrations.md): Callbacks for Transformers `Trainer` and Lightning, what they record, and what has been run.
- [docs/search.md](docs/search.md): Searching for hyperparameters with `tt sweep --cuts`: seed noise first, cuts and resumes, a plan from measured pace, a report of what the cuts cost, Optuna as an option.
- [docs/analysis-spec.md](docs/analysis-spec.md): The file that tells `tt analyze` how to rebuild a model: one function, ready-made factories for common tasks, and `--check`.
- [docs/configuration.md](docs/configuration.md): Layered settings (`config.toml`, `tt.toml`, `tt.local.toml`), machine-setting approval, `[capture]` switches, and `tt gc`.
- [docs/environments.md](docs/environments.md): Backend environment mapping, `tt doctor --smoke`, `tt env`, and `tt project new`.
- [docs/privacy.md](docs/privacy.md): What runs record locally, what `tt export` and the API strip, credential redaction, and secret scanning.
- [docs/compatibility.md](docs/compatibility.md): Which cards and builds have trained, from evidence brought back, and which builds do not work.
- [docs/limits.md](docs/limits.md): What has been tested and what has not, in full.
- [docs/api.md](docs/api.md): Local HTTP API endpoints, schemas, and browser request guards for `tt serve`.
- [docs/remote.md](docs/remote.md): Pulling runs from other machines (`tt remote`, `tt pull`), and the plan for starting them there.
- [docs/remote-check.md](docs/remote-check.md): Checking Reapoch on another machine: a rented Colab GPU or your own Linux machine, in one command, with the evidence brought back.
- [docs/stability.md](docs/stability.md): Public surface, `0.x` compatibility promises, and deprecation rules.
- [docs/agents.md](docs/agents.md): Agent mode: which commands need `--yes`, one GPU job at a time, and budgets for searches and queues.
- [skills/](skills/): Two skills for coding agents that use Reapoch, a first version: `reapoch-read` reads and diagnoses runs, `reapoch-run` starts and changes them. Install them into your agent's skills directory with `tt agent install --to PATH` (`tt agent path` prints where the packaged skills live).
- [ARCHITECTURE.md](ARCHITECTURE.md): System design, run directory format, backend interface, telemetry probes, and milestone status.
- [CONTRIBUTING.md](CONTRIBUTING.md): Development setup, `pixi` checks, rules for changes, and pull-request conventions.
- [SECURITY.md](SECURITY.md): Supported versions, private vulnerability reporting, and trust boundaries.
- [CHANGELOG.md](CHANGELOG.md): Release notes.

## Licence

Reapoch is copyright 2026 William Alexander Ramos and licensed under the Apache License, Version 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE). The third-party material that it redistributes, and its terms, are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The name and the symbol are not licensed with the code; [assets/brand/README.md](assets/brand/README.md) says how they may be used.
