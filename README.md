# Reapoch

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lockup_for_dark.svg">
  <img src="assets/brand/lockup_for_light.svg" alt="Reapoch" width="420">
</picture>

Reap what you train.

A local-first tracker for training deep learning models on consumer AMD hardware.

Every run is a directory of plain files on your disk. There is no server to keep running, no account, and nothing leaves the machine. A dashboard reads the same files when you want to look.

The project is called Reapoch. It is installed as `reapoch`, imported as `training_tracker`, and run as `tt`.

It records the things that go wrong on hardware outside the vendor's support list:

- **Which backend ran.** ROCm, DirectML, CUDA or CPU, with the exact framework build. A run that asked for the GPU and got the CPU is flagged.
- **Operators that fell back to the CPU.** DirectML does this without failing; each such operator is named on the run.
- **Where step time goes.** Data loading, host-to-device transfer and compute are timed separately, with the device synchronised first.
- **What can change between two runs.** Code, config, environment, hardware and backend are fingerprinted, so a comparison starts by saying which of them differ.

Status: early. It was built and tested on one Windows 11 machine with a Radeon RX 5700 XT. See [what works](#what-works-and-what-does-not).

The design and its reasoning are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Instrument a script

```python
import training_tracker as tt
from training_tracker.torch import select_device


def main():
    run = tt.init(project="mnist-vae", config={"lr": 1e-3, "epochs": 3})
    backend = select_device(run)  # records the backend, flags a fallback
    model = Model().to(backend.device)

    for batch in run.timed(loader):  # time spent waiting for data
        with run.phase("transfer"):
            batch = batch.to(backend.device)
        with run.phase("compute"):
            loss = train_step(model, batch)
        run.log({"train/loss": loss.item()})
        if run.should_stop():
            break
    run.finish()


if __name__ == "__main__":
    main()
```

The SDK uses only the Python standard library (3.11 or newer), so it works in any training environment whatever torch build that environment pins. A complete example with checkpoints and resume is in [examples/mnist_vae/train.py](examples/mnist_vae/train.py).

Backend status distinguishes a device with a successful capability probe (`confirmed`), a device only registered by the script (`reported`), an unavailable request replaced by another backend (`fallback`), a run that changed backend or framework (`mixed`), and a script that never registered its device (`unverified`). Confirmation concerns the small probe, not the whole training workload. Operator **reported fallbacks** come from framework warning text; missing warnings do not prove that nothing fell back. Timing reports separate backend sessions and distinguish sampled, synchronised phase timings from unprofiled wall time with no added synchronisation.

## Run it

```powershell
tt run --backend rocm -- python train.py lr=3e-4      # in the environment that provides ROCm
tt run --backend rocm,directml,cpu -- python train.py # the same config on each backend
tt ls                                                 # recent runs
tt show latest                                        # config, backend, metrics, step time
tt compare <run> <run>                                # what differs, side by side
tt stop <run>                                         # ask a run to stop after its current step
tt resume <run> --backend directml                    # continue from the last checkpoint
tt serve                                              # dashboard at http://127.0.0.1:8765
```

`key=value` arguments after the script override its config. `tt run` captures output, samples GPU and CPU telemetry from outside the training process, and records the final state even if the script crashes.

The dashboard has a Settings page for its appearance: the theme, the colours of plots, and which tabs and pages are shown. It can change nothing else.

Other commands: `tt config` (settings, [below](#configuration)), `tt env` and `tt project` (environments and new projects, [below](#create-an-environment)), `tt gc` (free disk space, [below](#free-disk-space)), `tt doctor`, `tt validate`, `tt tag`, `tt rm`, `tt export`, `tt import`, `tt report`, `tt log-entry`, `tt reindex`, `tt home`. Each has `--help`.

`tt report <run...>` writes a self-contained HTML page and a Markdown companion, `tt-report_<timestamp>.html` and `.md`, into the current directory or the place given with `-o`.

`tt log-entry <run>` drafts an experiment-log entry in Markdown. It fills in what the run recorded: the question and the prediction written before the result existed, the commit, environment, seed and command, and a metric table, set against `--baseline <run>` if one is given. It leaves headed blanks for the interpretation. The draft goes to `docs/log/<date>-<run name>.md` under the current directory, or to the file or directory given with `-o`, and an existing entry is never overwritten.

## Queue jobs and sweeps

One GPU means one job at a time. Jobs wait in a queue and a worker runs them in order.

```powershell
tt queue add --backend rocm -- python train.py epochs=10
tt sweep --backend rocm --grid lr=1e-3,3e-4 --grid latent_dim=8,16,32 -- python train.py
tt queue ls
tt queue run            # run everything that is queued, then exit
tt queue stop           # ask the worker to exit after its current job
```

`tt sweep` queues one job per combination, in one group, so the runs line up on the Compare page. `--random N` samples the grid instead of running all of it.

## Keep a model

```powershell
tt promote <run> --as mnist-vae --metric val/loss    # copy the best checkpoint into the registry
tt models mnist-vae                                  # versions, with the run, commit and backend behind each
```

A registered version is a copy of the checkpoint plus a record of where it came from. It survives the run's own checkpoint retention, `tt gc`, and the run being deleted.

## Free disk space

Checkpoints are what fills a disk. `tt gc` removes the ones that finished runs no longer need.

```powershell
tt gc              # report what a cleanup would remove; nothing is deleted
tt gc --apply      # delete it
```

For each run that ended more than 14 days ago it keeps the newest checkpoint, the best one, and every checkpoint another run started from. It also removes temporary files a crash left behind, and runs that have been in the trash (`tt rm`) for more than 30 days. A run that has not ended is never touched. The numbers are settings, and each has a flag. The rules are in [docs/configuration.md](docs/configuration.md#tt-gc).

## Optional: let the Trainer own the loop

```python
from training_tracker.trainer import Trainer


def step(model, batch, ctx):
    (x,) = batch
    return loss_fn(model(x), x)  # or {"loss": ..., "accuracy": ...}


trainer = Trainer(run, model, lambda params: torch.optim.Adam(params, lr=1e-3), step)
trainer.fit(train_loader, val_loader, epochs=3)
```

It handles device transfer, step timing, logging, evaluation, checkpoints, resume, stop requests, early stopping, gradient accumulation, and mixed precision where the backend was measured to support it. Pass the optimizer as a function: on DirectML, moving a model to the device replaces its parameters, and an optimizer created beforehand trains nothing without raising an error. The Trainer refuses that setup. See [examples/mnist_vae/train_with_trainer.py](examples/mnist_vae/train_with_trainer.py).

A short final accumulation uses the mean of the batches actually collected; a stop mid-epoch discards pending gradients. Resume restores the last saved epoch boundary, including the scaler, patience count and available global random generators. Work after that boundary is repeated. Data order repeats only with the same data and loader settings using those generators; worker state, custom generators and sampler cursors are not saved. See [the Trainer contract](ARCHITECTURE.md#16-trainer-abstraction).

## Export to ONNX with a check

```python
from training_tracker.torch.export import export_onnx

fidelity = export_onnx(run, model, example_input, name="model.onnx")
```

The export is stored as a run artifact. The same input is then run through PyTorch and ONNX Runtime, and the result (cosine similarity and top-k agreement per output) is recorded beside it. A mismatch is flagged on the run.

## Analyse a trained model

```powershell
tt analyze <run> --spec analysis_spec.py                       # everything that applies
tt analyze <run> --spec analysis_spec.py --what sharpness,landscape_2d --checkpoint best
```

A checkpoint holds weights, not the model class or the data, so a small spec file rebuilds them once ([example](examples/mnist_vae/analysis_spec.py)). Each analysis runs if the spec provides what it needs, and results appear on the run's Analysis tab.

| Area | Analyses | Methods |
|---|---|---|
| Loss landscape | `landscape_1d`, `landscape_2d`, `interpolation`, `trajectory`, `sharpness` | Filter-normalised random directions and PCA of the training path (Li et al. 2018); linear interpolation with a barrier measure; largest Hessian eigenvalue, Hessian trace, and SAM sharpness |
| Attribution | `attribution`, `token_attribution` | Saliency, gradient × input, integrated gradients, SmoothGrad, occlusion, Grad-CAM (CNNs and vision transformers), attention rollout, integrated gradients over an embedding layer for text |
| Representations | `representation`, `cka`, `probe`, `embedding`, `ssl`, `latent` | Effective rank and collapse detection, linear CKA between layers, linear and k-NN probes, PCA projection, alignment and uniformity for contrastive learning, per-dimension KL and latent traversals for VAEs |
| Units | `top_examples`, `dead_units`, `ablation`, `unit_attribution`, `feature_visualization`, `sparse_autoencoder` | For the hidden units of a layer: the examples that activate a unit most, units that never activate, the effect of removing a unit (ablation), input gradients for one unit, images optimised to activate it, and a sparse autoencoder (a small dictionary of features) trained on the layer's activations |
| Interventions and time | `activation_patching`, `attribution_patching`, `steering`, `timeline` | Activation patching (restoring clean activations in a corrupted example to find what matters) and its gradient approximation, steering by the difference between two groups of inputs, and a timeline of metric, loss, dead units and ablation effects across the saved checkpoints |

The same functions can be called from a training script (`from training_tracker.analysis.landscape import plane_2d`). For health monitoring during training, `GradientMonitor` logs per-layer gradient and weight norms and flags non-finite gradients; it works as a Trainer callback or by calling `monitor.observe()` after `loss.backward()`.

The Hessian-based figures need a backend that can differentiate twice. Where it cannot, they are recorded as unavailable and the first-order sharpness is still reported.

## Trace, verify, reproduce

```powershell
tt trace <run>                 # what it was built from, what it produced, what used it
tt trace model:mnist-vae:v3    # back from a registered model to its runs and data
tt trace path\to\weights.pt    # which run produced this file, found by content hash
tt verify <run>                # do checkpoints and artifacts still match their recorded hashes?
tt repro <run>                 # what would differ if this run were repeated now?
```

A run declares what it starts from with `run.use_model("name")`, `run.use_checkpoint(path)` or `run.use_run(other, role="teacher")`. Outputs need no declaration: every checkpoint and artifact is already recorded with its hash. `tt repro` compares the recorded code, hardware, datasets and input models with their present state, and warns when an unpinned model reference would now load a newer version.

## Configuration

Nothing has to be configured to start. Settings come from layered files: your own defaults for every project, a `tt.toml` that a project commits, and a `tt.local.toml` that it never commits. Where runs are stored, which interpreters to use and where datasets are describe one machine. Those are read only from your own files, never from a committed one.

```powershell
tt config init --local                                          # write tt.local.toml here and add it to .gitignore
tt config set store D:/ml-runs                                  # machine settings go to tt.local.toml
tt config set backends.environments.rocm venv:D:/venvs/example
tt config set datasets.mnist D:/data/mnist
tt config set checkpoints.keep_last 5                           # everything else goes to tt.toml
tt config show --origin                                         # every setting, and the file it came from
tt config validate                                              # list problems
```

A committed `tt.toml` can be this small:

```toml
project = "mnist-vae"

[capture]
git_patch = false          # do not save uncommitted changes with each run

[checkpoints]
keep_last = 2
best_metric = "val/loss"
```

[docs/configuration.md](docs/configuration.md) lists every setting, and explains which files are believed and why. The example has a project file: [examples/mnist_vae/tt.toml](examples/mnist_vae/tt.toml).

## Backends are swappable

Each backend needs its own torch build, and two builds cannot share an environment. So a backend maps to an environment in your machine settings, and `--backend` picks it. The mapping lives in your global settings file or in the project's `tt.local.toml`, never in a committed file.

```toml
[backends.environments]
rocm     = { venv = "D:/venvs/example" }
directml = { pixi = "directml", manifest = "D:/projects/workspace/pixi.toml" }
```

The launcher makes the SDK importable inside the chosen environment without installing anything into it.

Before trusting a backend, and after every change to a nightly build, run:

```powershell
tt doctor --smoke
```

It trains a small model on each configured backend, compares the numbers with the CPU, and measures which features (mixed precision, half precision, memory statistics) work on this machine.

It also times mixed precision against full precision, because working is not the same as helping. On the RX 5700 XT under ROCm, mixed precision computes correctly and runs at 0.23x the speed of full precision on a convolutional model, since the card has no half-precision matrix hardware. The Trainer warns if you enable it on a backend where it was measured as slower.

## Create an environment

`tt env` creates the environment for a backend with uv, pixi, venv, conda or mamba, whichever is installed, and `tt project new` starts a project directory.

```powershell
tt env tools                                                    # which tools are installed, which PyTorch builds apply
tt env create cuda-env --tool uv --torch cuda --dry-run         # print the commands, run nothing
tt env create cuda-env --tool uv --torch cuda --register-as cuda
tt env check cuda-env                                           # Python, torch and the backend torch sees
tt env list
tt env remove cuda-env --delete                                 # forget it and delete what was created
tt project new D:/ml/vae --tool uv --torch cpu                  # tt.toml, train.py, .gitignore and an environment
```

`--torch` installs a PyTorch build from a short table: `cpu`, `cuda`, `rocm` (Linux) or `directml` (Windows). Each row is the install line of the project that publishes the build. `--register-as` writes the `[backends.environments]` entry, by the same rules as `tt config set`. The tracker itself is not installed into the environment.

`tt env remove --delete` deletes a directory only if the tracker created it: the directory must be the one it recorded, must not be a link, and must still hold the marker file the tracker put there. [docs/environments.md](docs/environments.md) has every command, how each tool is driven, where the install lines come from, and the safety rules.

## Security and privacy

The tracker itself makes no network calls. Runs are written to the store, which is `~/.training-tracker` unless the `store` setting or `TT_HOME` names another directory (`tt home` prints it), and nothing leaves it unless you export, report or copy it. A store still describes the machine it was made on. This section says what is recorded and what leaves when you share a run.

**What a run records about you and the machine.** `provenance.json` has a `local` block: host name, user name, working directory, git root, the interpreter and environment paths, the paths of the settings files, and the recorded environment variables that hold a path. `status.json` has the host name and process ids. `launch.json`, and the file of a queued job, have the working directory and the path of the environment `tt run` chose. Outside those, a run keeps its command line, the git commit and the uncommitted diff (`artifacts/dirty.patch`), the list of installed packages, a hardware description, and the script's output. Environment variables are recorded from a short allow-list only: `PIXI_ENVIRONMENT_NAME`, `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `VIRTUAL_ENV`, and names starting with `PYTORCH_` or `TT_`.

`tt show`, `tt doctor` and `tt config` write the home directory as `~`, because their output gets pasted into bug reports. `tt show --json` also leaves the `local` block out unless `--local` is given.

**What you can switch off.** The `[capture]` settings leave parts of that record out of every new run: `host_details` (the `local` block, the host name, the working directory, and absolute paths in the recorded command), `env_vars`, `packages` (the names and versions; a hash of the list stays), `git_patch` (the uncommitted diff), `stdout` (the two log files) and `telemetry`. [docs/configuration.md](docs/configuration.md#capture) says exactly what each one leaves out, and what stops working without it. These settings can come from a project's `tt.toml` as well as from your own files, and the later file wins in either direction. `tt config show --origin` shows what is in effect where you are, and which file decided it.

**What `tt export` leaves out.** A bundle is made to be handed to someone else. By default it holds no checkpoints or learned analysis dictionaries, no `stdout.log` or `stderr.log` and no uncommitted diff. The names and versions of installed packages are left out too, because a package name can be private: the bundle holds their number. The `local` block, host name, process ids, working directory and environment variables that hold a path are dropped. Absolute paths in the recorded command are cut to their last component, and a credential value still in it becomes `<redacted>`. Then this machine's user name, host name, home directory and store path are replaced by `<redacted>` in every text file. `--checkpoints` adds checkpoints and learned dictionaries, which can retain training information. `--include-logs`, `--include-patch` and `--include-packages` add those items back. `--keep-local` turns the rewriting off; it does not add the package list. Config values, metrics, events and other artifacts are exported as they were recorded, and binary files are not searched, so read a bundle before you publish it. `tt export --help` has the full list.

Reports and log-entry drafts do not contain the `local` block, but they print the command line, events and failure messages as recorded. Read those before you publish them too.

**Credentials.** Pass tokens and passwords to a training script through environment variables, not on the command line or in the config. If one is given there anyway, it is replaced by `<redacted>` before anything is written to disk. This covers config values and command-line arguments whose name looks like a credential (`api_key=...`, `--token ...`, `password`, everything under a `[secrets]` or `[auth]` table) and values shaped like one (a URL with a password in it, the token formats of common providers, a private key). The script still receives the real value. `tt run` also removes a credential given on its command line from the output it captures, if it is at least 8 characters long.

This is pattern matching, and it errs in both directions. It cannot see inside one quoted argument (`bash -c "..."`) or recognise a secret under an ordinary name. It does hide some ordinary settings: `pad_token` is recorded as `<redacted>`, while `max_tokens` is kept. `tt resume` refuses a run whose command held a credential, because the record no longer contains it.

**Settings that arrive with a project.** A `tt.toml` comes with a clone, so it is not trusted with anything that names a program or a directory. It cannot choose where runs are written, which interpreter is started, where datasets are read from, or what `tt gc` deletes: those settings are ignored there, with a warning. `tt.local.toml` can set them, but only when git does not track the file and you have approved the project directory on this machine. `tt config trust` approves it, and a `tt.local.toml` that `tt config init --local` creates, or that `tt config set` creates for one of those settings, is approved with it. A `tt.local.toml` inside a downloaded archive therefore does nothing to those settings until you approve the directory, so read the file first. The search for these files never goes above the root of the git repository, and outside a repository it looks at the working directory only, so a file left in a shared parent directory is never read. [docs/configuration.md](docs/configuration.md#machine-settings-and-approval) has the rules.

**The dashboard.** `tt serve` binds to `127.0.0.1` and has no authentication: anything that can reach the port can read runs and stop them. `--host` binds another address and prints a warning; use it only on a network you trust. To keep other web sites out, the server refuses requests addressed to a host name that is not the local machine, requests a browser marks as coming from another site, and request bodies that are not JSON. It sends no header that would let another origin read a response, and its responses leave out the machine details listed above. The Settings page can change the dashboard's appearance and nothing else: what a run records, where runs are stored and which programs are started cannot be changed from a browser. [docs/api.md](docs/api.md) describes every check.

**Actions from the dashboard are off by default.** As started by `tt serve`, the dashboard cannot start a program: its Environments page shows the plan for a new environment and the `tt` command to copy. `tt serve --allow-actions` lets the page create the environment itself, cancel that job, and check an environment by starting its interpreter. That runs a package manager, which downloads and runs other people's code, on a request from a browser, so it is your decision each time you start the dashboard: the flag exists on the command line only, no settings file or environment variable can turn it on, and it is refused together with a `--host` that is not this machine. The dashboard still has no password, and its request checks stop web pages, not programs: with actions on, any program on this machine, under any account, that can reach the port can start such a job as you. Turn them on only on a machine where you trust all of those, not on a shared server. Even with it, a request cannot name a program, a package index or steps of its own. It names one of the tools that were on `PATH` when the dashboard started, and a directory that is either in the store or inside one of the workspace roots you listed in `projects.roots`; a path that leaves its root or passes through a link is refused. One job runs at a time, for at most 30 minutes, and is stopped with everything it started when you cancel it or stop the dashboard. The only setting a job can write is the environment of a built-in backend, in your global settings file, for the environment it just created. Nothing can be removed from the dashboard. A job's log is full of local paths: the page shows it with the store and home directories shortened, the file stays in the store, and it is never exported. [docs/environments.md](docs/environments.md#from-the-dashboard) has the details.

**Imported runs are untrusted.** `tt import` checks every name in a bundle before it writes anything, and refuses a bundle that could put a file outside the run directory. The run is tagged `imported`, and nothing it recorded is executed: `tt resume` refuses it, and `tt analyze` and `tt repro` ignore the environment and directory it names. The dashboard serves every artifact as an inert file. PNG, JPEG, GIF and WebP images and common audio types are shown; everything else, including HTML and SVG, is a download.

**Checkpoints and analysis specs run code.** A checkpoint file holds pickled data, and unpickling can run whatever the file's author put in it. `training_tracker.torch.load_checkpoint` loads weights only by default, which cannot run code, and refuses a file that needs more. Pass `weights_only=False` only for a file you created yourself. `tt analyze` loads checkpoints the same safe way, but `--spec FILE.py` is a Python file that it runs: read a spec that came from someone else before you use it.

**File permissions.** On Linux and macOS, every directory the tracker creates in the store is readable by its owner only (mode 0700). Directories that already exist keep their permissions. On Windows a new directory gets the permissions of its parent folder.

**Reporting a security problem.** A private contact will be added here when the repository is published. Until then, please do not describe a vulnerability in a public issue.

## Install for development

The `reapoch` package is not on PyPI yet. Install it from a checkout of this repository for now.

Requires [pixi](https://pixi.sh).

```powershell
pixi install
pixi run hooks              # once per clone: enable the pre-push hook
pixi run check              # lint, tests, secret scan
pixi run -e torch test-torch  # tests that need PyTorch (CPU build)
pixi run tt doctor
```

Without pixi, `pip install -e .` in the clone installs the SDK and the `tt` command, and `pip install -e ".[server]"` adds what `tt serve` needs.

The dashboard is prebuilt under `src/training_tracker/server/static`. To change it, edit `web/` and run `pixi run -e web web-install` once, then `pixi run -e web web-build`.

### Before you push

`pixi run hooks` points git at the hooks in `.githooks/`. The pre-push hook runs the secret scanner, `scripts/scan_secrets.py`, and blocks the push if the scanner finds something or cannot run.

The scanner checks four things:

- **Token shapes.** API keys and tokens of common providers, private key blocks, and assignments such as `password = "..."`.
- **File names** that must never be committed whatever they hold: `.env` files, machine settings (`tt.local.toml` and any other `*.local.toml`), private keys, files in which tools keep credentials (`.npmrc`, `.netrc`), and a run store kept inside the repository (`.tt/`, `.tt-home/`).
- **High-entropy strings**, found by detect-secrets and compared with the accepted findings in `.secrets.baseline`. This check reads the working tree only.
- **Your own deny-list**, if you create one. `.secrets.local` in the repository root holds one string per line that must not appear anywhere, such as your user name, host name or home directory. Entries are at least 3 characters, `#` starts a comment, and matching ignores case. Git ignores the file, and the scanner refuses to let it be committed.

| Command | What it scans |
|---|---|
| `pixi run secrets` | The working tree: every file git would commit (tracked, staged, and untracked but not ignored). Part of `pixi run check`. |
| `pixi run secrets-history` | Every commit on local branches and tags. A secret that was committed and deleted later is still in the history. |
| The pre-push hook | The working tree, and the commits the push would publish. |

To accept a false positive, append `# pragma: allowlist secret` to its line. For an entropy finding you can instead regenerate the baseline with `pixi run python scripts/scan_secrets.py --update`, review every entry it lists, and commit `.secrets.baseline`. A deny-list match cannot be accepted. CI repeats the working-tree and history scans, because a local hook can be bypassed.

## What works and what does not

Working, with tests:

- The SDK, the run directory format, provenance capture, checkpoints with retention, resume, and graceful stop.
- The launcher with pixi, venv and plain-interpreter environments.
- ROCm, DirectML, CUDA and CPU backends, with capability probing and the smoke test.
- Windows telemetry for CPU, RAM, GPU utilisation and per-process VRAM.
- Layered settings with `tt config`: a global file, a committed project file and an uncommitted local one, with machine settings kept out of committed files and project approval.
- Creating environments with `tt env` and projects with `tt project new`. The commands for every tool are checked by tests on every platform; creating one for real is tested with venv, and with uv and the first step of pixi where they are installed.
- Switches for what a run records, and `tt gc` for freeing disk space, with a dry run by default.
- The index database, the HTTP API with a live event stream, and the dashboard (runs, run detail, compare, queue, models, hardware, settings).
- Portable run bundles, static HTML reports, and experiment-log drafts.
- The job queue and sweeps, the model registry, the Trainer, and ONNX export with a fidelity check.
- Loss-landscape, attribution and representation analyses, and lineage tracing with verification and reproduction checks.
- Analyses of hidden units, ablation, activation and attribution patching, steering, sparse autoencoders, and a timeline across checkpoints.

Known limits:

- **Linux is untested.** The code avoids Windows-only mechanisms, the Linux GPU probe is tested against a fake sysfs tree, and CI is set up to run the tests on Ubuntu, but no training run has been made on Linux.
- **CUDA is untested.** It shares its implementation with ROCm, which is tested.
- **`tt env create` has installed no PyTorch build in a test.** Tests never download packages. The install commands are the ones the PyTorch and Microsoft pages give, and were not run. conda and mamba were not installed on the development machine, so their commands follow their documentation only.
- **No GPU temperature or power on Windows.**
- **ONNX export is tested on CPU only**, with ONNX Runtime's CPU provider. It needs the `onnx` and `onnxruntime` packages in the training environment.
- **Mixed precision in the Trainer is untested on a GPU.** The code path is exercised on CPU only.
- **Sweeps are grid or random.** There is no Bayesian search.
- **Analyses are exercised on one small model.** All of them have unit tests against problems with known answers, and the landscape, sharpness, attribution, representation and latent analyses ran on the MNIST VAE under ROCm and DirectML. Grad-CAM, attention rollout, token attribution and the contrastive-learning metrics have only run in tests on toy models, not on a real CNN, transformer or SSL encoder. The unit, patching, steering, sparse-autoencoder and timeline analyses have run in tests on toy models, and on the MNIST VAE under ROCm and DirectML.
- **Analysis cost scales with model and data size.** A 21 x 21 loss surface is 441 evaluations; the Hessian estimates need double backward passes. Use `--option max_batches=N` and `--option points=N` on larger models.
- **`tt repro` does not check the training environment.** It would have to start it to list its packages. The environment is reported as not inspected, with a note on how to compare the package list by hand.
- **One GPU, one machine.** No multi-GPU orchestration, no remote access, no authentication. The dashboard binds to 127.0.0.1. Training on another machine over SSH, and pulling its runs home, is planned: see [docs/remote.md](docs/remote.md).

## Licence

No licence has been chosen yet, so the code may not be reused until one is added. The third-party material that is redistributed with it (the libraries compiled into the dashboard, and some colour maps) is listed with its own terms in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
