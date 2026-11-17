# Commands and features

## Run it

```bash
tt run --backend rocm -- python train.py lr=3e-4      # in the environment that provides ROCm
tt run --backend rocm,cuda,cpu -- python train.py     # the same config on each backend (directml on Windows)
tt ls                                                 # recent runs
tt show latest                                        # config, backend, metrics, step time
tt compare <run> <run>                                # what differs, side by side
tt compare <run> --same data,code                     # the same, against every run with the same data and code
tt stop <run>                                         # ask a run to stop after its current step
tt stop <run> --at epoch                              # ask it to finish its epoch, checkpoint, then stop
tt stop <run> --cancel                                # withdraw a stop request not yet acted on
tt resume <run> --backend cpu                         # continue from the last checkpoint (or cuda, rocm; directml on Windows)
tt serve                                              # dashboard at http://127.0.0.1:8765
```

`directml` (`--backend directml`) is Windows only; on Linux, use `cuda`, `rocm` or `cpu`.

`key=value` arguments after the script override its config. `tt run` captures output, samples GPU and CPU telemetry from outside the training process, and records the final state even if the script crashes.

The dashboard has a Settings page for its appearance: the theme, the colours of plots, and which tabs and pages are shown. It can change nothing else.

Other commands: `tt config` (settings, [configuration.md](configuration.md)), `tt env` and `tt project` (environments and new projects, [environments.md](environments.md)), `tt gc` (free disk space, [below](#free-disk-space)), `tt doctor`, `tt validate`, `tt tag`, `tt rm` and `tt restore` ([below](#remove-a-run-and-bring-it-back)), `tt export`, `tt import`, `tt report`, `tt log-entry`, `tt reindex`, `tt home`. Each has `--help`.

`tt report <run...>` writes a self-contained HTML page and a Markdown companion, `tt-report_<timestamp>.html` and `.md`, into the current directory or the place given with `-o`.

`tt log-entry <run>` drafts an experiment-log entry in Markdown. It fills in what the run recorded: the question and the prediction written before the result existed, the commit, environment, seed and command, and a metric table, set against `--baseline <run>` if one is given. It leaves headed blanks for the interpretation. The draft goes to `docs/log/<date>-<run name>.md` under the current directory, or to the file or directory given with `-o`, and an existing entry is never overwritten.

## Compare runs

```bash
tt compare <run> <run> <run>                    # the runs you name
tt compare <run> --same data,code               # this run and every run with the same data and code
tt compare <run> --same project,config.model    # ... in the same project, with the same value of one config key
tt compare <run> trash:<name>                   # a run and a copy of it that lies in the trash
```

A comparison starts with what differs between the runs: config, code, data, environment, hardware or backend. It then lists the config keys and the recorded fields that differ, each metric's last value, and the step time. The dashboard's Compare page shows the same and draws every metric with one line for each run.

`--same` picks the runs for you. Name one run and the fields the others must share with it, and it is compared with every run in the store that recorded the same in all of them. What the comparison then lists as differing is what was varied, with the rest held fixed. That is the way to see what a learning rate or a change of architecture did.

- The fields are `project`, `group`, `config`, `code`, `data`, `environment`, `hardware` and `backend`, and `config.KEY` for one config key.
- A field is the same when the comparison would list no difference in it. That includes a field in which neither run recorded anything.
- The newest six matching runs are shown; `-n` changes the number. Archived runs are left out.
- It ends with the address of the Compare page for the same runs. With `--json` the match is under `matched`.

`trash:<name>` reads a copy where it lies, without restoring it. It is how the copy in the store is set beside the copy that `tt import --force` replaced. Only `tt compare` takes it.

## Queue jobs and sweeps

One GPU means one job at a time. Jobs wait in a queue and a worker runs them in order.

```bash
tt queue add --backend rocm -- python train.py epochs=10
tt sweep --backend rocm --grid lr=1e-3,3e-4 --grid latent_dim=8,16,32 -- python train.py
tt queue ls
tt queue run            # run everything that is queued, then exit
tt queue stop           # ask the worker to exit after its current job
```

`tt sweep` queues one job per combination, in one group, so the runs line up on the Compare page. `--random N` samples the grid instead of running all of it.

## Keep a model

```bash
tt promote <run> --as mnist-vae --metric val/loss    # copy the best checkpoint into the registry
tt models mnist-vae                                  # versions, with the run, commit and backend behind each
```

A registered version is a copy of the checkpoint plus a record of where it came from. It survives the run's own checkpoint retention, `tt gc`, and the run being deleted.

## Remove a run and bring it back

```bash
tt rm <run>                  # move the run to the trash
tt restore                   # what is in the trash, why, and how long it is kept
tt restore <name>            # bring one back
tt restore <name> --force    # swap it with the run of the same id that is in the store
```

`tt rm` deletes nothing. It moves the run's directory to `trash/` in the store, and `tt gc` deletes it once it has been there for 30 days (`trash_days`). `tt import --force` sends the copy it replaces to the same place. Until then `tt restore` brings a run back.

- **A run moves whole.** Going and coming back are each one rename of its directory, so a run is in the store or in the trash and never partly in both.
- **Nothing it recorded is rewritten.** A restored run is the files that left, with one `restored` event added at the end of its event log.
- **Its record is sealed.** When a run enters the trash, the size and SHA-256 of each file of its record is written down. `tt restore` checks them first and refuses a run whose record changed while it lay there; `--allow-changed` restores it as it is and says so in the event. Checkpoint and artifact files are checked by name and size only: their own manifests hold a hash of each, which `tt verify` checks.
- **A run in the store is never written over.** If the store holds a run of the same id, `tt restore` stops. With `--force` the two change places and the copy from the store goes to the trash. A run that is still running is never displaced.
- **Every move is written down** in `journal.jsonl` in the store, one line each for a run that was removed, restored or deleted for good. Lines are only ever added.

A restore over a run that is in the store is two renames. If the second fails, the first is undone. If the process is killed between them, both copies are in the trash and either can be restored. A run that was put in the trash before this version has no seal; it is restored and reported as not checked.

## Free disk space

Checkpoints are what fills a disk. `tt gc` removes the ones that finished runs no longer need.

```bash
tt gc              # report what a cleanup would remove; nothing is deleted
tt gc --apply      # delete it
```

For each run that ended more than 14 days ago it keeps the newest checkpoint, the best one, and every checkpoint another run started from. It also removes temporary files a crash left behind, and runs that have been in the trash (`tt rm`) for more than 30 days; until then `tt restore` brings one back. A run that has not ended is never touched. The numbers are settings, and each has a flag. The rules are in [configuration.md](configuration.md#tt-gc).

## Optional: let the Trainer own the loop

```python
from training_tracker.trainer import Trainer


def step(model, batch, ctx):
    (x,) = batch
    return loss_fn(model(x), x)  # or {"loss": ..., "accuracy": ...}


trainer = Trainer(run, model, lambda params: torch.optim.Adam(params, lr=1e-3), step)
trainer.fit(train_loader, val_loader, epochs=3)
```

It handles device transfer, step timing, logging, evaluation, checkpoints, resume, stop requests, early stopping, gradient accumulation, and mixed precision where the backend was measured to support it. Pass the optimizer as a function: on DirectML, moving a model to the device replaces its parameters, and an optimizer created beforehand trains nothing without raising an error. The Trainer refuses that setup. See [examples/mnist_vae/train_with_trainer.py](../examples/mnist_vae/train_with_trainer.py).

A short final accumulation uses the mean of the batches actually collected; a stop mid-epoch discards pending gradients. Resume restores the last saved epoch boundary, including the scaler, patience count and available global random generators. Work after that boundary is repeated. Data order repeats only with the same data and loader settings using those generators; worker state, custom generators and sampler cursors are not saved. See [the Trainer contract](../ARCHITECTURE.md#16-trainer-abstraction).

## Export to ONNX with a check

```python
from training_tracker.torch.export import export_onnx

fidelity = export_onnx(run, model, example_input, name="model.onnx")
```

The export is stored as a run artifact. The same input is then run through PyTorch and ONNX Runtime, and the result (cosine similarity and top-k agreement per output) is recorded beside it. A mismatch is flagged on the run.

## Analyse a trained model

```bash
tt analyze <run> --spec analysis_spec.py                       # everything that applies
tt analyze <run> --spec analysis_spec.py --what sharpness,landscape_2d --checkpoint best
```

The spec path is relative to the current directory. From the repository root, for example:
`tt analyze <run> --spec examples/mnist_vae/analysis_spec.py`.
If that path is missing, a local run also tries its recorded launch working directory.
The command prints the file used and lists the attempted paths if none exists.
Imported runs never use their recorded working directory to find executable specs.

A checkpoint holds weights, not the model class or the data, so a small spec file rebuilds them once ([example](../examples/mnist_vae/analysis_spec.py)). Each analysis runs if the spec provides what it needs, and results appear on the run's Analysis tab.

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

```bash
tt trace <run>                 # what it was built from, what it produced, what used it
tt trace model:mnist-vae:v3    # back from a registered model to its runs and data
tt trace path/to/weights.pt    # which run produced this file, found by content hash
tt verify <run>                # do checkpoints and artifacts still match their recorded hashes?
tt repro <run>                 # what would differ if this run were repeated now?
```

A run declares what it starts from with `run.use_model("name")`, `run.use_checkpoint(path)` or `run.use_run(other, role="teacher")`. Outputs need no declaration: every checkpoint and artifact is already recorded with its hash. `tt repro` compares the recorded code, hardware, datasets and input models with their present state, and warns when an unpinned model reference would now load a newer version.

## Follow runs on another machine

```bash
tt remote add lab ssh://me@lab-box/~/.training-tracker      # a machine you reach over ssh
tt remote add colab colab://reapoch-check/content/reapoch_check/work/tt_home
tt remote ls                     # the remotes, how many runs came from each, and when
tt pull lab                      # copy what is new
tt pull lab --follow             # keep copying every 10 s (--interval) while runs are live
tt pull lab --run RUN_ID         # one run; --checkpoints copies checkpoint files too
tt remote rm lab                 # forget the remote; runs already pulled stay
```

A pull copies run directories from the remote store into this one, so remote runs sit in `tt ls` (marked `@lab`), `tt compare` and the dashboard beside local runs. While a remote run trains, `--follow` keeps the local copy a few seconds behind. Only what changed crosses the network: metric, event and log files are append-only, so each pull sends only the bytes they gained. A pulled run is marked like an imported one, and nothing it recorded is ever run here. A local run, or one from another remote, is never overwritten. A pulled run that you delete here is not pulled again.

The remote needs Python 3.8 or newer, and nothing of Reapoch: a pull sends a small program on the ssh connection's standard input. `ssh://` uses your own `ssh` client and keys with `BatchMode=yes`. `colab://SESSION/PATH` uses `colab ssh -s SESSION`, which needs an SSH key. `?identity=PATH` names the key, and `?python=NAME` the remote interpreter. Remotes are machine settings, `[remotes]` in the global file or `tt.local.toml`, never `tt.toml`. [remote.md](remote.md) has the design and its security rules.

## Install for development

The `reapoch` package is not on PyPI yet. Install it from a checkout of this repository for now.

Requires [pixi](https://pixi.sh).

```bash
pixi install
pixi run hooks              # once per clone: enable the pre-push hook
pixi run check              # lint, format check, tests, secret scan
pixi run -e torch test-torch  # tests that need PyTorch (CPU build)
pixi run tt doctor
```

Without pixi, `pip install -e .` in the checkout installs the SDK and the `tt` command, and `pip install -e ".[server]"` adds what `tt serve` needs.

The dashboard is prebuilt under `src/training_tracker/server/static`. To change it, edit `web/` and run `pixi run -e web web-install` once, then `pixi run -e web web-build`. See [privacy.md](privacy.md#before-you-push) for the secret scanner and pre-push hook.

## Working, with tests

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
