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

Other commands: `tt config` (settings, [configuration.md](configuration.md)), `tt env` and `tt project` (environments and new projects, [environments.md](environments.md)), `tt gc` (free disk space, [below](#free-disk-space)), `tt doctor`, `tt validate`, `tt tag`, `tt rm` and `tt restore` ([below](#remove-a-run-and-bring-it-back)), `tt export`, `tt import`, `tt report`, `tt log-entry` (writes a draft to `docs/log/` in the working directory), `tt reindex`, `tt home` (`--path` prints the full path alone, for scripts). Each has `--help`.

`tt ls`, `tt show` and `tt compare` take `--json`. A NaN or infinite value is `null` there, as in the HTTP API.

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
tt queue ls             # a failed job's line says why: the worker's note, or the run's exit code
tt queue run            # run everything that is queued, then exit
tt queue stop           # ask the worker to exit after its current job
```

`tt sweep` queues one job per combination, in one group, so the runs line up on the Compare page. `--random N` samples the grid instead of running all of it.

### Search with cuts

With `--cuts`, `tt sweep` does not queue: it runs a search. Every candidate trains to the first cut, the best continue from their checkpoints, and the winner is trained again on new seeds.

```bash
tt sweep noise --seeds 3 --metric val/dice -- python train.py          # how much a seed alone does
tt sweep plan --grid lr=3e-4,1e-3,3e-3 --cuts 2,5 --metric val/dice --like RUN --within 3h   # what fits; runs nothing
tt sweep --grid lr=3e-4,1e-3,3e-3 --cuts 2,5 --metric val/dice --mode max --noise NAME -- python train.py
tt sweep report NAME        # each cut's margin against the noise, what the cuts cost, the winner
tt sweep continue NAME      # go on with a search that ran out of its --within, or was interrupted
tt sweep ls
```

The script has to say which epoch it has completed, `run.should_stop(at="epoch", epoch=...)`, which the Trainer does. [search.md](search.md) has the rest: the noise table, the plan, `--space` and `--sampler optuna`, `--audit`, shorter epochs on a share of the data, and why the learning-rate schedule decides whether an early cut means anything.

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

For each run that ended more than 14 days ago it keeps the newest checkpoint, the best one, the ones the run was set to keep (`keep_every`, `keep_improved`), and every checkpoint another run started from. It also removes temporary files a crash left behind, and runs that have been in the trash (`tt rm`) for more than 30 days; until then `tt restore` brings one back. A run that has not ended is never touched. The numbers are settings, and each has a flag. The rules are in [configuration.md](configuration.md#tt-gc).

### How much a run takes, and how much it would

```bash
tt storage <run>                              # the size of each part of the run
tt storage <run> --saves 100                  # a run like it with 100 checkpoint saves
tt storage <run> --saves 100 --keep-every 10  # the same, keeping every tenth as well
tt storage <run> --saves 100 --keep-last 0    # the same, keeping every checkpoint
```

`tt show` gives a run's total. `tt storage` splits it into checkpoints, metrics, logs, artifacts and the rest. With `--saves N` it also works out what a run like this one would take if it saved N checkpoints: the size of one checkpoint times the number the retention policy keeps, plus this run's metrics and logs in proportion. So a trial run of one or two epochs is enough to size a long one before it starts. `--checkpoint-size 1.5GB` gives the size of a checkpoint when the run has none, or when the planned model is another size. Sizes are in powers of 1000, as in `tt show`.

What a run keeps while it trains is set under [`[checkpoints]`](configuration.md#checkpoints): the newest few, the best, every Nth, and each one that improved. `--keep-last`, `--keep-every` and `--keep-improved` try a policy in the forecast without changing any setting. With `--keep-improved` the forecast assumes the planned run improves as often as this one did and says so; that is an upper figure for a longer run.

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
tt analyze <run> --check                 # which analyses the spec provides for; analyses nothing
tt analyze <run>                         # everything that applies, with the project's analysis_spec.py
tt analyze <run> --what sharpness,landscape_2d --checkpoint best
tt analyze <run> --spec other_spec.py:build_small
tt analyses <run>                        # the results a run has
tt analyses <run> ablation dead_units    # their numbers: a name, the start of one, a kind, or a --what name. --json for the records
```

A checkpoint holds weights, not the model class or the data, so a small spec file rebuilds them once: a function `build(request)` that returns a `Context`. For classification, segmentation and regression a factory fills it in from the model, some held-out data and the loss. [analysis-spec.md](analysis-spec.md) describes the file, the factories and what each analysis needs; the examples are [a U-Net through a factory](../examples/nuclei_unet/analysis_spec.py) and [a VAE by hand](../examples/mnist_vae/analysis_spec.py). Each analysis runs if the spec provides what it needs, and results appear on the run's Analysis tab and in `tt analyses`.

The spec is `analysis_spec.py` in the current directory unless `--spec` names another; a path is relative to the current directory. If the file is not there, a local run also tries its recorded launch working directory. The command prints the file used and lists the attempted paths if none exists. Imported runs never use their recorded working directory to find executable specs.

With no `--what`, every analysis that applies is run. On a CPU that takes long for a convolutional model: the sharpness analysis alone took two minutes on a small U-Net at its smallest useful settings (see [limits.md](limits.md)). Name the analyses you want, and lower `--option max_batches=N`.

| Area | Analyses | Methods |
|---|---|---|
| Loss landscape | `landscape_1d`, `landscape_2d`, `interpolation`, `trajectory`, `sharpness` | Filter-normalised random directions and PCA of the training path (Li et al. 2018); linear interpolation with a barrier measure; largest Hessian eigenvalue, Hessian trace, and SAM sharpness |
| Attribution | `attribution`, `token_attribution` | Saliency, gradient × input, integrated gradients, SmoothGrad, occlusion, Grad-CAM (CNNs and vision transformers), attention rollout, integrated gradients over an embedding layer for text |
| SHAP | `gradient_shap`, `kernel_shap`, `deep_shap` | Shapley values of an image's pixels against a background of typical inputs: expected gradients, KernelSHAP over a grid of image regions, and DeepSHAP through Captum |
| Representations | `representation`, `cka`, `probe`, `embedding`, `ssl`, `latent` | Effective rank and collapse detection, linear CKA between layers, linear and k-NN probes, PCA projection, alignment and uniformity for contrastive learning, per-dimension KL and latent traversals for VAEs |
| Units | `top_examples`, `dead_units`, `ablation`, `unit_attribution`, `feature_visualization`, `sparse_autoencoder` | For the hidden units of a layer: the examples that activate a unit most, units that never activate, the effect of removing a unit (ablation), input gradients for one unit, images optimised to activate it, and a sparse autoencoder (a small dictionary of features) trained on the layer's activations |
| Interventions and time | `activation_patching`, `attribution_patching`, `steering`, `timeline`, `m_phate` | Activation patching (restoring clean activations in a corrupted example to find what matters) and its gradient approximation, steering by the difference between two groups of inputs, a timeline of metric, loss, dead units and ablation effects across the saved checkpoints, and M-PHATE, a picture of how the hidden units change over training |

The same functions can be called from a training script (`from training_tracker.analysis.landscape import plane_2d`). For health monitoring during training, `GradientMonitor` logs per-layer gradient and weight norms and flags non-finite gradients; it works as a Trainer callback or by calling `monitor.observe()` after `loss.backward()`.

The Hessian-based figures need a backend that can differentiate twice. Where it cannot, they are recorded as unavailable and the first-order sharpness is still reported.

Analyses that read the same data share one pass of the model over it: `representation` with `cka`, `probe` with `embedding`, and `top_examples`, `dead_units` and `ablation` for all their layers. On the nuclei U-Net that took those six analyses from 116 s to 37 s on the CPU.

The landscapes can evaluate several points in one call of the model (`--option chunk=N`; 1 is one at a time). It pays for a small fully connected model on a GPU, and not for convolutions or on a CPU, so the default stacks points only in the first case: [limits.md](limits.md) has the measurements.

### SHAP

The three SHAP analyses run when the spec gives `background`, a batch of typical inputs shaped like `inputs`. They explain how far an image's score is from the mean score of the background, shared out over its pixels, and record the same overlays as the other attribution methods.

| Analysis | How | Needs | Cost for each image |
|---|---|---|---|
| `gradient_shap` | expected gradients: integrated gradients averaged over the background | gradients | `samples` backward passes (128) |
| `kernel_shap` | a weighted least-squares fit over coalitions of image regions (a 6 by 6 grid) | forward passes only | `samples` × background forward passes (256 × 8) |
| `deep_shap` | Captum's `DeepLiftShap` | the `captum` package in the run's environment | one backward pass for each background example |

Each result gives the mean score of the background and, for each image, the **completeness residual**: the sum of the values minus the difference they are meant to explain (`score` minus `background_score`). Read it first, against that difference.

- `gradient_shap`: the residual is sampling error and falls with the square root of `--option samples=N`. If it stays as the samples rise, the model jumps somewhere between a background image and the input, for example at a hard threshold on the input, and no gradient method adds up across a jump.
- `kernel_shap`: the residual is zero by construction. The thing to watch is that `samples` is well above the number of regions.
- `deep_shap`: a large residual means the values are not DeepSHAP's. Captum needs the model's activations as modules (`nn.ReLU`, not `F.relu`), each used in one place, and its rule for max pooling leaves a residual of its own.

When the background holds more examples than `max_background`, they are taken evenly from the batch, so a background ordered by kind still covers every kind.

`deep_shap` is skipped with a message when Captum is not installed (`pip install captum` in the environment the run trained in, or run the analysis in another one with `tt analyze -e`). The other two need nothing beyond PyTorch. Options: `samples`, `seed`, `max_background`, `max_items`, and `grid` for `kernel_shap`.

### M-PHATE

M-PHATE (Gigante et al. 2019) draws every hidden unit at every point in training as a dot. Units that respond alike to a fixed batch of inputs sit together, and a unit's dots trace its path through training. It needs the network's state at many points in training, which the three checkpoints a run keeps do not give. Two ways to provide it:

```python
from training_tracker.analysis.activations import ActivationRecorder

recorder = ActivationRecorder(run, model, ["enc1", "enc2", "bottleneck"], probe_inputs)
for epoch in range(epochs):
    ...
    recorder.record(step)  # at the end of each epoch
```

With the Trainer, pass the recorder in `callbacks=[recorder]` and it records at the end of every epoch. `probe_inputs` is a fixed batch of held-out examples, the same for the whole run and after a resume.

- **Record activations while training** (above). Each call saves what the probe batch does to the named layers: 2 bytes for each sample and unit, at most 64 kB for each layer with the defaults (128 samples, 256 units). A hundred epochs of seven layers is under 50 MB, against one checkpoint for each epoch.
- **Keep more checkpoints.** Without a recorded history, `m_phate` reads the activations from the checkpoints the run kept, using the spec's `inputs` and `layers`. `[checkpoints] keep_every` keeps enough of them.

`tt analyze <run> --spec ... --what m_phate` then records the picture twice, coloured by time and by layer. It does not need every epoch: it uses at most 40 points in training, spread evenly, and the units that changed most, 3,000 dots in all (`--option max_timepoints=N`, `--option max_nodes=N`). That bound is what keeps the memory to about a quarter of a gigabyte. The implementation is this project's own, written from the paper; what it does differently from the authors' software is listed at the top of `analysis/m_phate.py`.

The recorded activations are derived from the probe inputs, so `tt export` leaves them out unless `--checkpoints` is given.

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

For installing from a checkout with `pixi` or `pip`, see [the README](../README.md#install). Development tasks require [pixi](https://pixi.sh):

```bash
pixi install
pixi run hooks                # once per clone: enable the pre-push hook
pixi run check                # lint, format check, tests, secret scan
pixi run -e torch test-torch  # tests that need PyTorch (CPU build)
pixi run tt doctor
```

The dashboard is prebuilt under `src/training_tracker/server/static`. To change it, edit `web/` and run `pixi run -e web web-install` once, then `pixi run -e web web-build`. See [privacy.md](privacy.md#before-you-push) for the secret scanner and pre-push hook.

## What is tested

See [limits.md](limits.md) for what has been tested and what has not.
