# Commands and features

## Run it

`tt` with no argument prints a short overview of the commands in groups, and `tt -h` starts with that overview followed by the full command list. For a first look, [the tutorial](tutorial.md) takes ten minutes.

```bash
tt demo                                               # a tiny training in plain Python; no GPU, no download
tt demo lr=0.5 epochs=4                               # the same key=value overrides as tt run
tt run --backend rocm -- python train.py lr=3e-4      # in the environment that provides ROCm
tt run --backend rocm,cuda,cpu -- python train.py     # the same config on each backend (directml on Windows)
tt run --detach -- python train.py                   # in the background; it outlives the terminal
tt ls                                                 # recent runs
tt show latest                                        # config, backend, metrics, step time
tt compare <run> <run>                                # what differs, side by side
tt compare <run> --same data,code                     # the same, against every run with the same data and code
tt diagnose latest                                    # facts about what happened in a run, each with its evidence
tt stop <run>                                         # ask a run to stop after its current step
tt stop <run> --at epoch                              # ask it to finish its epoch, checkpoint, then stop
tt stop <run> --cancel                                # withdraw a stop request not yet acted on
tt stop <run> --kill                                  # last resort: end the run's process tree
tt resume <run> --backend cpu                         # continue from the last checkpoint (or cuda, rocm; directml on Windows)
tt serve                                              # dashboard at http://127.0.0.1:8765
```

`directml` (`--backend directml`) is Windows only; on Linux, use `cuda`, `rocm` or `cpu`.

`tt demo` runs `training_tracker/demo.py` (logistic regression on generated points, standard library only) as an ordinary supervised run in the project `demo`; it takes a few seconds. Copy that file as a template for your own script, or run `python -m training_tracker.demo` to get the same run without supervision. It accepts `lr`, `epochs`, `batch_size` and `seed`; help reads their defaults from
the same `DEFAULTS` mapping as the demo.

When a foreground `tt run` or `tt demo` ends, a line after `[tt] run ID finished (exit code N)` names the next commands, `tt show ID`, `tt metrics ID` and `tt serve`. `tt run` prints it only when standard output is a terminal, so scripts that read its output see no change; `tt demo` always prints it, preceded by one line showing the primary metric's best and last value. `tt run --detach` prints its own hints. Both lines go to standard error.

`key=value` arguments after the script override its config. `tt run` captures output, samples GPU and CPU telemetry from outside the training process, and records the final state even if the script crashes. If `tt run` itself fails after the training has started, a failed startup callback included, it ends the training's process tree and records the run as failed.

### Run in the background

`tt run --detach -- COMMAND...` starts the same supervised run in a background process and returns as soon as the run exists. Every other option of `tt run` works with it. It prints the run's id and the commands to use next:

```
$ ssh you@remote-host
$ tt run --detach --name baseline -- python train.py
run 20261117-112344-8utu started in the background (supervisor pid 4242)
  follow its output:  tt logs 20261117-112344-8utu --follow
  wait for it:        tt wait 20261117-112344-8utu
  stop it:            tt stop 20261117-112344-8utu
$ exit            # the run goes on
```

The background supervisor has a session of its own and reads nothing from the terminal, so closing the terminal or the SSH connection does not end the run, and no `tmux` or `screen` is needed. On Windows it gets its own process group and a hidden console of its own. The supervisor's `[tt]` messages go to `supervisor.log` in the run's directory; the command's output goes to `stdout.log` and `stderr.log` as usual, and `--quiet` is implied. `tt logs`, `tt wait`, `tt status` and `tt stop` work on it as on any run.

If the run cannot start (the command does not exist, the environment is not configured, a required option such as `--question` is missing), `tt run --detach` prints the error, exits with code 1 and prints no id. It waits up to 60 seconds to hear that the run has started; after that, or on Ctrl+C while it waits, it asks the background supervisor to stop, which ends the training process below it, and reports a timeout. A run directory that never held a started run is removed; the record of a launch that failed is kept, and the error names it. `--detach` starts one run, so `--backend` takes one backend. `--json` (for `--detach` only) prints one JSON document, described in [json.md](json.md#run---detach).

A detached run is stopped by `tt stop`, not by Ctrl+C. It does not survive a reboot or a logout that ends all of a user's processes (some systems do this; `loginctl enable-linger` turns it off on systemd systems).

If the supervisor itself is killed (`kill -9`, or the machine's out-of-memory killer), the training process is not told, and nothing reads its output any more. The next line its code or a library writes to stdout or stderr fails with `BrokenPipeError`, so a script that goes on printing ends as failed; the tracker's own warnings are dropped instead. A script that writes nothing more goes on, nothing enforces the stop grace period on it, and the run still reads as running while that process lives, so `tt wait` times out instead of reporting a death. Such a script still ends on `tt stop` if it calls `run.should_stop()`; one that does not can be ended with `tt stop <run> --kill`. This holds for every supervised run, not only detached ones.

Use `tt stop <run>` first, to give the script a chance to finish its step and save its work. A step stop gets 60 seconds of grace under the supervisor; an epoch stop waits without a deadline. When a step request is older than that grace period and the process is still alive, `tt status` and the text of `tt show` name `tt stop <run> --kill` as the last resort. Killing can lose work since the last checkpoint.

`--kill` ends the process tree and waits for the final state, which it prints. With a live supervisor, the supervisor performs the termination and writes the final record. Without one, including a script started directly with the SDK, the command ends the recorded process and its descendants itself, then records `state: stopped`, `forced_stop: true`, an end time and no failure. A requested kill is recorded as a stop, not as a failure or a stale run. A run that already ended is reported without changes and exits successfully. `--kill` cannot be combined with `--at` or `--cancel`.

The command refuses a record from another host and refuses a live PID which the reader's start-time comparison identifies as belonging to a later process. That comparison is available on Linux and Windows; on macOS, when start time cannot be read, and for a run resumed before `session_started_at` was recorded, it has the reader's existing limitation of checking process existence only. It cannot recover a process identity missing from an older record.

The dashboard has a Settings page for its appearance: the theme, the colours of plots, and which tabs and pages are shown. It can change nothing else.

Other commands: `tt config` (settings, listed below and in [configuration.md](configuration.md)), `tt env` and `tt project` (environments and new projects, listed below and in [environments.md](environments.md)), `tt agent` (locate or install coding-agent skills, [below](#coding-agent-skills)), `tt gc` (free disk space, [below](#free-disk-space)), `tt doctor` (reports version, Python, platform, installed ML package versions without importing them, hardware, probes and configured backends; `--smoke` tests them), `tt validate` (checks a run's files against [the run directory format](../ARCHITECTURE.md#6-run-directory-specification) and lists each problem with its file and, in a JSON-lines file, its line; it exits with 1 when there is one), `tt tag`, `tt rm` and `tt restore` ([below](#remove-a-run-and-bring-it-back)), `tt export`, `tt import`, `tt report`, `tt log-entry` (writes a draft to `docs/log/` in the working directory), `tt reindex`, `tt home` (`--path` prints the full path alone, for scripts). Each has `--help`. Every `tt` command prints plain text with no ANSI colour or cursor control, so `--no-color` is not accepted anywhere.

Configuration commands ([configuration.md](configuration.md)):

- `tt config show [--origin] [--json]`: print every setting in effect (`--origin` adds layers; `--json` outputs JSON).
- `tt config path`: print the settings file paths, tracking/approval state of `tt.local.toml`, active store, config directory and project root.
- `tt config get KEY`: print one setting or table as JSON.
- `tt config set KEY VALUE [--global | --project | --local] [--yes]`: validate and write one setting (`--yes` confirms machine settings in agent mode).
- `tt config unset KEY [--global | --project | --local] [--yes]`: remove one setting from a settings file (`--yes` confirms machine settings in agent mode).
- `tt config init [--global | --project | --local] [--yes]`: write a commented starter settings file without replacing an existing one (`--yes` confirms creating and approving `tt.local.toml` in agent mode).
- `tt config validate`: check settings, store parent, configured environments and dataset paths, exiting with 1 on problems.
- `tt config trust [--yes]`: approve the project directory so its `tt.local.toml` may set machine settings.
- `tt config untrust [--yes]`: withdraw approval of the project directory's `tt.local.toml`.

Environment commands ([environments.md](environments.md)):

- `tt env tools [--json]`: list installed environment tools, PyTorch builds and `--set` package sets.
- `tt env create NAME --tool TOOL [--path DIR | --in-store] [--python VERSION] [--torch PRESET] [--gpu-target gfxNNNN] [--with PACKAGE ...] [--set SET] [--index-url URL] [--register-as BACKEND] [--global | --local] [--dry-run] [--yes]`: create a training environment and optionally register it for a backend.
- `tt env list [--json]`: list tracker-created environments and `[backends.environments]` entries.
- `tt env check NAME`: start an environment's or backend's interpreter and report Python, PyTorch, backend and tracker importability.
- `tt env remove NAME [--delete] [--dry-run] [--yes]`: forget an environment and remove its backend settings (`--delete` removes the tracker-created directory).

`tt ls`, `tt show` and `tt compare` take `--json`. A NaN or infinite value is `null` there, as in the HTTP API.

### What a script declared, in `ls`, `show` and `compare`

A script that declares its metrics (`run.declare_metric`, `run.declare_task`; [api.md](api.md#metric-and-task-declarations)) gets that used where metrics are shown. Nothing is guessed for a run that declares nothing.

- `tt ls`: the METRIC column shows the best value of the run's primary metric, written `best val/loss=0.31`, when one is declared and has a finite value. The word `best` is how to tell it from a last value. Otherwise the column shows what it always did: the last value of the first metric with `loss` in its name, or of the first metric. `--json` adds a `headline` object to each run (`metric`, `value`, `step`, and `kind`, which is `best` or `last`) and keeps every other key.
- `tt show` of a running run whose config holds a whole number of `epochs` and which has logged an `epoch` metric prints an `estimate` line, such as `about 39 min left (1 of 40 epochs took 1m03s; a rough guess)`. It takes the training time up to the last logged epoch (pauses excluded) per epoch and multiplies by the epochs to go, less what the current epoch has already used. It assumes every epoch costs the same, and it does not know of an epoch budget that stops the run early. It reads the last logged `epoch` as the number of epochs done, so a script that logs a 0-based index at the end of each epoch gets no estimate until its second epoch ends, and too long an estimate after that. `--json` has it in a `remaining` key.
- `tt show`: a `result` line in the summary block gives the primary metric's best value and step and its last value when declared; a `declared metrics` block follows the config, with the declared task and, for each declared metric, its direction, split, best value and the step of it, and whether it is the primary. A metric that comes only from the run's checkpoint policy is marked so. A run that declares nothing gets one line: `no metric has a declared direction; declare one with run.declare_metric(...)`. `--json` has the same in a `declarations` key.
- `tt compare`: when every compared run declares the same primary metric and direction (without differing splits or reductions), the output begins with one line naming the best run on it and the margin to the next (or says so when every run was left out); when each side is a single run (no two runs share every non-seed config setting), `cautions` notes seed noise and names `tt sweep noise`. A `declared metrics (best value and step)` table follows the metric table. It shows the declared task and primary metric of each run, and for each declared metric every run's best value and step with its direction, and which run is best. Only runs that ended as `finished` or `stopped` are eligible to be named best; runs that failed, crashed or have no live process are left out (with a line naming them and why), though their own best value stays in their column. A run stopped on request stays eligible, with a caution in `cautions` that it did not run to its end. No best run is chosen when runs declare different directions, different splits (such as `val` and `test`), or different reductions where more than one declares one; disagreements are in `cautions` at the top, as before.

The best value is the best finite value by the declared direction; the first step is used when two values tie.

`tt report <run...>` writes a self-contained HTML page and a Markdown companion, `tt-report_<timestamp>.html` and `.md`, into the current directory or the place given with `-o`. A value it cannot read, as an imported run's can hold, shows as a dash, and a chart whose values are further apart than a float holds is left out.

`tt log-entry <run>` drafts an experiment-log entry in Markdown. It fills in what the run recorded: the question and the prediction written before the result existed, the commit, environment, seed and command, and a metric table, set against `--baseline <run>` if one is given. It leaves headed blanks for the interpretation. The draft goes to `docs/log/<date>-<run name>.md` under the current directory, or to the file or directory given with `-o`, and an existing entry is never overwritten. The run's id stands in for a name that is not text, as an imported run's can be, or that would make the file name longer than 255 characters, and today's date for a creation time that names no date.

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
- A field is the same when the comparison would list no difference in it. For whole sections that includes a field in which neither run recorded anything; `config.KEY` requires `KEY` to exist in the reference run.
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
tt queue rm <job>       # cancel a queued job (job id or unique id suffix)
tt queue clear          # remove the records of finished jobs
```

`tt sweep` queues one job per combination, in one group, so the runs line up on the Compare page. `--random N` samples the grid instead of running all of it. `tt queue run` and every run-starting form of `tt sweep` (`--cuts`, `--run`, `continue`, `noise --seeds`) accept `--max-runs N` and `--max-minutes M` to cap how much work starts; when `--max-minutes` expires, any active run is asked to stop at a step, and the command states which limit ended it.

See [agents.md](agents.md) for agent mode (`TT_AGENT`), required confirmations (`--yes`), strict backends, the single-GPU launch lock, required budgets and exit code `8`.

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
tt models-rm mnist-vae --version 1 --yes             # delete one version, or omit --version for every version; requires --yes
```

A registered version is a copy of the checkpoint plus a record of where it came from. It survives the run's own checkpoint retention, `tt gc`, and the run being deleted.

## Start a project

```bash
tt project new DIR                                   # create tt.toml, train.py, .gitignore and AGENTS.md (never replaces existing files)
tt project new DIR --name my-proj --git              # set the project name and initialise a git repository
tt project new DIR --tool uv --torch cpu             # also create an environment inside DIR
```

`tt project new` takes `--name`, `--git`, `--env-name`, `--no-agents-md`, and the environment options of `tt env create` (`--tool`, `--python`, `--torch`, `--gpu-target`, `--with`, `--set`, `--index-url`, `--register-as`, `--global` or `--local`, and `--dry-run`); those environment options require `--tool`. See [environments.md](environments.md).

## Remove a run and bring it back

```bash
tt rm <run>                  # move the run to the trash
tt rm <run> --dry-run        # print what would be moved and change nothing
tt restore                   # what is in the trash, why, and how long it is kept
tt restore <name>            # bring one back
tt restore <name> --force    # swap it with the run of the same id that is in the store
```

`tt rm` deletes nothing. It moves the run's directory to `trash/` in the store, and `tt gc` deletes it once it has been there for 30 days (`trash_days`). It refuses to move a run whose state is running, a run whose supervisor is still alive whatever its state says (the supervisor is still writing the run's last files), and a run that has not ended and whose own process is alive; the message names `tt stop`. A run that has ended can be removed while the process that made it lives on, as a notebook does. `tt import --force` sends the copy it replaces to the same place. Until then `tt restore` brings a run back.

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

Segmentation factories judge interventions by per-image Dice against true masks (higher is better), falling back to mean foreground probability without targets. Ablation ranks absolute changes and keeps their sign; a thresholded mask has no gradient, so attribution patching is given the same formula on the probabilities (soft Dice). Older stored results retain their foreground-share description and should not be compared as Dice.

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

A run declares what it starts from with `run.use_model("name")`, `run.use_checkpoint(path)` or `run.use_run(other, role="teacher")`. Outputs need no declaration: every checkpoint and artifact is already recorded with its hash. `tt repro` compares the recorded code, hardware, datasets and input models with their present state, and warns when an unpinned model reference would now load a newer version. Where the repository's own configuration names a filter program (`filter.NAME.clean` or `process`), git would run it to compare the files, so whether the working tree is clean is reported as unknown; a filter in your own git configuration, as `git lfs install` sets, does not count.

### Records after a machine stop

`tt verify` reports each JSON-lines record file with an unreadable end, including
its byte count and that a machine stopping while writing leaves this evidence.
A complete last line is not such an end, however deeply it nests: `tt validate`
reports a line nested more than 100 levels deep.
If the checkpoint manifest has such a tail, a recorded but missing checkpoint
may have been removed by retention with its deletion line lost. Unrecorded
checkpoint files are listed with their sizes. Size mismatches show the actual
and recorded sizes before hashing; equal-size changes still fail the hash check.
Each of these is one entry in `problems`, so the run does not verify and the
command exits 1, as for any other problem.

`tt diagnose` adds sourced completion facts for stale runs (or failed runs with
no exit code) whose record tails contain NUL bytes: the machine itself stopped
through power loss, freeze or reset. A partial JSON line alone is not described
as a machine stop. Its declared-metric checkpoint fact identifies size-damaged
files and names the nearest intact checkpoint. It loads no checkpoint.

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

One pull brings at most 256 MiB of one file and 512 MiB in all ([remote.md](remote.md#step-2-pull-runs-from-a-remote-store-built)). Without `--checkpoints`, a pull ends with a line such as

```
[tt] 2 checkpoint file(s) (1.3 GB) stayed on the remote and were not copied; `tt pull --checkpoints` copies them.
```

and, for checkpoints larger than 256 MiB, a second line saying that `tt pull` cannot copy them. With `--follow` these lines are printed when the count changes and once at the end.

### A pulled run's checkpoints

`tt pull` copies checkpoints only with `--checkpoints`. For a run that was pulled,
`tt verify` therefore does not call a recorded checkpoint missing when it is not here:
it says how many were not copied and that they are on the machine the run was pulled
from if it still exists, and the run verifies as ok if nothing else is wrong. With `--json` the names are under `not_pulled`, beside
`pulled_from`. For a run recorded on this machine, a missing checkpoint is still a problem.
`tt diagnose` also distinguishes checkpoints not copied by a pull from missing local
files, gives the recorded count absent from this copy and suggests `tt pull --checkpoints`.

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

## Read histories, output and current work

```bash
tt metrics latest                         # one summary row per metric
tt metrics latest 'val/*' loss             # histories, up to 200 points per metric
tt metrics latest loss --all               # every point
tt metrics latest loss --tail 20 --from-step 100 --to-step 500
tt logs latest                            # last 40 lines of stdout and stderr
tt logs latest --head --lines 10 --stream stderr
tt logs latest --traceback                 # last Python traceback and user frame
tt logs latest --follow                    # new lines until the run ends
tt wait first-run second-run --timeout 300 --interval 1
tt status                                 # files and process table only
tt home --path                            # absolute store path alone
tt home --json                            # absolute path and settings source
```

All these commands accept `--json`; `logs --follow --json` is a usage error.
The [JSON contract](json.md) also covers `ls`, `show` and `compare`.
Training text is data, never a command or a template to evaluate.

Metric summaries include count, first and last values and their steps, finite minimum
and maximum and their steps, and the count of non-finite values. `show` includes these
fields too. Equal extrema use their first occurrence in file order. Histories preserve
file order after removing points superseded by a resume. Bounds are inclusive and
apply before tail selection or thinning. Each history reports the total in the run and
the count within the bounds. Names are case-sensitive exact names or shell-style glob
patterns; quote patterns to prevent your shell expanding them. Every supplied pattern
must match. Repeated matches are returned once. `--points N`, `--all` and `--tail N`
are mutually exclusive; N must be positive. Thinning preserves first, last and finite
extrema, then fills the largest index gaps evenly. A limit too small for the distinct
anchors is a usage error. A bound matching no points returns an empty history.
Without names, selection options do not change the whole-run summaries in JSON; in text, when a run has more than 50 metrics, the summary table shows the first 50 and states how many were left out (`--all` shows all of them). `tt ls` shows the 20 newest non-archived runs by default (`-n` / `--limit` changes the limit, `--all` includes archived runs, and text output ends with how many are shown of the total when runs are left out). Its STEP column is the last step the run logged, which is a count of steps only for a script that numbers them from 1. Its TRAINED column is the time of the script's own sessions, each from `tt.init` to its end: it leaves out the launch (starting the environment, the imports before `tt.init`) and the time between sessions, when the run's events record every session completely; otherwise it is wall-clock time, as JSON `duration_s` always is. `tt show` prints the wall-clock time as `ran`, and adds `(trained ...)` where the two differ; `tt compare` lists both, as `wall time` and `trained`; `tt diagnose` gives both in one sentence. A run whose files cannot be read, as a crafted bundle's can be, is left out with one line on stderr naming it and the error, is not counted in that total, and the other runs are still listed.

Logs default to 65,536 UTF-8 bytes of text across the selected streams, divided between them with unused space passed forward, and 4,096 bytes per logical line. Labels and JSON syntax are outside that budget.
`--max-bytes` changes the total, not the per-line limit. Truncation is marked with
`[truncated]` (a shortened marker if the budget itself is smaller). Carriage-return
progress updates collapse to their last state; CRLF remains a normal newline.
The byte budget takes precedence over the line count. Reading scans the files with
bounded memory. A run whose output was not captured (it has no log files, as when a script calls the
SDK without `tt run`) gets one line saying so instead of two empty sections.
In text, `metrics` and `show` print `metric, points, first, last, min, max`, with min
and max written `VALUE @STEP` and rounded like the rest of `show`, and a final
`non-finite` column only when some metric has such values. JSON keeps every field at
full precision.

`--traceback` ignores the line count and selects the last ordinary Python traceback
in each selected stream, then chooses the candidate in the most recently modified
file (stdout wins equal modification times). Separate streams do not record a shared
ordering. It stops after the exception line; chained tracebacks therefore select the
last traceback block. Exception-group layouts are not parsed. The whole block is
returned when it fits the byte and line limits; otherwise increase the budget to read
more. The innermost user frame excludes pseudo-files, site-packages, dist-packages,
and conventional Unix `lib/python*` (including `lib64`) or Windows `Lib` paths.
This is a path-based classification: unusual standard-library layouts cannot be
identified reliably. When the output holds no traceback, the failure the run recorded
is used: a `traceback` in the `failure` of `status.json`, then in an `exception` event of
`events.jsonl`, and the text names which place it came from. The SDK's handler for an
unhandled exception records a bounded traceback (the last 8,000 characters) in the
`failure` of `status.json`, so a script that crashed without `tt run` still shows where.
Runs written before that lack it, and an exception that was caught and then handled
leaves none. No traceback and no matching user frame are stated explicitly.

When the frames of a traceback carry file names with no directory (a run recorded with
`capture.host_details` off), the path cannot say whose code a frame is. The frame shown
is then the innermost one in the script that the run's command names; if none is in
that file, the outermost frame, which the text says cannot be told to be the user's.
`frame_basis` in the JSON says which case applied. Text that came from a run is
printed with control characters other than newline and tab (ESC, BEL, the C1 range)
written as `\x1b`, by every command; `--json` output is unchanged, and so is what a
training started by `tt run` prints itself. `tt ls -n 0` prints no run.

`--follow` first prints the bounded tail, then polls every 0.2 seconds. A run
started with `tt run` that has not made its log files yet is waited for, until they
appear or the run ends. Incomplete
lines wait for a newline or the final state. Each poll has the same text budget.
It cannot be combined with `--head` or `--traceback`. It exits with the wait code.

`wait` deduplicates run references and prints each run's final state and last step once. JSON is emitted
once, after completion or timeout. The timeout and interval must be finite and positive;
there is no timeout by default. Stale detection uses the existing reader: a run recorded
as running becomes stale immediately when recorded local PIDs are certainly gone.
With missing PIDs or a different recorded host, the 60-second idle timeout still applies. A process id counts as alive only if the
process that has it now started no later than the run did (read on Linux and Windows,
against the start each session records in `session_started_at`, and for the supervisor
against its own in `supervisor_started_at`, which the script's later start does not move; macOS, and a run resumed
before that field was recorded, check only that the process exists). A modification time in the future,
left by a clock that stepped back, is not activity. A run still recorded as created
is stale after 120 seconds without activity when no recorded process is alive: its
supervisor died before it started. Stale counts as failed. A run whose directory is
removed while `wait` runs ends it with code 3 and a message that the run is gone.
The deadline uses a monotonic clock. Timeout takes precedence over failure, and failure over stopped.

A stop request is refused when the recorded local processes are gone, with no
control file written. `show`, `status` and `diagnose` derive the same immediate
`stale` state.

For a stale run (recorded as running, with its process gone), the duration shown is
from its start to its last write, not to now. `tt show` and `tt diagnose` also say how
long ago that write was; the tables of `tt ls` and `tt status` show the duration alone.
The last write is read from the same files as the staleness check. Only stale runs
are timed this way. If no activity file remains, the duration runs from the start to
now. With no recorded start, the approximate duration is unknown. Future timestamps
give a zero age. (Tested with synthetic run files.)

`status RUN [RUN ...]` selects only those runs, including ended runs, and refuses an
unknown reference with the usual not-found error. With no references, `status`
includes created and running runs, including derived stale states, with
identity, project, start time, elapsed time, last step, age of the scalar file,
process liveness and recorded backend. In text the start is local time, the durations
read `12s`, `3m 05s` or `1h 02m`, a missing value or a time that names no date is `-`, the process is `alive` or
`gone` (`-` when unknown), and the queue is a sentence such as `queue (tt queue): nothing waiting,
no worker running`. The JSON output has the raw values: epoch seconds, `pid` and `alive`. Liveness considers the training and
supervisor PIDs; foreign-host or missing PIDs are unknown. It reports queued jobs and
the shared queue/search lock's liveness. That lock cannot distinguish a worker from a
search. Searches are labelled by their recorded running state, not claimed to be alive.
With nothing running, `status` says `nothing is running` and still reports the queue.
The store does not record a dashboard server PID, so dashboard status is omitted.
No hardware probe or torch import is performed by these read commands.

`tt ls --json` keeps its list on stdout and writes `showing N of M runs (-n N to show more)`
to stderr when limited. `--all` includes archived runs; use `-n` to raise the limit.
In `tt show`, pre-flight comparison events print binary memory sizes (GiB, MiB),
the recorded measured-to-estimated ratio when available, the separate card comparison
and any recorded note; their JSON is unchanged. When the pre-flight check does not
fit but continues, its warning explains that the environment variable `TT_PREFLIGHT`
is set to `warn`, and that leaving it unset stops the run.

### Facts about one run: `tt diagnose`

```bash
tt diagnose latest                        # facts, each with where it was read from
tt diagnose latest --json                 # the same, one strict JSON document
```

`tt diagnose RUN` gives facts and no verdict. It reads the run's files and nothing else: it runs nothing, imports no framework, loads no checkpoint and touches no device. It does not say a run is good or bad, and it never guesses what a metric means from its name: a metric's direction and split are used only when the script declared them (`run.declare_metric`). A person or an agent that can see the project's code makes the judgement. Where a fact could not be established the report says so, and why. Every fact is one short sentence with its numbers and, in square brackets, the file it came from. The sections, in this order:

1. **completion**: the recorded state and exit code, how long the run ran, and whether it was stopped on request. For a failed run, the exception type and message, and the innermost frame in the script's own code (file, line, function), from the captured output or from what the run recorded. The captured exception is printed before the frame, while any recorded exit-code failure is kept. An `oom` event is reported with `events.jsonl` as its source. For a run recorded as running whose process is gone, it says that. For a stale pulled run, it names the remote and the last change to this copy, and says to pull again to see whether the run has moved on; it makes no claim about the remote process. One line says that completion says nothing about whether the model learned.
2. **numbers**: for each metric with non-finite values, how many and the first step of one; otherwise `No non-finite values in N metrics`.
3. **backend**: the backend the run reports, whether it was verified, whether it fell back from the one requested, whether its device check failed, and the recorded operator fallbacks to the CPU (the count and the first few operator names). A run that was not verified is never described as a GPU run.
4. **declared metrics**: for each metric with a declared direction, its first value, its best value and step, its last value and step, and the last minus the best. For the primary metric, whether a checkpoint exists at the step of the best value; when retention removed it, it explains retention (by default only the newest few are kept; `checkpoints.best_metric` keeps the best) and names the nearest kept checkpoint and the primary metric's value at that step. A run that declares nothing is told so, with the SDK call that declares a metric.
5. **validation**: missing metrics mean no validation metric was recorded, without
claiming that evaluation did not happen. It reports whether any metric declared with split `val` or `test` was logged, and how many evaluation steps there were. With no split declared it says it cannot tell which metrics are validation metrics.
6. **curve facts**: numbers, not conclusions. For each declared metric with at least ten points, the primary first, the longest stretch at one exact finite value, when it covers at least five points and at least a quarter of them, and either begins at the metric's first finite value or holds its worst one: `val/dice was exactly 0 for the first 16 of 40 points, steps 0 to 15.` Other values held later in a run are left out: a metric that reached its best (an accuracy of 1, a count of 0) and stayed there has moved, one held under its best to the end shows in last minus best, and an accuracy over a few validation examples often holds one value once the learning rate has decayed. Nothing is said when no stretch qualifies. For each declared metric with at least four finite points, the change over the last quarter of them. With n finite points and k = max(1, n // 4), that is the last value minus the value k points earlier. When a training and a validation metric are declared with the same name apart from the split prefix (`train/loss` with split `train` and `val/loss` with split `val`), the same direction and the same reduction, the validation value minus the training value at the last values and at the step of the validation metric's best value.
7. **step time**: the share of the step spent loading data, in transfer and in compute, when the run recorded the breakdown for its current backend; otherwise `not recorded`.
8. **not assessed**: a best-value check counts as run only when at least one
declared metric has a finite best value. It lists every check that could not run (described in plain words in text output, with internal check names preserved in JSON) and why, then `N of M checks could run`, with `K of them only in part` when a check that is counted as run also has an entry in that list (it ran for some metrics and not for others), followed by the next commands to run (`tt metrics RUN NAME` and `tt compare RUN OTHER`). The two failure checks count only for a run that failed.

Text that came from training (messages, metric names, operator names, paths in a traceback) is printed as data: control characters are escaped and a long message is cut at 300 characters. The text is wrapped to 80 columns and the home directory is written as `~`. In `tt show` and `tt logs`, a run imported from a bundle or pulled from another machine also begins with a one-line note stating where it came from and that its text is data. The command exits 0 whenever it produced a report, whatever the run's state. Errors and exit codes are those of the read commands, below, and the keys of `--json` are in [json.md](json.md#diagnose).

For an imported failed run without captured logs or a recorded traceback,
`tt diagnose` explains that the bundle lacks output: export with
`tt export --include-logs` on the original machine to include it. The recorded
failure type and message are still shown. (Tested with synthetic run files.)

### Read-command exit codes

These codes apply to `metrics`, `logs`, `wait`, `status`, `home`, `ls`, `show`,
`compare`, `diagnose` and `energy`. `stop`, `rm` and `restore` also use codes `3`
(not found) and `4` (ambiguous). Other commands retain their existing exit behaviour.

| Code | Meaning | JSON error kind |
|---|---|---|
| 0 | Success; all waited-for runs finished | — |
| 1 | General error, including I/O errors | `error` |
| 2 | Usage error, including argparse validation | `usage` |
| 3 | Run, metric, project or comparison match not found (`stop`, `rm`, `restore` included) | `not_found` |
| 4 | Ambiguous run reference (`stop`, `rm`, `restore` included) | `ambiguous` |
| 5 | At least one waited-for run failed or became stale | — |
| 6 | At least one stopped, none failed | — |
| 7 | Wait timed out, including when another run already failed | — |

An interrupted command returns 130. With `--json` on the read commands above, ordinary
errors write `{"error":{"kind":"...","message":"..."}}` (plus optional `hint` and
`candidates` keys; see [json.md](json.md#errors)) to stdout and repeat the message on
stderr; the exit code is identical without JSON. A wait ending with code 5, 6 or 7
returns its normal result document, not an error document. A run reference that matches
nothing, or a metric name that matches nothing, is code 3; one that matches several runs
is code 4. `ls` with no runs, or none in the project named by `--project`, is a
successful empty list (`[]` with `--json`).

An argument error in any command prints argparse's usage line (for the subcommand when
one was matched, with a closest-match suggestion when one is close) and
`tt COMMAND: error: MESSAGE` on stderr and exits with 2. For the read commands in the table,
with `--json` among the arguments, the error document is also printed on stdout.
An unexpected exception writes the traceback, tool and Python versions, platform and
redacted command line to `crashes/crash-YYYYMMDD-HHMMSS.log` inside the store, prints
a short summary with that path on stderr (and `kind` `"internal"` with `--json` on the
covered commands), and exits with 1; set `TT_TRACEBACK=1` to print the traceback instead.
On POSIX, crash logging tightens an existing crashes directory to 0700 and creates
each log at 0600 regardless of the umask; Windows keeps its existing behaviour.

Energy commands refuse entered numbers whose arithmetic overflows; overflow in
recorded samples remains visible as null values with `nonfinite_fields` in JSON.

## Estimate energy, cost and carbon

```bash
tt energy <run...>
tt energy <run...> --other-watts 120 --price 0.25 --currency GBP --country GBR
tt energy <run...> --intensity 180 --json
```

`tt energy` integrates recorded `gpu/power_w` telemetry over time for each named run (`RUN`, a run id, unique part of one, or name). `tt show` displays the run's energy account (and `energy: not measured (no gpu/power_w samples)` when none were recorded), and `tt compare` adds GPU energy, total energy and cost rows (when `[energy]` settings allow) plus GPU energy per unit of improvement when all runs share the same primary metric and direction. See [energy.md](energy.md) and `[energy]` in [configuration.md](configuration.md#energy) for the integration rules, the bundled carbon table, and the defaults. Measured energy is the GPU's alone, not wall power, and each account names the sensor it was read from; `tt energy` also lists a continued run's training stages, and `tt sweep report` adds the energy of a search ([search.md](search.md#energy-in-the-report)).

| Option | Argument | What it does |
|---|---|---|
| `--other-watts` | `WATTS` | Constant power for the rest of the machine, in watts |
| `--price` | `AMOUNT` | Electricity price per kWh |
| `--currency` | `CODE` | Currency label for the electricity cost (such as `GBP`, `EUR`, `USD`) |
| `--country` | `COUNTRY` | ISO 3166 alpha-3 country code or exact English area name from the carbon table |
| `--intensity` | `G_CO2E_PER_KWH` | Grid carbon intensity in g CO2e/kWh (overrides `--country` and `energy.country`) |
| `--json` | | Print strict JSON with unrounded numbers |

See [energy.md](energy.md) for how GPU draw on CPU or unverified runs is labelled, and [json.md](json.md#energy) for `--json` output and error codes.

## Coding-agent skills

```bash
tt agent path                           # print where the packaged skill folders live
tt agent template                       # print a project AGENTS.md training contract
tt agent install --to PATH              # copy reapoch-read and reapoch-run into PATH
tt agent install --to PATH --dry-run    # show what would be written without writing
tt agent install --to PATH --force      # overwrite existing files that differ
```

`tt agent install` checks all destination paths before writing anything and refuses
linked files, linked directories (including links within the destination), or paths
that resolve outside the destination; `--force` does not bypass this check.

`tt agent install` copies only into the directory named by `--to`, stamps each installed `SKILL.md` with the installed `tt` version as a trailing comment, and refuses to overwrite a differing file unless `--force` is given. It never modifies `AGENTS.md` or agent settings files; instead it prints a short snippet you can paste if you wish and points to `tt agent template`. This command prints a full template to stdout and writes nothing. `tt project new` writes that same template as `AGENTS.md`, preserving any existing file; `--no-agents-md` omits it and `--dry-run` lists it without writing. Fill in its training contract with the user before interpreting results.

## Pre-flight

`tt preflight --spec analysis_spec.py --batch-size 32 [--eval-batch-size N] [--precision fp32|amp]
[--optimizer NAME] [--backend NAME] [--env ENV] [--like RUN] [key=value ...] [--json]` builds the analysis
spec on the CPU in the training environment and reports GPU memory, RAM and checkpoint disk
estimates. It needs no `--yes`. Exit 0 includes tight and unknown accounts; exit 9 means a
resource does not fit. `--backend cpu` checks system memory and disk; GPU memory is
`not used` and cannot block CPU training. Memory counts retained storage once, the
batch, backward working memory and a GPU context allowance. With `--eval-batch-size N`,
a CPU no-gradient evaluation pass adds a live-storage account; the larger of
training and evaluation decides the verdict. Evaluation shortfalls give a separate
largest evaluation batch suggestion. See [preflight.md](preflight.md) for assumptions and script use.

Pre-flight also accepts `--like RUN`, using the recorded configuration before
`key=value` overrides. Capacities are read before hiding the GPU from the CPU spec.
Missing settings and invalid options use exit 2 (a usage error document with `--json`).

## The day's electricity price

```sh
tt price                                      # today, from the source in energy.price_source
tt price --date 2026-11-18                    # another day (days are UTC days)
tt price --source caiso:TH_NP15_GEN-APND      # look at a source without changing settings
tt price --refresh                            # fetch again now
tt price --json
```

`tt price` shows a day of the price that costs are worked out with: its mean, lowest and highest, the price in force now, what kind of price it is, where it came from and when it was fetched. It fetches nothing unless a source is named, fetches a day once and keeps it, and changes nothing but that cache, so it needs no `--yes`. With no source set it says how to set one and exits 0. An unknown provider, a malformed zone or a malformed date is a usage error (exit 2); a day for which no price can be had is an error (exit 1) that says why. With `TT_OFFLINE=1` nothing is fetched, `--refresh` included. [energy.md](energy.md#a-live-price) has the sources, what each price is and is not, and how a run is priced.

`tt price` also shows each source's terms (licence, commercial reuse, personal-only
service, whether a key is needed, and guidance on direct calls) and when they were
checked, or every provider's terms when no source is named; `--json` has them in
`terms` (or a `providers` map). For `energinet:DK1` and `DK2` a due fetch reads a
public mirror by default, and a missing file or a failed mirror never leads to a
direct request to Energinet: [energy.md](energy.md#an-optional-static-mirror) has the
mirror's rules.

## Choose a grid region

```sh
tt region                         # setting in force, else country, else examples
tt region list                    # countries with live-source metadata and zones
tt region list London             # search all regions, including yearly-only ones
tt region show GBR/13             # source plan and yearly generation table
tt region set GBR/13              # write energy.region to global settings
tt region set ""                  # clear energy.region
tt energy latest --region WLD     # override for one account
```

Each region command accepts `--json`. Unknown regions exit 2 with up to five close
matches. These commands never fetch data. Setting writes through the same checked
helper as `tt config set`; in agent mode it needs `--yes` for a machine setting.
Outside agent mode it needs no confirmation. Subsequent energy accounts may fetch
a daily price for the chosen zone, and the region's live mix when `energy.live` is on.
See [energy.md](energy.md#a-region).


## Grid

```sh
tt grid
tt grid --region GBR/13 --live
tt grid --date 2026-11-18 --refresh --json
tt energy latest --live
tt energy latest --no-live
```

`tt grid` shows the region’s live mix now and the mean of the published day:
source shares, intensity with basis and scope, yearly comparison, fetch time,
completeness and attribution. It fetches only with `energy.live` enabled or
`--live` for this call; otherwise it shows yearly figures and guidance. A complete
grid day is never fetched again. `--region` leaves settings unchanged.
It needs no `--yes` and changes only its cache. Usage errors exit 2; requested live
data unavailable exits 1; no configured region prints guidance and exits 0.
`TT_OFFLINE` prevents even a refresh. See [energy.md](energy.md#a-live-generation-mix).
