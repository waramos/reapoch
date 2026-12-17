# Training library callbacks

Install Reapoch in the environment that already contains your training library.
Neither integration is imported by `import training_tracker`. Importing a callback
without its library raises an `ImportError` naming the package to install.

## Transformers

```python
from transformers import Trainer
from training_tracker.integrations.transformers import TrackerCallback

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    callbacks=[TrackerCallback(project="fine-tuning", name="adapter-run")],
)
trainer.train()
```

This also targets PEFT models and trainers derived from `Trainer`, including
`SentenceTransformerTrainer`. Training arguments use `to_sanitized_dict()` when
available, otherwise their attributes. Model configuration, PEFT adapter
configuration, total and trainable parameter counts, and parameter devices are
recorded as config. Configuration copies are bounded to six nested levels, 128
entries per container, a 2,048-node budget, and 2,048 characters per string;
unsupported objects are represented by their type name. SDK credential redaction
still applies. Bounds apply to training arguments and hyperparameters too.

Numeric logs use the current `state.global_step`, including evaluation logs.
`loss`, `learning_rate`, `grad_norm` and `epoch` become `train/loss`, `train/lr`,
`train/grad_norm` and `train/epoch`. Prefixes `eval_`, `test_` and `train_` become
`eval/`, `test/` and `train/`. Existing slashes and other names are kept.
Non-numeric values and booleans are skipped. Three names are changed so that they
do not collide or sit outside a group: the closing summary's `train_loss`, which is
the mean loss of the whole training, becomes `train/loss_mean` (under `train/loss`
it would land on the last step's own loss); `num_input_tokens_seen` becomes
`train/input_tokens_seen`; `total_flos` becomes `train/total_flos`. With
`include_num_input_tokens_seen=True` the Trainer logs its own
`train_tokens_per_second`, recorded as `train/tokens_per_second`; the callback adds
no token rate of its own.

The callback declares each metric it knows once, when it writes the first value for it,
never before (`run.declare_metric`; [api.md](api.md#metric-and-task-declarations)):
`train/loss` (min, split `train`) on the first training log that holds it, `eval/loss`
(min, split `val`) on the first evaluation log that holds it, and the metric named by
`metric_for_best_model` when its first value arrives, as the primary metric under the
name the callback records it as (`eval_accuracy` and `accuracy` both become
`eval/accuracy`), with the direction `greater_is_better` gives (`max` when true, `min`
when false) and split `val`. Transformers fills `greater_is_better` in when only the
metric was named; if it is still unset nothing is declared as primary. The script's own
declarations win: if the run already has a declaration for a metric, the callback leaves
it alone, and if the run already has a primary metric, the callback does not replace it.
A training that fails before its first log or never evaluates leaves no unused
declarations behind. With the declarations that are made, `tt ls`, `tt show`,
`tt compare` and `tt diagnose` can name the best evaluation.

Saving records an `external_checkpoint` event with the step and the conventional
`output_dir/checkpoint-N` directory. Custom checkpoint layouts are not detected.
When the Trainer has chosen a best checkpoint, the end of training records a
`best_checkpoint` event with its path and metric.
The SDK has no public external-directory checkpoint registration call: files are
not copied, managed for retention, or made resumable by Reapoch.

## Lightning

```python
from lightning.pytorch import Trainer
from training_tracker.integrations.lightning import TrackerCallback

trainer = Trainer(callbacks=[TrackerCallback(project="classification")])
trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
```

The callback tries `lightning.pytorch`, then `pytorch_lightning`. When both are
installed it uses `lightning.pytorch`; use that Trainer with the callback.
It records module hyperparameters, the trainer's main loop settings, parameter
counts and devices. It reads `callback_metrics` at `trainer.global_step`: after a
training batch, at the end of a training epoch, at the end of a validation, and at
fit end. `train_`, `val_` and `test_` become slash prefixes; names already
containing a slash and other names are kept. Scalar tensor-like values are
supported; vectors are skipped.

Lightning keeps a validation metric in `callback_metrics` until the next
validation, so the callback sorts metrics by where they change. What a validation
sets or changes is written at the end of every validation, including a value that
stays the same. Everything else is written after a training batch when its value
has changed, so a training metric that repeats exactly is not written again. The
two validation batches Lightning runs before training (its sanity check) are not
recorded. Standalone validate, test and predict runs are not tracked.

The Lightning callback declares nothing. Lightning metric names carry no direction
(`val_acc` and `val_loss` look alike to it), and Reapoch does not guess a direction from
a name. A script that knows its metrics can call `run.declare_metric` itself on the
run (`tt.active_run()`), after the fit has started.

`on_exception` records an `exception` event with a formatted traceback and finishes
an owned run as failed. The SDK has no public failure-summary setter, so the
traceback is in events rather than the status failure field. A `KeyboardInterrupt`
finishes the run as stopped. The Transformers Trainer has no hook for a training that
raises, so a run the callback started stays open until the process ends or the next
training begins; that one finishes it as failed, with an `incomplete_training` event,
and then starts its own run. A training that raises and is never followed by another
ends with the process.

## Ownership, timing and limits

Only the world-zero/global-zero process writes. At start, the callback calls
`tt.init`, which joins a supervising `tt run` through its usual environment
variables. Trainer command-line arguments are not parsed as Reapoch overrides.
A callback closes the SDK run it initialised, including a supervised attachment.
If a script already has an active SDK run, the callback borrows it and leaves it
open. Its config is frozen: callback metadata is instead an `integration_config`
event with credential redaction.

When training is continued from a checkpoint with `resume_from_checkpoint`
(Transformers) or `ckpt_path` (Lightning), a **new run** is started (unless the
script already has an active SDK run) and it is **not** joined to the earlier
run's record. Because each callback logs metrics and `train/step_wall_seconds`
at `state.global_step` (Transformers) or `trainer.global_step` (Lightning), the
new run's recorded steps continue from the checkpoint's global step rather than
restarting at zero. It is joined to the earlier run's record only when the script
runs under `tt resume` (or with `TT_RESUME_FROM` set), in which case `tt.init()`
follows the SDK's existing resume and config policy (keeping the earlier
`config.json`, recording differences in `config_changed_on_resume` when that
file is a readable object, and judging
resumed steps from SDK checkpoints only, since callbacks record framework
checkpoints as `external_checkpoint` events rather than through `run.checkpoints`).

At each training step end (Lightning: batch end), `run.should_stop()` sets the
library's stop flag. The SDK caches stop-file checks for half a second, so very
short steps can delay observation. Ordinary `tt stop` ends the owned run as
stopped. Epoch-boundary stops and epoch budgets are not implemented here.
Callback errors emit one warning event per callback instance, or a Python warning
if no run exists, and do not escape into training. Later hooks still run.

For a single parameter device, the callback calls the torch integration's
`select_device` with that explicit backend/index, strict selection and
`probe=False`. This records the backend through `register_backend`, checks its
availability, and avoids running capability kernels. CUDA on a HIP torch build
is labelled ROCm. Multiple devices or an unsuccessful selection leave the
observed devices in plain config; no verified backend is claimed for them.
Parameterless models cannot establish a backend. No model is moved.

`train/step_wall_seconds` measures step-begin to step-end (Lightning: batch-begin
to batch-end). Transformers gradient accumulation can span several microbatches;
Lightning's measurements are per batch even when the global step is unchanged.
The SDK has no public call to ingest an external duration into its timing stream.
These durations are therefore scalar metrics, not `metrics/timing.jsonl` records.
They are unsynchronised host wall time, may omit outstanding accelerator work,
and omit work outside those hooks.
Callbacks cannot distinguish data loading, transfer and compute: the breakdown
is coarser than explicit SDK `run.timed` and `run.phase` instrumentation. No fake
data/transfer/compute attribution is made.

## What has been run

The tests in the repository use fake library modules. Beside them, both callbacks
were run by hand against the real libraries on 2026-11-17, on Linux, on the CPU:
Transformers 5.23.0 with a one-layer GPT-2 built from a configuration (no weights
downloaded), and Lightning 2.6.6 with a small fully connected model, on PyTorch
2.15.0. Checked: a run started by the callback and a run under `tt run`, the
metric names and steps, evaluation and validation on the right steps, the
checkpoint events, a failure during training, and a stop request. On hosted
NVIDIA cards (Linux), the Transformers callback recorded ESM-2 fine-tunings on a
T4, an L4 and an A100, and the Lightning callback a ResNet-18 on CIFAR-10 on a T4.
Not run: Windows, macOS, several processes, PEFT, and the older
`pytorch_lightning` package.
