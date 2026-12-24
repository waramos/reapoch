# Reapoch: Architecture Plan

**Status:** Draft v0.1 · **Date:** 2026-11-13 · **Product:** Reapoch (Python package `reapoch`, import `training_tracker`, CLI `tt`)

A local-first system for training deep learning models on consumer AMD hardware and keeping an honest record of what happened: what ran, on which backend, in which environment, how fast, and with what result.

This document specifies the architecture. Section 20 defines the build order, records which milestones are implemented, and lists where the code differs from the original plan. A passage that describes something not yet built says so.

---

## 1. Purpose, scope, non-goals

### Purpose

1. Give every training run a complete, durable, self-describing record without any server or account.
2. Make the hardware and backend part of that record, because on consumer AMD hardware the backend is the thing most likely to be silently wrong.
3. Provide a live local dashboard for watching and comparing runs.
4. Keep working unchanged when the GPU, the operating system, or the PyTorch backend changes.

### In scope

- A Python SDK for logging from a training script.
- A launcher that runs scripts in the right environment, supervises them, queues them, and resumes them.
- A file-based run store and a rebuildable index database.
- A local web dashboard with live updates.
- Checkpoint management and a small model registry.
- Static, shareable reports.

### Non-goals

- Multi-user collaboration, accounts, role-based access, or cloud hosting.
- Distributed or multi-GPU training orchestration.
- Dataset versioning in the DVC sense. We fingerprint data; we do not store it.
- Serving or deployment pipelines.
- Replacing PyTorch training code with a framework. A Trainer is optional and comes late (section 16).

---

## 2. Use cases and constraints

### Workloads this must serve

| Workload | Shape | What it needs from the tracker |
|---|---|---|
| Small generative models (MNIST autoencoders and VAEs) | Minutes per run, many runs | Fast run comparison, config diff, cheap sweeps |
| Small models trained on top of frozen pretrained encoders | One expensive embedding pass, then a small network; sometimes trained on a hosted notebook service | Importing remote runs, image and audio artifacts, baseline comparison |
| Embedding analysis and probing of large pretrained models | Inference-heavy, VRAM-bound, long extraction jobs | VRAM telemetry, resumable jobs, dataset fingerprints |
| Convolutional vision models exported to ONNX | Convnets, exported for use outside Python | Checkpoint lineage, export fidelity check |

### Development hardware

| Component | Value |
|---|---|
| GPU | Radeon RX 5700 XT (RDNA1, 8 GB) |
| CPU | Ryzen 7 3700X |
| OS | Windows 11 |
| Environments | One per backend: pixi environments and a plain virtual environment |

### Constraints that drive the design

1. **The development GPU is outside ROCm's official support list, and there are two ways to train on it anyway.** The first is a nightly ROCm build of PyTorch for Windows, the preferred GPU backend for now: a torch 2.15 pre-release with the `gfx1010` device package, in a plain Python 3.12 virtual environment rather than a pixi environment. In the authors' measurements on a convolutional vision workload it ran at about 12x the speed of the CPU and 33x that of `torch-directml`. This was measured on the author's machine before this project existed; the repository holds no script or stored result that reproduces it. The repository's own benchmark, `examples/nuclei_unet`, has run this card on Linux only: at 16 base channels, 52 to 65 images/s under AMD's nightly ROCm build against 9.6 on the CPU, at the same validation Dice of 0.893 ([docs/limits.md](docs/limits.md)); DirectML has not run it. The nightly build is unofficial for this card, nightlies are dated rather than versioned, and a later nightly may drop the device package. The second is `torch-directml`, pinned in its pixi environment to torch 2.4.1 on Python 3.11. Microsoft describes DirectML as being in maintenance mode (section 22), so that backend is frozen but stable. The two builds both install as `torch` and cannot share an environment. Neither can be assumed, so **the backend must be swappable per run** (section 8).
2. **Training environments do not share a Python version.** The DirectML environment is Python 3.11, ROCm builds target their own Python version, and Kaggle has its own. Anything imported by a training script must install everywhere.
3. **8 GB of VRAM.** Out-of-memory failures, effective batch size under gradient accumulation, and peak VRAM are routine concerns, and DirectML exposes no `torch.cuda` memory API to read them from.
4. **One GPU.** Jobs run one at a time. Sweeps are a queue, not a scheduler.
5. **The platform will change.** The same tracker has to work on newer AMD GPUs, which ROCm supports officially, and on Linux.

---

## 3. Prior art and gap analysis

The design borrows deliberately. The table lists what each tool does well, why we did not adopt it for this use case, and what we take from it.

The third column is the authors' experience of using these tools for the workloads in section 2, written in November 2026. It is not an audit of their current releases, and each project's own documentation (section 22) is the authority on what it can do. Where a statement rests on a public source, the source is named.

| Tool | Strength | Why we did not adopt it | What we borrow |
|---|---|---|---|
| **MLflow** | Open source, self-hosted, full lifecycle, model registry | Built around a full model lifecycle that these workloads do not need; we wanted a closer live view of one running job than we got from it | Run / params / metrics / artifacts data model; registry concept of promoting a run's output to a named version |
| **Weights & Biases** | Live charts, system metrics, sweeps, reports | Built around a hosted service; we wanted every run to stay in plain files on the local disk | `init` / `log` / `finish` API shape; live dashboard UX; system metrics panel; sweeps; reports |
| **TensorBoard** | Zero setup, reads local files, good low-level inspection | A viewer for event files, not a record of runs: in our use it became cluttered across many runs and kept no provenance | "Just read local files" operating model; scalar and histogram views |
| **Trackio** | Local-first, W&B-compatible API, small codebase | Lightweight by design: its documentation calls it "not fully-featured". Its dashboard is built on Gradio | Proof that a small local-first tracker is viable; API compatibility as a migration aid |
| **Aim** | UI built for comparing very many runs | Windows support was not there when we looked: the project's tracker has an installation failure on Windows open since 2022, and a pull request adding Windows support was closed without being merged. Not re-checked against current releases | Run comparison and grouping UX |

### Gaps we found

These are the reasons to build rather than adopt. They describe the tools as the authors used them, not every tracker that exists.

1. **Backend truth.** None of the tools we used recorded which compute backend actually executed a run, or flagged a "GPU" run that had silently fallen back to the CPU. We have had that failure happen.
2. **AMD telemetry on Windows.** The GPU metrics we saw in these tools came from NVIDIA's management library. We found nothing that reports GPU load and VRAM for an AMD card running under DirectML on Windows.
3. **Where the time goes.** The tools we used log step time as one number. In our own benchmarking, a naive end-to-end GPU timing understated compute throughput by about 10x, because it was mostly measuring host-to-device transfer. This was measured on the author's machine before this project existed; the repository holds no script or stored result that reproduces it. Training needs the same separation.
4. **Environment as data.** Lockfile hash, environment name, driver version, and exact torch build were not first-class in any of them, yet they are what differs between a run that works and one that does not.
5. **Portable offline runs.** A run made on Kaggle should land in the same store as a local run, with no account or sync service.
6. **Research discipline.** None of them asked for a prediction before the result exists, or tied a run to a declared baseline.

### What is and is not differentiated

Another general experiment tracker is not a contribution. The defensible position is narrower: **a tracker that treats consumer AMD hardware as the primary target and makes hardware truth part of every run.** Gaps 1 to 4 are the public value of this project. Gaps 5 and 6 are workflow fit.

---

## 4. Design principles

1. **Files are the source of truth.** A run is a directory. Everything else, including the database, can be deleted and rebuilt from run directories.
2. **Training never depends on the tracker being up.** The SDK writes local files and nothing else. No sockets, no server, no background service.
3. **The SDK has no dependencies.** Standard library only, Python 3.11 or newer.
4. **Record, do not assume.** Backend, device, capabilities, and environment are probed and written down. A mismatch between what was requested and what ran is an event.
5. **Measure honestly.** Timings separate data loading, transfer, and compute, and synchronise the device before reading the clock.
6. **Platform differences live behind probes.** Core code uses `pathlib`, stores no drive letters, and uses no POSIX-only or Windows-only mechanism without a counterpart.
7. **Human-readable first.** JSON and JSONL, inspectable with a text editor. Binary formats only where size forces it.
8. **Append, do not rewrite.** Append-only files survive crashes and avoid Windows file-locking problems.
9. **Works offline.** No CDN and no telemetry. A network call happens only where the user turned one on (an electricity price, a live generation mix) or asked for one (`tt pull` over the user's own `ssh` or `colab ssh`, and the package tool that `tt env create` runs).

---

## 5. System overview

```
 TRAINING SIDE (any environment, Python 3.11+)       VIEWING SIDE (own env)
 ------------------------------------------          ----------------------------

  tt run  (launcher / supervisor)
    |  resolves env, captures provenance,
    |  samples system telemetry, watches child
    v
  train.py
    |  import training_tracker as tt
    |  tt.init() / run.log() / run.checkpoints
    v
  +-------------------------------+                  +-------------------------+
  |  RUN DIRECTORY (source of     |   poll offsets   |  Indexer                |
  |  truth)                       | <--------------- |  tails files, ingests   |
  |  run.json  config.json        |                  |  into SQLite (WAL)      |
  |  provenance.json  status.json |                  +-----------+-------------+
  |  metrics/*.jsonl events.jsonl |                              |
  |  stdout.log  checkpoints/     |                              v
  |  artifacts/  annotations.jsonl|                  +-------------------------+
  +-------------------------------+                  |  API server (FastAPI)   |
                ^                                    |  REST + server-sent     |
                |  stop-file, annotations            |  events, 127.0.0.1 only |
                +----------------------------------- +-----------+-------------+
                                                                 |
                                                                 v
                                                     +-------------------------+
                                                     |  Dashboard (browser)    |
                                                     |  React + TS + uPlot     |
                                                     +-------------------------+
```

The two sides share only the filesystem. The training side works with the viewing side absent. The viewing side never imports torch.

### Layers

| Layer | Contents | Depends on |
|---|---|---|
| L0 Store | Run directory format, readers and writers | Standard library |
| L1 SDK | `init`, `log`, timers, checkpoints, events | L0 |
| L1 Probes | Hardware, GPU telemetry, environment, git | Standard library, OS facilities |
| L1 Torch helpers | Device selection, capability probing, torch checkpoint I/O | L1 SDK, torch (optional import) |
| L2 Launcher | `tt run`, supervisor, queue, sweeps, resume | L0, L1 |
| L3 Index and server | Indexer, SQLite, API, live stream | L0, FastAPI, uvicorn |
| L3 Dashboard | Single-page app | Server API |
| L4 Trainer | Optional loop owner | L1, torch |
| L4 Analysis | Loss-landscape, attribution, representation and interpretability analyses of a finished run | L1, torch |

---

## 6. Run directory specification

### Store layout

```
$TT_HOME/                       or the `store` setting; default: ~/.training-tracker (keeps its earlier name)
  .gitignore                    holds `*`, so a store inside a repository is never committed
  projects/                     each project's dashboard appearance, copied from its settings at run start
  index.sqlite                  rebuildable index
  capabilities/                 cached backend capability probes
  queue/                        one file per job, and the worker's lock
  sweeps/                       one file per search with cuts, and per noise measurement (section 11)
  models/                       registered model versions (section 15)
  cache/                        hardware description, dataset fingerprints, smoke results
  trash/                        runs removed with `tt rm`, and runs that `tt import --force` or `tt restore --force` replaced
  journal.jsonl                 one line for each run moved to the trash, restored or deleted for good; appended only
  journal.lock                  held while a run is moved in or out of the trash, or declarations are merged
  staging/                      a bundle being imported, until it is checked and marked
  envs/                         environments created with `tt env create --in-store`, `.work/`, `.jobs/`
  remotes/                      per-remote pull state (`<name>.json`)
  runs/
    <run_id>/
```

Runs are stored flat, not nested under a project. The project is a field in `run.json`. This lets the launcher create the run directory, and start capturing output into it, before the script has said which project it belongs to.

The store holds no settings file. Settings are layered files outside it: one per user, and two per project (section 7). A `config.toml` inside the store, which earlier versions read, is no longer read.

`TT_HOME` should sit on a local disk. SQLite in WAL mode is not safe on network shares.

The store holds command lines, uncommitted diffs, logs and checkpoints. On Linux and macOS every directory the tracker creates in it is readable by its owner only (section 19).

### Run identity

`run_id` is `YYYYMMDD-HHMMSS-xxxx`, where `xxxx` is four random base-36 characters. It is safe as a directory name on both platforms. Ids sort chronologically only down to the second. The index, the API, and the command line (`tt ls`, and `latest`, `last`, or `-1` as a run reference) all order runs by their recorded `created` time (falling back to `0.0` if missing), and by `id` only between runs with the same `created` time. Each run also has a human-readable `name`, which need not be unique.

### Files in a run

| Path | Written | Content |
|---|---|---|
| `run.json` | Once at init | `schema_version`, id, name, project, group, tags, created time, question, prediction, baseline reference |
| `launch.json` | Once, by `tt run` | What the launcher was asked to do: the command with credential values replaced, working directory, backend and environment. `tt resume` reads it |
| `config.json` | Once at init | Fully resolved configuration, frozen, with credential values replaced (section 19) |
| `provenance.json` | Once at init | Git, environment, packages, hardware, backend, command, seed, dataset fingerprints, the settings in effect, and the `local` block (section 10) |
| `status.json` | On state change only | Current state, PIDs, host, start and end times, `session_started_at` (Unix seconds, written when each session's process has begun, so that a later process given the same id is not taken for the run; absent in runs recorded before this field, for which the first session's `started_at` is used and a resumed run cannot be told this way), exit code, failure summary, and `epochs`: how many epochs the script said it completed (`should_stop(at="epoch", epoch=...)`), absent when it never said. `failure` is `{type, message}`; for an unhandled exception the SDK's handler adds an optional `traceback` (string, the traceback as Python prints it, cut from the front to its last 8,000 characters and marked `[truncated]` when cut; absent in older runs and when the failure came from the launcher or a handled exception). The `run_end` event carries `failure` without it |
| `grid.json` | Optional; atomically written at first SDK init with energy.region or energy.country; never replaced on resume | Schema (`2`, reader also accepts `1`), price provenance includes the checked provider `terms`; `created_at` (Unix seconds), region path, price/mix/carbon plan with per-quantity provenance, and creation-time energy `settings` (`region`, `country`, `price_source`, `live`, `g_co2e_per_kwh`). No fetch; a failed write warns without failing training. Old runs lack it and use configuration |
| `declarations.json` | Optional; read, merged and atomically replaced under the store lock on `declare_metric` or `declare_task` | Schema (`1`), declared `task`, `primary` metric, and per-metric `direction` (`min` or `max`), `split`, `reduction`, and `unit`. Absent when nothing is declared; old runs lack it and old readers ignore it |
| `metrics/scalars.jsonl` | Appended | One line per `log` call |
| `metrics/system.jsonl` | Appended | Telemetry samples; also serves as the heartbeat |
| `metrics/timing.jsonl` | Appended | Step phase breakdown for profiled steps |
| `events.jsonl` | Appended | Lifecycle, warnings, fallback detections, OOM, resume markers |
| `annotations.jsonl` | Appended | Edits made later from the dashboard or CLI: tags, the note, archive flag. Readers take only lists of strings as tags and only `true` or `false` as the flag, as those two write them |
| `lineage.jsonl` | Appended | Inputs the run declared: a registered model, a checkpoint file, another run (section 20) |
| `stdout.log`, `stderr.log` | Appended | Captured by the launcher |
| `supervisor.log` | Appended, optional | The supervisor's own `[tt]` messages, written only for a run started with `tt run --detach` (it has no terminal to print them to). Older runs and foreground runs lack it |
| `checkpoints/` | Managed | Checkpoint files and `manifest.jsonl` |
| `artifacts/` | Managed | Images, audio, plots, exported models, the uncommitted diff `dirty.patch`, and `manifest.jsonl` |
| `artifacts/activations/` | By an `ActivationRecorder`, when a script uses one | What a fixed batch of inputs does to chosen layers at points in training: `step-NNNNNNNNN.pt` (a float16 tensor, samples by units, for each layer) and `index.jsonl`, appended to and never rewritten. Each index line has `schema` (1), `step`, `t`, `file`, `probe` (a checksum of the batch), `samples`, `layers`, `widths` and `max_units`; a step recorded twice is read as its later line |
| `analysis/` | By `tt analyze` | One JSON record per analysis result and `manifest.jsonl`; images go under `artifacts/analysis/` |
| `control/stop` | Atomically replaced to request stop; removed to cancel | JSON `{"kind":"step"}` or `{"kind":"epoch"}`; an empty legacy file means `step` |

The default electricity-price mirror (`energy.mirror`, for Energinet DK1 and DK2
only: `DEFAULT_MIRROR_SOURCES` in `store/prices.py`) and its rules are in
[docs/energy.md](docs/energy.md#an-optional-static-mirror).


`config.json` is JSON rather than YAML because the standard library cannot write YAML and the SDK takes no dependencies. Hand-written configuration files may be TOML, read with `tomllib`.

XPU backend descriptors may include optional `has_fp64`, `has_fp16`,
`xpu_fallback_env` and `xpu_debug_fallback_env` fields. Existing `device_name`,
`driver` and `vram_total_mb` fields hold the available device properties. Missing
queries omit their fields; old runs have no XPU fields and readers ignore
unknown optional keys. XPU memory samples use the existing allocator metrics
`gpu/torch_allocated_mb`, `gpu/torch_peak_mb` and `gpu/torch_reserved_mb`, plus
optional `gpu/free_mb` and `gpu/total_mb` for a successful device-wide query.
Allocator figures do not describe the whole device. The existing optional
checkpoint `rng_state.xpu` list contains one CPU RNG tensor per device; it is
captured only when a model parameter or buffer is on XPU. No schema change is
needed for these optional descriptor and metric keys.

Pre-flight adds optional events only, without changing the run schema or files.
`preflight` holds a `report`, optionally with `mode`, `cpu_pass_bytes` and
`sources.system`. `preflight_refused` holds the failing `resources` and recorded
`suggestions`; it means the model was stopped before moving to the GPU.
`preflight_skipped` holds a `reason` and the `dtype` of weights that were not measured.
New `preflight_comparison` events use `estimated_allocator_bytes`,
`measured_peak_bytes`, `allocator_measured_to_estimated_ratio` and `source`,
excluding context on both sides. Legacy `estimated_bytes` and
`measured_to_estimated_ratio` are absent in new events. Optional `card` gives
`measured_peak_bytes`, `estimated_low_bytes`, `estimated_high_bytes` (including
context) and the measurement `source`. Old readers ignore these optional fields;
new text readers still accept legacy comparisons. See docs/json.md for details.

### Scalar line format

```json
{"step": 1200, "t": 1794581523.412, "m": {"train/loss": 0.4127, "lr": 0.001}}
```

- `t` is Unix time in seconds.
- Metric keys use `/` for grouping, which the dashboard turns into chart sections.
- NaN and infinities are written as the strings `"NaN"`, `"Infinity"`, `"-Infinity"`, since JSON has no literals for them. The first occurrence per key also writes a `nonfinite_metric` event.
- Writers buffer and flush at most once per second. Readers ignore a trailing partial line, which is what a crash leaves behind, and skip any other line that does not parse, as a crafted file's can be, and any line nested more than 100 levels deep, except in `metrics/scalars.jsonl`, whose readers keep only a point's step, time and numbers. A JSON file nested more than 100 levels deep is read as unreadable. The SDK keeps what it writes within that: in a config, an event field, an artifact or input record, a provenance amendment or a backend descriptor, containers nested more than 64 levels deep are replaced by `[nested too deeply]`, with one warning per run, and `tt promote` bounds a model's record at 100 levels the same way. Scalars and step timings, which hold only numbers, are not checked.

### Machine stops and checkpoint durability

Checkpoint saves and derived tensor artifacts (`analysis/activations.py` and
`analysis/sae.py`) sync the temporary file through a writable handle before
renaming it, then sync the directory on POSIX before hashing and recording the
manifest entry. Windows skips directory sync. Unsupported sync operations warn
once per manager and saving continues; durability then depends on the file system.
A process crash cannot expose a partially written temporary file at its final
name; surviving a machine stop additionally depends on successful sync and the
storage honouring it. Metric and log writes are not synced on every write.

On reopening, checkpoints whose size differs from the manifest are excluded
from resume selection and retention, but left on disk as evidence. Older entries
without a size remain eligible. The optional `checkpoint_damaged` event has
`file`, `step`, `recorded_size` and `size_found`; old readers ignore this event.
The manager's `damaged()` entries retain the original manifest fields and add
`size_found`. Equal-size corruption still needs `tt verify`'s hash check.

### Single writer rule

One process writes to a run. Calling `tt.init()` in a spawned child process (`multiprocessing.parent_process() is not None`, such as a Windows DataLoader worker that re-imports the training module under the `spawn` start method) emits a single warning in that child and returns a `NullRun`, whose methods are silent no-ops (`timed` yields from the iterable, `phase` is a no-op context manager, and `should_stop` returns `False`). On an existing `Run`, `tt.init()` records the owner PID (`_owner_pid`): calls to `log`, `event`, `log_artifact`, `timed`, and `finish` from any other PID are silent no-ops without a warning, while `phase`, `should_stop`, `dataset`, lineage, and provenance calls do not check the PID.

Metric and task declaration updates hold the store's existing `journal.lock`
while reading, merging and atomically replacing `declarations.json`. Independent
processes preserve each other's declarations; scalar logs still require one writer.

### Run state machine

```
            +---------> finished
 created -> running --> failed      (non-zero exit or uncaught exception)
            +---------> stopped     (stop-file honoured, or user interrupt)

 stale: derived when a run is read, never written by the run.
        Condition: state is "running" and recorded local processes are certainly gone,
        or state is "running", none of metrics/system.jsonl,
        metrics/scalars.jsonl, status.json, or stdout.log has been modified
        within STALE_AFTER_S (60 seconds), and either status.json names a
        different host or neither pid nor supervisor_pid is alive on this host.

 unknown: derived when status.json holds a state that is not text, which only a
          crafted file does.
```

`queued` is a state of a queue entry, not of a run. A run directory is created only when a job starts.

### Resume

`tt resume <run_id>` relaunches the command recorded in `launch.json`, with `TT_RUN_DIR` pointing at the existing run directory and `TT_RESUME=1`. A script that was started by hand is resumed by running it again with `TT_RESUME_FROM=<run_id>`. Either way `tt.init()` reopens the existing run instead of creating a new one and appends a `resume` event carrying the checkpoint step. Readers discard earlier points at or after that step, so a resumed run shows one continuous series.

`tt resume` refuses two kinds of run. An imported run is never relaunched, because its command, environment and directory were written on another machine. A run whose command held a credential cannot be relaunched from its record, because the record holds `<redacted>` in its place (section 19).

### Schema versioning

`run.json` carries `schema_version`, currently 1, and `tt validate` reports a run whose version is different. No migration command has been built; one will be needed the first time the format changes.

Analysis records carry their own schema: representation and SSL results are at 2 (rank data with the attainable rank, and a collapse verdict that may be null, with its reason), other kinds at 1. The reader and the dashboard accept schema 1 records, with their boolean verdict and no attainable rank.

---

## 7. SDK

### Requirements

- Standard library only. Python 3.11 or newer.
- Safe under the `spawn` start method.
- Never raises from `log` into the training loop. Tracker failures become warnings and events.
- CI runs the SDK, store and environment tests (the `test-sdk` task in `pixi.toml`) on Python 3.11, 3.12 and 3.13 in environments that hold only `pytest`. In the `default` environment (`py314`, `dev`, `server`, which does not include PyTorch), `pytest` runs the non-PyTorch suite and skips tests that require `torch`; the PyTorch, Trainer, ONNX, and analysis tests run in the `torch` environment (`pixi run -e torch test-torch`, Python 3.12 with `pytorch-cpu`, `onnx`, and `onnxruntime`). One of the SDK tests imports the SDK in an interpreter with site-packages switched off.

### API surface

| Call | Purpose |
|---|---|
| `tt.init(project=None, config=None, *, name=None, tags=(), group=None, question=None, prediction=None, baseline=None, ...)` | Create or resume a run. Returns `Run`. |
| `run.config` | Frozen, attribute-accessible resolved config |
| `run.log(metrics, step=None)` | Append scalars |
| `run.log_artifact(path, kind=None, step=None)` | Copy a file into `artifacts/`; kinds include image, audio, plot, model |
| `run.event(type, **fields)` | Append a structured event |
| `run.timed(iterable)` | Iterate while timing the wait for each item (data loading) |
| `run.phase(name)` | Context manager timing a named phase of a step |
| `run.checkpoints.save(state, step, metrics=None)` | Atomic checkpoint write with retention policy |
| `run.checkpoints.latest()` / `.best()` | Paths for resume and evaluation |
| `run.should_stop(at="step", epoch=None)` | True when a stop applies at `"step"` or `"epoch"`; honours cancellations until it acts. At an epoch's end, `epoch` is the number of epochs completed: it is recorded, and a run launched with an epoch budget stops when it reaches it (section 11) |
| `run.data_selection(name, kind, examples, of, **details)` | Record that the run trains on a part of its data (a fixed subset, or a fresh share each epoch), in `provenance.json` under `data_selection`. `tt compare` lists it under data, so a run on part of a dataset does not pass for one on all of it |
| `run.stop_requested` | Pending stop kind observed for the run (`"step"`, `"epoch"`, or `None`) |
| `run.finish(status=None)` | Close the run. Also registered with `atexit`. Without a status the run ends as `finished`, `stopped` or `failed`, according to what happened. |

### Configuration

Resolution order, later wins:

1. Defaults passed to `tt.init(config=...)`: a dict or a dataclass instance.
2. The project's default file, if the `[run] config` setting names one.
3. A config file named with `--config`: TOML or JSON.
4. `key=value` overrides from the command line, with dotted keys for nesting (`optim.lr=3e-4`).

The resolved result is frozen into `config.json`. The style follows Hydra's overrides without the dependency.

### Settings

The config above is a run's hyperparameters. The tracker's own settings are separate, and come from layered TOML files, later wins: built-in defaults, a per-user `config.toml` outside every repository, a committed `tt.toml` in the project, and an uncommitted `tt.local.toml` beside it. Settings that describe one machine (the store, the environment of each backend, dataset paths, the cleanup policy) are read only from the per-user file, and from `tt.local.toml` when git does not track it and the user has approved the project directory. A file that arrived with a project can therefore not choose a program to run or a directory to write to. `tt config` inspects and edits the files, and [docs/configuration.md](docs/configuration.md) is the reference.

### Example

The outline of an instrumented script. `VAE` and `load_images` stand for the script's own model and data code; the complete, runnable version is [examples/mnist_vae/train.py](examples/mnist_vae/train.py).

```python
import torch.optim as optim
from torch.utils.data import DataLoader

import training_tracker as tt
from training_tracker.torch import select_device


def main():
    run = tt.init(
        project="mnist-vae",
        config={"lr": 1e-3, "batch_size": 128, "epochs": 5, "latent_dim": 8, "seed": 0},
        question="Does latent_dim=8 match the reconstruction loss of latent_dim=16?",
        prediction="Final train loss within 5% of the 16-dim baseline",
    )
    cfg = run.config
    tt.seed_everything(cfg.seed)

    backend = select_device(run)  # records the backend, flags fallback
    model = VAE(28 * 28, cfg.latent_dim, cfg.latent_dim).to(backend.device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    images = load_images(run.dataset("mnist"))  # resolves a dataset alias, see section 10
    loader = DataLoader(images, batch_size=cfg.batch_size, shuffle=True)

    step = 0
    for epoch in range(cfg.epochs):
        for data in run.timed(loader):  # data-loading time
            with run.phase("transfer"):
                data = data.to(backend.device)
            with run.phase("compute"):
                loss = model(data).loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            run.log({"train/loss": loss.item(), "epoch": epoch}, step=step)
            step += 1
            if run.should_stop():
                break
        run.checkpoints.save({"model": model.state_dict()}, step=step)
    run.finish()


if __name__ == "__main__":  # required on Windows for DataLoader workers
    main()
```

Run it directly with `python train.py`, or through the launcher:

```
tt run --backend directml -- python train.py latent_dim=16 lr=3e-4
```

---

## 8. Backend and device layer

### Backends are plugins

The compute backend is the part of this system most likely to change: a nightly ROCm build today, DirectML as the stable fallback, an official ROCm build on GPUs that have one, CUDA on Kaggle. Training code and the tracker core must not know which one is in use.

Each backend is a class implementing a small interface and registered by name:

| Member | Purpose |
|---|---|
| `name` | `rocm`, `directml`, `cuda`, `xpu`, `mps`, `cpu` |
| `available()` | True if this backend can run in the current environment. Must not raise, and its module must not import torch at load. |
| `device(index=0)` | The object to pass to `.to()` |
| `describe(device)` | Device name, driver, VRAM, and anything specific to the backend |
| `synchronize(device)` | Block until queued work completes |
| `has_sync` | True if `synchronize` uses a real device primitive rather than a workaround |
| `memory_stats(device)` | Allocated, reserved, and peak, or `None` if the backend cannot report them |
| `autocast_device_type(device)` | The device type to give `torch.autocast`, or `None` if mixed precision is unsupported |

Capability probing (below) is one shared module that runs against any backend through this interface.

Built-in backends:

| Name | Detection | Notes |
|---|---|---|
| `rocm` | `torch.cuda.is_available()` and `torch.version.hip` is set | Covers the nightly build now and official builds later, on Windows and Linux |
| `cuda` | `torch.cuda.is_available()` and `torch.version.hip` is not set | Kaggle |
| `directml` | `torch_directml` imports and reports a device | No synchronise primitive and no memory API |
| `xpu` | `torch.xpu.is_available()` | Native Intel GPU backend on Linux and Windows. Tested against fakes only; never run on Intel hardware. No power, temperature or utilisation queries |
| `mps` | `torch.backends.mps` is built and available | Apple Silicon. Memory is shared with the system. Written against fakes and not yet run on a Mac ([docs/limits.md](docs/limits.md)) |
| `cpu` | Always | Baseline and reference for numerical checks |

PyTorch ROCm builds report as CUDA, so `rocm` and `cuda` share one module and differ only in detection and description. Adding a backend, for example a future Vulkan or XPU path, is one new class and one registry entry. Nothing else changes.

### Selecting a backend

Resolution order, first match wins:

1. Explicit request for the run: `tt run --backend rocm`, the `TT_BACKEND` variable, or `backend` in the config.
2. The preference list in the settings, `[backends] preference` (section 7).
3. The built-in default order: `rocm`, `cuda`, `xpu`, `directml`, `mps`, `cpu`.

```toml
[backends]
preference = ["rocm", "directml", "cpu"]

[backends.environments]     # which environment provides each backend
rocm     = { venv = "D:/venvs/rocm-nightly" }
directml = { pixi = "directml", manifest = "D:/projects/workspace/pixi.toml" }
cpu      = { venv = "D:/venvs/rocm-nightly" }   # any environment with torch; the backend is forced to cpu
```

Backends live in different environments, because each needs its own torch build and two torch builds cannot coexist. Swapping the backend therefore means swapping the environment, and the launcher does this from the mapping above: `tt run --backend directml -- python train.py` runs the script in the pixi environment `directml` with no other change. Passing `-e` explicitly still overrides the mapping. The mapping names interpreters, so it is a machine setting: it is read from the per-user file or from `tt.local.toml`, never from a committed `tt.toml`.

An environment is one of three kinds, so the launcher does not depend on pixi:

| Kind | Launched as | Reproducibility record |
|---|---|---|
| `pixi` | `pixi run -e <env> --manifest-path <manifest>` | Environment name and SHA-256 of `pixi.lock` |
| `venv` | The interpreter inside the virtual environment | The directory's own name and SHA-256 of the sorted list of installed packages |
| `python` | An explicit interpreter path | Same as `venv` |

The path of a virtual environment, an interpreter or a pixi manifest is a local detail. It is kept in the `local` block of the provenance and in `launch.json`, not in the shareable record (section 10).

The nightly ROCm build is a `venv` today. Moving it into pixi later is a one-line change here.

### Swapping in practice

| Situation | Action |
|---|---|
| A new nightly breaks training | `tt run --backend directml ...`, or reorder `preference`. No code change. |
| Validating a new nightly | `tt doctor --smoke --backend rocm` runs a short numerical parity test against CPU and the capability probe before any real run uses it |
| Comparing backends | `tt run --backend rocm,directml ...` runs the same command once per backend, one after the other, in one group. The Compare view overlays loss curves and throughput, and the provenance diff shows only backend and environment differing. |
| A different GPU, or Linux | Add or repoint an entry under `[backends.environments]` |

Because nightly builds move, the exact torch build string and a hash of the environment's lockfile or installed-package list are recorded on every run (section 10), and the capability cache is keyed by build string, so a new nightly is re-probed automatically.

### Backend descriptor

`select_device(run)` resolves the backend as above, then returns and records a descriptor:

| Field | Example |
|---|---|
| `framework` | `torch 2.3.1`, including the full build string for nightlies |
| `backend` | `rocm`, `directml`, `cuda`, `xpu`, `mps`, `cpu` |
| `selected_by` | `explicit`, `machine_preference`, `default`, or `fallback` |
| `device` | The object to pass to `.to()` |
| `device_name` | `AMD Radeon RX 5700 XT` |
| `driver` | The driver version string the system reports |
| `vram_total_mb` | `8192` |
| `requested` | What the run asked for, or `auto` |
| `fallback_from` | The requested backend, when it was unavailable and another was used |
| `capabilities` | See below |

### Fallback detection

- If `requested` names a backend and a different one is selected because the requested one is unavailable, the run records a `backend_fallback` event and the dashboard marks the run. With `strict_device=true` it raises instead.
- **Reported fallbacks** are operators the framework announced as falling back to CPU, read from warning text. One process-wide warning hook records one `op_cpu_fallback` event per operator on the active, unfinished run and calls the previous warning handler once. Each new run starts with no operators seen. Missing warnings do not prove that no other operators fell back.
- A resumed run that continues on a different backend records a `backend_changed` event, and the earlier backend is kept under `backend_history`.

Summaries expose `backend_status`: `mixed` when there is backend history; otherwise `unverified` when the current session registered no device, `fallback` when an unavailable request was replaced, `failed` when the FP32 capability probe returned `False`, `confirmed` when a successful FP32 capability probe identifies the selected device, and `reported` otherwise. The probe performs a 64-by-64 linear forward pass and requires CPU-reference cosine similarity above 0.999; confirmation may use cached evidence for that device, driver and torch build. It does not check the training workload or rule out framework fallbacks. Old capability flags without device evidence remain `reported`. The launch request stays available as `backend_requested` even for uninstrumented scripts.

### Capability probing

Capabilities are measured, not looked up. On first use for a given fingerprint of GPU, driver, and torch build, a short probe runs each feature on a tiny tensor, compares the result with CPU, and caches the outcome in `$TT_HOME/capabilities/`.

| Flag | Meaning |
|---|---|
| `fp32` | A full-precision forward pass matches CPU within tolerance |
| `amp` | Autocast runs and matches CPU within tolerance |
| `fp16`, `bf16` | Half and bfloat16 tensors work for basic ops |
| `compile` | `torch.compile` succeeds on a small module. Probed only on request (`tt doctor --smoke --probe-compile`) |
| `memory_api` | `torch.cuda` memory statistics are available |
| `sync` | A real synchronise primitive exists (otherwise a device-to-host copy is used) |

Training code can branch on these, and every run records the flags it ran with.

### Hardware support roadmap

| Target | GPU | OS | Torch backend | Python | Status and notes |
|---|---|---|---|---|---|
| Older AMD GPU, preferred path | RX 5700 XT (RDNA1) | Windows 11, Linux (Ubuntu kernel 7.0) | ROCm nightly (Windows; on Linux AMD's TheRock nightly, installed by `tt env create --torch rocm --gpu-target gfx1010`, which takes AMD's nightly index for this series) | 3.12 | Tested on Linux ([docs/limits.md](docs/limits.md)). On Windows it was the GPU backend before this project and when it began; today's nightly has not run the current smoke test there ([docs/windows-check.md](docs/windows-check.md)). Unofficial for this card; PyTorch's Linux `rocm10.0` wheel lacks `gfx1010`. Validate each nightly with `tt doctor --smoke`. |
| Older AMD GPU, fallback | RX 5700 XT (RDNA1) | Windows 11 | `torch-directml`, torch 2.4.1 pinned | 3.11 | Tested. Frozen but stable. CPU for small models. |
| Hosted notebooks | NVIDIA, as provided by the service | Linux | CUDA | The service's | Tested on Google Colab's Tesla T4, L4 and A100 (driver 580.82.07, torch 2.14.1+cu130; 3 seeds × 20 epochs of the nuclei U-Net on each, 10 of 10 check steps passed); runs came home live with `tt pull` and as imported bundles (section 11). Other services and GPUs remain untested. |
| Apple Silicon | The chip's integrated GPU | macOS | MPS | 3.12 in the check kit | Written, untested. The backend and the macOS probes have run against fakes only; `scripts/remote_check/mac.sh` is the kit that checks them on a Mac. |
| Newer AMD GPUs on Windows | RDNA3 and RDNA4 cards on AMD's support list | Windows 11 | AMD's PyTorch on Windows | 3.12 | Planned, untested. When this was written, AMD's matrix for ROCm 7.2.1 listed PyTorch 2.9 and said the entire ROCm stack is not yet supported on Windows (section 22). |
| Newer AMD GPUs on Linux | The same cards | Linux | PyTorch ROCm | Per ROCm release | Planned, untested. Full stack. Target of the Linux port. |

Each target is one new environment and one line in `[backends.environments]`, with no change to training code. The tracker makes the targets comparable: the same config run on two of them yields two runs whose provenance differs only in hardware and backend.

---

## 9. Telemetry and step-time breakdown

### Telemetry probes

A probe is a small class with `available()` and `sample()`. Probes are selected at start and their names recorded.

| Probe | Platform | Source | Metrics |
|---|---|---|---|
| CPU and RAM | Both | OS calls through the standard library: `ctypes` on Windows, `/proc` on Linux | Utilisation, process RSS, system memory |
| GPU, Windows | Windows | Performance counters through `pdh.dll` via `ctypes` | Engine utilisation, adapter dedicated and shared memory, per-process dedicated memory |
| GPU, Windows AMD | Windows | ADL PMLog through `atiadlxx.dll` via `ctypes` | Edge, hotspot, memory and regulator temperatures; whole-chip power; fan RPM and percent; graphics/memory clocks; voltages |
| GPU, Linux AMD | Linux | `amdgpu` sysfs and hwmon | `gpu_busy_percent`, VRAM used and total, edge, junction and memory temperature (`gpu/temp_c`, `gpu/temp_hotspot_c`, `gpu/temp_mem_c`, the same keys as on Windows) from labelled sensors, with `temp1_input` as the edge when unlabelled, power, fan RPM |
| GPU, NVIDIA | Windows and Linux | NVML through `nvml.dll` / `libnvidia-ml.so.1` via `ctypes` | Utilisation, VRAM used/total, temperature, power, fan percent, graphics/memory clocks, reported per-process VRAM |
| GPU, torch | Both | `torch.cuda` memory statistics when `memory_api` is true | Allocated and reserved, peak |

Probes use the standard library only. Windows vendor DLLs are loaded by full path from the OS system directory. Missing libraries are checked once per probe instance; unavailable instances are excluded from sampling. Failed sensor calls omit their keys without discarding other successful calls.

Notes:

- Windows counter names are localised. The probe adds counters by their English names so it works on any display language.
- The Windows probe selects the adapter where the tracked process holds most dedicated memory, or has engine activity if it holds none. That choice stays fixed for the probe's lifetime. Until the process appears (or without a PID), it uses the adapter with most dedicated memory in use and reconsiders each sample. `selection_rule` exposes `process_dedicated`, `process_engine`, or `adapter_dedicated` (`None` before a choice); samples contain numbers only. Installed VRAM still comes from the largest-memory registry adapter, whose identity is not mapped to a counter LUID.
- Per-process VRAM comes from the OS counter keyed by PID. This is the only way to see VRAM use under DirectML. Under ROCm the torch memory statistics are recorded as well, and the two are shown side by side.
- ADL uses the first answering display entry. PCI location groups entries into physical cards; if multiple cards answer, the hardware probe's GPU name is preferred. `adapter_index`, `selection_rule` and `ambiguous` expose the choice. Identical names or missing PCI identities cannot identify the training card reliably. Only supported PMLog sensors are emitted, including reported zero values.
- NVML defaults to index 0. The first `CUDA_VISIBLE_DEVICES` UUID (including a unique prefix), a single-GPU ordinal, or a numeric ordinal under `CUDA_DEVICE_ORDER=PCI_BUS_ID` can narrow it. Ambiguous numeric ordering, empty/invalid masks and MIG selectors disable the probe. `device_index` and `selection_rule` expose the choice. This reads the sampler's environment, not the child's CUDA state. Per-process memory is omitted when absent or unavailable (including WDDM's sentinel).
- When NVML is active, it owns vendor GPU telemetry as a group: AMD values do not fill missing NVIDIA readings on mixed-card systems. Otherwise AMD supplies it. Windows counters run last and win shared utilisation/memory keys; their adapter selection remains independent. The flat keys cannot represent multiple GPUs separately.
- `tt doctor` lists active and unavailable platform probes, keys actually read, selection details, and a merged sample. Temperature (`gpu/temp_c`, `gpu/temp_hotspot_c`, `gpu/temp_mem_c`) and power (`gpu/power_w`) peaks join the memory peaks in status, `tt show`, and HTML/Markdown reports. For a run that used the CPU only, the summary leaves the `gpu/` peaks out: the status file keeps them, and they are the machine's, not the run's. Labels and units live in `probes/metrics.py` and are exposed by the dashboard API. Memory keys use bytes / 1024², labelled MB.
- AMD `gpu/power_w` is ASIC power; NVML includes associated circuitry and may average over a second, depending on GPU generation. These are vendor readings, not interchangeable board-power estimates. The dashboard charts temperature, power, clocks and fan with units and labels peak tiles by key suffix (`MB`, `°C`, `W`), though it still uses fixed chart groups rather than API `system_metadata` and omits less common keys such as voltages and regulator temperatures.

### Who samples

- Under `tt run`, the supervisor process samples. It sits outside the training process, adds no overhead to it, and knows the child PID.
- When a script is run directly, a daemon thread in the SDK samples instead.

The default interval is 2 seconds. Each sample is one line in `metrics/system.jsonl`, and the newest line is the run's heartbeat.

### Step-time breakdown

Each step is divided into phases:

| Phase | Measured by |
|---|---|
| `data` | `run.timed(loader)`: time blocked waiting for the next batch |
| `transfer` | `run.phase("transfer")` around `.to(device)` |
| `compute` | `run.phase("compute")` around forward, backward, optimiser step |
| `other` | Remainder of the step: logging, Python overhead |

Honest timing on a GPU requires synchronising before reading the clock, and synchronising every step slows training. So the breakdown is **sampled**: every Nth step (default 50) is a profiled step, where each phase ends with a synchronise. Other steps record wall time only. Profiled steps go to `metrics/timing.jsonl`.

Each new timing record carries `session`: zero at first init, incremented at each resume. The counter is atomically persisted in `status.json.resumes` before timing starts; `provenance.backend_sessions` maps sessions to registered backend descriptors (or null when unverified). Reports show one row per consecutive stretch of the same backend and framework, excluding warm-up from profiled means. Legacy records without sessions use their timestamps and `backend_history.until`. Top-level means include only the current backend and framework. `step_time_unprofiled` weights each recorded `mean_total` by `n`, with `unprofiled_steps` their sum. This wall time has no added synchronisation and is labelled separately from profiled phase timings; trailing unprofiled steps without a later sampled record are not included.

Two caveats the documentation must state plainly:

- `loss.item()` forces a synchronise on its own. Calling it every step makes every step synchronous regardless of profiling.
- Synchronising goes through the backend interface. ROCm and CUDA use the real primitive. DirectML has none, so its backend forces completion with a small device-to-host copy.

The dashboard shows the breakdown as a stacked chart and reports the share of time spent outside `compute`. A run that spends most of its time in `data` or `transfer` is a pipeline problem, not a GPU problem.

---

## 10. Provenance, datasets, reproducibility

### Provenance snapshot

Written once to `provenance.json` at init:

| Group | Fields |
|---|---|
| Code | Git commit, branch, dirty flag, the SHA-256 of the uncommitted diff, the number of untracked files with a hash over their names and sizes (never the names or the contents), and the diff itself saved as `artifacts/dirty.patch` when it is not empty, it is at most 5 MB and `capture.git_patch` is on; on a machine with no checkout, the commit and dirty flag a launcher passes in `REAPOCH_LAUNCH_GIT_COMMIT` and `REAPOCH_LAUNCH_GIT_DIRTY`, recorded with `source: "launcher"` and with no branch, diff or patch |
| Command | Argument vector with credential values replaced (section 19), working directory relative to the repo root, entry script |
| Environment | Environment kind (`pixi`, `venv`, `python`), its name without a directory, SHA-256 of `pixi.lock` and of that file's entry for the environment the run used (`lock_environment_sha256`), or of the installed-package list, Python version, installed package list with versions |
| Hardware | CPU model and core counts, RAM size and speed, GPU name, driver version, VRAM, OS build |
| Backend | The descriptor from section 8, which carries the torch version and build string |
| Environment variables | Those on the allow-list below that are not in `VIRTUAL_ENV`, `TT_HOME`, or `TT_RUN_DIR` and whose value does not hold a local path, with credential values replaced by `<redacted>` |
| Data | Dataset alias and fingerprint for each dataset used |
| Seed | Seed value and which generators were seeded |
| Settings | The capture, checkpoint and run settings in effect, and the names of the settings layers they came from. The `[capture]` settings can leave the diff, the package list, the environment variables and the `local` block out of this snapshot (docs/configuration.md). |
| `local` | What identifies the machine and the user: see below |

A **hardware fingerprint** (hash of GPU, driver, OS family and CPU) and an **environment fingerprint** (hash of the pixi environment name and lockfile, or of the environment kind and installed-package list) let the dashboard group runs by machine state and show exactly which of code, config, environment, or hardware differs between two runs. One `pixi.lock` covers every environment of a project, so its hash, and the fingerprint, change when any of them does. Whether two runs' environments differ is therefore decided by `lock_environment_sha256` and the environment's name where every run compared recorded it, and by the fingerprint otherwise; runs from before it was recorded whose fingerprints differ and whose installed Python packages are the same are listed as differing, with a caution that says so.

Environment variables are captured from an allow-list only: `PIXI_ENVIRONMENT_NAME`, `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `VIRTUAL_ENV`, and names starting with `PYTORCH_` or `TT_`. Nothing else from the environment is recorded.

### The `local` block

When `capture.host_details` is enabled, everything in the snapshot that names this machine or its user is kept in one block, `local`, so that it can be left out in one step: `host` (host name), `user` (user name), `cwd` (working directory), `git_root` (repository root, or `null`), `interpreter` (`sys.executable`), `prefix` (`sys.prefix`), `settings_files` (map of layer name to absolute path for each settings file that exists), `launched_as` (the launcher's environment record from `launch.json`, including its `path` or `manifest`, when launched with an environment), and, when `capture.env_vars` is also enabled, `env` (any set environment variable from the allow-list that is in `VIRTUAL_ENV`, `TT_HOME`, or `TT_RUN_DIR`, regardless of its value, plus any other allowed variable whose value holds an absolute or `~` path, with credential values replaced by `<redacted>`). `tt export`, the dashboard API and `tt show --json` leave the `local` block out; `tt show --json --local` and `tt export --keep-local` keep it. Reports and log-entry drafts do not read it.

Two other files hold local details: `status.json` (host name, process ids) and `launch.json` (working directory, environment paths). Paths the user typed, on the command line or in the config, stay where they were given. What happens to all of these when a run is shared is in section 19.

### Datasets

Hard-coded dataset paths are the main obstacle to moving between Windows and Linux. The `[datasets]` table of the machine settings, in the per-user file or in `tt.local.toml` (section 7), holds an alias registry:

```toml
[datasets]
mnist    = "D:/datasets/MNIST"
imagenet = "D:/datasets/imagenet"
```

On the Linux install the same aliases point at Linux paths. Runs store the alias, never the path.

A dataset fingerprint is either `stat` (default: sorted relative paths, sizes and modification times, plus total size and file count; cached for a day) or `content` (hashes every file's bytes, requested via `run.dataset(..., method="content")` or `capture.dataset_fingerprint = "content"`). See [docs/configuration.md](docs/configuration.md#datasets).

A fingerprint describes the dataset, not how much of it a run used. A run that trains on a part records the part: `provenance.data_selection` maps a name (`train`) to `{kind, examples, of, ...}`, where `kind` is `subset` for a fixed part or `share` for a fresh one each epoch, and the rest identifies the choice (a seed, a digest of the indices). `training_tracker.torch.data` writes it from `ShareSampler` and `stratified_subset`; a script that selects its data another way calls `run.data_selection` itself. The comparison's data section has one row for each recorded selection.

### Research-log integration

- `question` and `prediction` are recorded at init, before any result exists. `tt run` accepts them as `--question` and `--predict`.
- A run names its baseline, the id or name of a reference run, with `tt run --baseline` or `baseline=` in `tt.init()`. A project can require the question and the prediction: with `[run] require_question` or `require_prediction` set, `tt run`, `tt queue add`, and `tt sweep` refuse to proceed without them. Baselines given as fixed metric values were planned and are not built.
- `tt log-entry <run>` drafts an experiment-log entry in Markdown, with the commit, environment, seed, command, question, prediction, and a metric table already filled in, set against `--baseline <run>` if one is given. The human writes the interpretation. The draft is written to `docs/log/<date>-<run name>.md` under the current directory, with the run id in place of a name that is not text or would make the file name longer than 255 characters, or to the place given with `-o`.

---

## 11. Launcher, queue, sweeps

### `tt run`

```
tt run [--backend B[,B...]] [-e ENV] [--project P] [--name N] [--group G] [--tag T]
       [--question Q] [--predict P] [--baseline R] [--strict] [--quiet] -- <command> [key=value ...]
```

1. Resolve the environment. With `--backend`, the environment comes from the machine's backend mapping (section 8). With `-e`, it is the one named: `NAME` (an environment of `tt env list` if there is one of that name, else a pixi environment), `pixi:NAME[@MANIFEST]`, `venv:PATH` or `python:PATH`. With neither, the current interpreter is used.
2. Pre-create the run directory and write `launch.json`. The command is recorded with credential values replaced by `<redacted>`; the real command reaches the child process and nothing else (section 19).
3. Start the child with `TT_RUN_DIR` set, so `tt.init()` attaches to the prepared run.
4. Capture stdout and stderr to the run directory while echoing to the terminal. A credential that was given on the command line is replaced in the captured output as well.
5. Sample telemetry.
6. On exit, write the final state. A non-zero exit without a clean `finish` becomes `failed`, with the tail of stderr stored as the failure summary. Out-of-memory messages are recognised and recorded as an `oom` event with the peak VRAM sample. A script that never called `tt.init()` still gets a complete run record.

### Detached runs

`tt run --detach` starts a second copy of `tt run` (`python -m training_tracker.launcher.cli run --detached FILE ...`) that is the ordinary supervisor, in a session of its own (POSIX `start_new_session`; Windows a new process group and a hidden console), with null standard input and its standard output and error in `supervisor.log` in the run directory. It is safe because nothing the copy uses is tied to the terminal: a closing terminal sends no hang-up to another session, and the run is controlled only through the files of its directory. The foreground command chooses the run id and waits up to 60 seconds for the copy to write a small handshake file (in a temporary directory that is removed on every exit and that a late report cannot recreate) after the command has started, or an error if it could not; on an error, a timeout or an interrupt it asks the copy to stop (SIGTERM, repeated until heard; the supervisor treats the second as the order to kill) so that the training process below it, which has a session of its own, ends too, and only then removes the run directory if the run never got past "created"; it prints no id. If the copy itself is killed, the training process is not told (see section on supervision limits in docs/commands.md). A launch that fails inside the copy leaves the same failed record a foreground launch leaves. One backend only.

### Graceful stop

Stopping is done by atomically writing `control/stop` in the run directory with `{"kind": "step"}` or `{"kind": "epoch"}`, or removing it to cancel. The training loop checks `run.should_stop()` (or `at="epoch"` at epoch boundaries), recording `stop_requested` and `stop_cancelled` events while honouring cancellations until `should_stop` returns true for that kind. This works identically on Windows and Linux and from the dashboard. For a step stop (including a first Ctrl+C), if the run does not exit within a grace period, the supervisor terminates the process tree; an epoch stop waits without a timeout unless replaced by a step stop or a second Ctrl+C.

### Queue

The queue is a directory of job files, executed serially by `tt queue run`, an ordinary foreground process. One job runs at a time. Running CPU-only jobs alongside a GPU job, and a detached worker, were planned and are not built.

```
tt queue add --backend directml -- python train.py lr=1e-3
tt queue ls
tt queue run            # worker: runs what is queued, then exits
tt queue rm <job>       # cancel a job that has not started
tt queue stop           # ask the worker to exit after its current job
tt queue clear          # remove the records of finished jobs
```

The file of a waiting job holds the real command, because the worker has to run it. Once the job starts, and in every final state, the file holds the command with credential values replaced, and `tt queue ls` always shows that form.

### Sweeps

`tt sweep` expands a grid (`--grid KEY=V1,V2`) or a random sample of it (`--random N`) into queue entries sharing a `group`.

### Searches with cuts

With `--cuts`, `tt sweep` runs a search in the foreground (`launcher/sweep.py`; [docs/search.md](docs/search.md)): every candidate trains to the first cut, a number of epochs, the best continue from their checkpoints to the next, and the best at the end is trained again on new seeds. It is synchronous successive halving for one machine. The design choices:

- **A cut is an epoch budget on a launch.** `LaunchRequest.epoch_budget` reaches the script as `TT_EPOCH_BUDGET`. `run.should_stop(at="epoch", epoch=N)` returns true once N reaches it, the run records a `budget_reached` event and ends as `stopped`, and the next stage resumes the same run with a larger budget or none. The variable is never inherited: the supervisor removes it from every launch that names no budget. A script that does not pass `epoch` cannot be stopped this way; the search detects that on its first candidate, which finishes instead of stopping, and fails with what to change.
- **The search holds the queue worker's lock** (`queue.worker_lock`), so it, a second search and `tt queue run` exclude each other.
- **The record is the only state.** `sweeps/<name>.json` (`schema` 1, `kind` `search`) is rewritten atomically after every run: the candidates with their settings, run ids, and `value`, `step`, `epochs`, `rank` and `kept` at each cut, the final value, the confirmation runs, the seconds spent and the notes printed. A search in the state `out_of_time` or `stopped` is continued from it; `done` and `failed` are final. Like a waiting job's file, the record of a search that can still go on holds the real command and the working directory; in a final state the command is stored with credential values replaced and the directory is dropped.
- **Time.** `--within` sets a deadline. A timer writes an epoch stop request for the run that is training when it passes, so the run ends at a checkpoint and resumes later.
Search record optional keys (section 11): `cut_window` is the positive integer count of metric values averaged at cuts, default 1 for older records. Each candidate cut optionally holds `score`, the ranking mean, alongside the unchanged last `value`; readers fall back to `value`. Noise records optionally hold the redacted `config` used for measurement. Per-seed values in `evaluations[].values` supply matching windowed spreads. These additions retain schema 1 and older records remain readable.

- **Noise.** `tt sweep noise` stores the spread of a metric between runs that differ only in their seed (`kind` `noise`). The report sets each cut's margin against it. The arithmetic of noise, cuts, forecast and report is `store/search.py`, which starts nothing.
- **Optuna is an adapter, not a dependency** (`launcher/sweep_optuna.py`). It is imported on use from the Python that runs `tt`. For each batch a study is rebuilt in memory from the record, so nothing of Optuna's is stored and its pruners are not used.

### Bundles

`tt export <run>` writes a shareable zip (`.ttrun.zip`) using the field rules in `store/shareable.py` (shared with the dashboard API) and a text-file pass that replaces user name, host name, home directory and store path. See [docs/privacy.md](docs/privacy.md) and `tt export --help` for what is omitted or rewritten by default and which flags add items back.

`tt import <file>` adds a bundle to the local store. A bundle is someone else's zip file: every member name and the run id are checked before anything is written, the size is limited, and the run is marked as imported. Nothing an imported run recorded is executed afterwards (section 19). A bundle whose run is in the store already is refused. With `--force` the bundle's copy takes its place whole: the copy that was there moves to the trash, where it stays as long as a run removed with `tt rm` and from where `tt restore` brings it back, and the new copy's `imported` event names it under `replaced`. The two are never mixed, so a run directory always holds what one source wrote.

Because the SDK has no dependencies, a hosted notebook can install it from the repository, train and export, and the run then appears locally beside local runs, with its own hardware fingerprint.

### Other commands

`tt ls`, `tt show <run>`, `tt compare <run> <run>`, `tt resume <run>`, `tt stop <run>`, `tt validate <run>`, `tt tag <run>`, `tt rm <run>`, `tt restore`, `tt home`, `tt reindex`, `tt serve`, `tt report`, `tt log-entry`, `tt config` (section 7), `tt gc` and `tt storage` (section 20), `tt doctor`, `tt remote`, and `tt pull` ([docs/remote.md](docs/remote.md)). Registry, lineage and analysis commands are in sections 15 and 20.

`tt compare <run> --same FIELDS` chooses every run that is not archived and that `runs_sharing` (`store/compare.py`) finds no difference with in the named fields, so the choice and the comparison cannot disagree. `trash:<name>` reads a copy where it lies in the trash, for `tt compare` only. See [docs/commands.md](docs/commands.md#compare-runs).

### The trash

`store/trash.py` holds every move of a whole run between `runs/` and `trash/`. The rules are these.

- **One rename.** A run directory is moved by a single rename, so a reader finds the run in one place or the other. The trash must therefore be on the same filesystem as `runs/`; a move across filesystems is refused, not copied.
- **Two renames, with an undo.** A forced import and a forced restore replace a run that is in the store: the run there is renamed into the trash, then the new one is renamed into place. If the second rename fails, the first is undone. If the process dies between the two, both copies are in the trash and either can be restored. For that moment the id is in neither place, and a reader sees no run.
- **A name is never reused while it is taken.** A run enters the trash under its id, or under the id with `.2`, `.3` and so on after it if a copy is there already.
- **The seal.** When a run enters the trash, each file of its record gets its size and SHA-256 written into the journal. Checkpoint and artifact files are summed up as one hash of their names and sizes, because hashing them could take minutes and their manifests hold a hash of each already. `tt restore` computes the seal again and refuses a run whose seal differs, unless `--allow-changed`.
- **Nothing is rewritten.** A restore appends one `restored` event to the run's `events.jsonl`, with the name it had in the trash, when and why it went there, whether the seal matched (`verified`: true, false, or null where there was no seal), and under `replaced` the copy it displaced.
- **The journal.** `journal.jsonl` gets one line for each move: `trashed` (with `why`: `rm`, `import` or `restore`, and the seal), `restored` and `purged`. A line is added with one write and flushed to the disk. No line is ever changed or removed. The directories are the truth and the journal is their history: a run in the trash with no line, from an earlier version or from a crash before the line was written, is restored unchecked.
- **One lock.** `journal.lock` is held, as an operating-system file lock, by `tt rm`, `tt restore`, the last step of `tt import` and each deletion `tt gc` makes in the trash. It goes with the process that holds it, so a killed command leaves nothing locked. A command that waits ten seconds for it gives up and says so. `tt gc --apply` also leaves alone an entry that reached the trash after its plan was made.

---

## 12. Index database

SQLite, WAL mode, at `$TT_HOME/index.sqlite`. It is a cache. `tt reindex` deletes and rebuilds it from run directories.

| Table | Purpose |
|---|---|
| `runs` | One row per run. Columns used for filtering (project, name, state, created, archived), a change signature, and the full run row as JSON: identity, state, backend, fingerprints, flags, flattened config, and per-metric summaries. |
| `points` | `(run, key, step, t, value)` for scalars |
| `system_points` | `(run, key, t, value)` telemetry samples |
| `offsets` | Byte offset reached in each tailed file |

The database holds what has to be queried at scale: the run list and the series. Small per-run documents (config, provenance, timing, events, checkpoint and artifact manifests) are read from the run directory when a run is opened, so they are never out of date and need no schema.

### Ingestion

The indexer polls. For each active run it compares file sizes with the `offsets` table, reads the new bytes, parses complete lines, and inserts in one transaction per run. Polling byte offsets is chosen over filesystem watchers because it behaves the same on Windows and Linux and restarts cleanly. Active runs are polled every second, finished runs once on discovery.

---

## 13. Server and live updates

`tt serve` starts FastAPI under uvicorn, bound to `127.0.0.1`. The indexer runs in the same process.

### API

The API serves the run list, one run's record, metric and telemetry series, timing, log tails, artifacts, analysis results, lineage, verification and reproduction checks, comparisons, the queue, the model registry, the settings the dashboard needs, and a live event stream. Four endpoints change state: stopping a run, annotating a run, cancelling a queued job, and saving the dashboard's appearance. The routes under `/api/envs` (`server/envs_api.py`) are the dashboard's side of creating environments: the tools found, the environments known, the directories below the workspace roots and the plan for a request are always answered; starting a job, cancelling it and checking an environment are answered only when the server was started with `tt serve --allow-actions`. [docs/api.md](docs/api.md) is the reference for every endpoint and object.

Every write goes to a file in the run directory or the queue directory, never only to the database. The files stay authoritative. The one exception is the dashboard's appearance, which is saved to `ui.json` in the user's config directory. That endpoint accepts appearance settings only: what a run records, where the store is and which programs are started cannot be changed through the API. An environment job, when actions are on, writes what its plan lists: the environment, its marker and registry entry, the files of a new project, and at most one setting, the environment of a built-in backend in the global settings file. Jobs live in memory (`envs/jobs.py`), one at a time, with their logs under `envs/.jobs` in the store.

### Protections

There is no authentication, so the server enforces three browser/input boundaries (specified in [docs/api.md](docs/api.md#security)): it refuses cross-site and non-loopback `Host` requests (with a strict CSP and no CORS headers), validates every URL and manifest path name against its expected shape/directory, and serves artifacts with a fixed media type and `sandbox` CSP (non-image/audio files download as attachments).

Beyond those three, no request starts a program unless started with `tt serve --allow-actions` (CLI flag only, refused on non-loopback `--host`); even then, requests only name `PATH` tools found at start-up and directories under the store or `projects.roots`, and the server builds the plan itself ([docs/environments.md](docs/environments.md#from-the-dashboard)).

Responses apply `store/shareable.py` plus free-text store/home redaction (section 19). `tt serve --host` prints a warning, disables the `Host` check, and requires state-changing requests to match the server's own origin.

### Live path

Training appends a line, the indexer picks it up on its next poll, inserts it, and publishes it on the event stream. The target is under 2 seconds from `run.log` to the chart. Server-sent events are used rather than WebSockets because the flow is one-way and reconnection is handled by the browser.

### Downsampling

Long series are reduced on the server with min/max bucketing per horizontal pixel, so spikes and divergences survive. Full resolution is fetched when zooming.

---

## 14. Dashboard

### Stack

React, TypeScript, Vite, and uPlot for time series. Built assets are bundled into the Python package, so users need no Node toolchain. Node is a development dependency supplied by pixi. All assets are local.

### Views

| View | Contents |
|---|---|
| **Runs** | Table per project. Columns chosen from config keys and metric summaries. Filter, sort, group by any column, including backend and hardware fingerprint. State badges, including fallback and stale warnings. |
| **Run detail** | Live metric charts grouped by key prefix. System panel (GPU utilisation, VRAM, CPU, RAM). Step-time breakdown. Log tail. Config. Provenance. Checkpoints. Artifacts with image and audio players. Analysis results. Question, prediction, note. |
| **Compare** | Overlaid charts for selected runs, smoothing control, step or wall-time axis. Config diff. Provenance diff that states which of code, config, environment, or hardware changed. |
| **Hardware** | Runs grouped by machine and backend. Throughput (samples per second) for the same config across backends. Share of step time outside compute. |
| **Queue** | Pending, running, and finished jobs. Cancel a job that has not started. Reordering was planned and is not built. |
| **Models** | Registered models and their versions, with the run, commit and backend behind each. |
| **Settings** | Appearance, for all projects or for one: theme, plot colours, chart defaults, and which tabs and pages are shown. What is recorded and stored is shown read-only (docs/configuration.md). |

### Static reports

`tt report <run...>` writes a single self-contained HTML file with inline SVG charts and a Markdown companion. These are for sharing, READMEs, and attaching to experiment logs, and need no server. A report does not read the `local` block of the provenance, but it prints events and failure messages as recorded, so it should be read before it is published.

---

## 15. Checkpoints, registry, export

### Checkpoints

- Written to a temporary name and renamed into place, with retry, so a crash never leaves a truncated file under the final name.
- `manifest.jsonl` records step, metrics at that step, size, and SHA-256. A deleted checkpoint's line stays and a `deleted` line follows it, so the file is the history of every save. A `policy` line notes the retention policy whenever it changes: `keep_last`, `best_metric`, `mode`, and since November 2026 `keep_every` and `keep_improved`. A reader takes a missing key as off.
- Retention policy per run: keep the last *k* and the best by a named metric. Defaults keep disk use bounded on long runs. `keep_every` also keeps every Nth save and `keep_improved` each checkpoint that was the best so far. Which save was the Nth and which improved is counted from the manifest's history, so nothing extra is stored and a resumed run goes on counting. The rule is in `store/retention.py`, shared by the run, by `tt gc` (which leaves those checkpoints alone) and by the forecast of `tt storage`.
- The SDK core handles files and policy. `training_tracker.torch` provides `save_checkpoint` and `load_checkpoint`, wrappers around `torch.save` and `torch.load` that also store optimiser and scheduler state.
- `load_checkpoint` reads weights only by default. Unpickling a checkpoint can run code chosen by whoever wrote the file, and a checkpoint can arrive in an imported bundle. A file that holds more than tensors and plain values is refused unless the caller passes `weights_only=False`, which is for files the caller created.

### Registry

A light layer over checkpoints. `tt promote <run> --as <model-name>` copies a checkpoint into a named, versioned model, with lineage to its run, commit, environment, and dataset fingerprints. `tt models` lists them and `tt models-rm` deletes them. Stored as files under `$TT_HOME/models/`. No stages or approval workflow.

### Export fidelity gate

`export_onnx(run, model, example_inputs)`, in `training_tracker.torch.export`, records an ONNX export as an artifact and runs a fidelity check: the same input through the PyTorch model and the exported one, compared by **cosine similarity** and top-k agreement rather than absolute difference. In the authors' experience absolute thresholds fail correct conversions that store weights in fp16. The result is stored with the artifact and shown in the dashboard. The original plan had a `tt export-onnx` command; section 20 says why it became a function.

---

## 16. Trainer abstraction

The SDK and launcher do not own the training loop. The Trainer (`training_tracker.trainer`) was added without changing them, because the helpers already communicate through one event protocol.

```python
class Callback:
    def on_run_start(self, ctx): ...
    def on_epoch_start(self, ctx): ...
    def on_before_optimizer_step(self, ctx): ...
    def on_step_end(self, ctx): ...
    def on_eval_end(self, ctx): ...
    def on_epoch_end(self, ctx): ...
    def on_checkpoint(self, ctx): ...
    def on_run_end(self, ctx): ...
```

- Every run carries a callback list (`run.add_callback`). The SDK itself emits `on_run_start`, `on_checkpoint` and `on_run_end`, so those hooks fire in a hand-written loop too.
- The Trainer is a loop that emits all of the events in a fixed order. It takes a model, an optimiser or a function that makes one, data loaders, and a `training_step` function, and adds gradient accumulation, mixed precision gated on the `amp` capability, evaluation cadence, and early stopping.
- Hand-written loops remain fully supported. The Trainer removes boilerplate; it is not required for any tracker feature.
- At the start of each epoch the Trainer calls `set_epoch(epoch)` on the training loader's sampler when it has one (a distributed sampler, or `ShareSampler`), and at the end it passes the number of completed epochs to `run.should_stop(at="epoch", epoch=...)`, which is what lets a search stop it at a cut.

The final short gradient group is averaged over the batches actually accumulated, including for loaders without a length and with gradient scaling. A step stop mid-epoch clears pending gradients, skips evaluation and checkpointing for that incomplete epoch, records `stop_discarded` and prints once how many steps since the last checkpoint resume will repeat, and leaves already completed updates in memory. An epoch stop finishes the current epoch, runs validation if scheduled by `eval_every`, and saves a checkpoint even when `checkpoint_every` would skip that epoch. `Trainer.fit` returns `stop_kind` (`None`, `"step"`, or `"epoch"`) alongside `stop_requested`.

Resume restores the last saved epoch boundary: model, optimizer, scheduler, scaler, best metric, stale-epoch count, Python `random`, torch CPU and supported accelerator RNG states (initialized CUDA/ROCm and XPU, available MPS), and NumPy's global RNG if already imported. Checkpoints contain tensors and plain values and still load with `weights_only=True`; older checkpoints omit the new state and retain the corresponding defaults. `load_checkpoint(..., restore_rng=True, scaler=scaler)` opts into restoration; ordinary inspection does not change generators. Unavailable accelerator states are skipped with a warning.

Work since that saved boundary is repeated. The same data and loader settings can reproduce data order when they use the saved global generators. Independent generators, worker RNGs, persistent workers, sampler cursors and callback state are not saved; recreate loaders before iteration and manage those states yourself when used. Callback activity after the checkpoint snapshot, nondeterministic operations and backend changes can also change results; resume is not a guarantee of identical training.

Reference points are Lightning Fabric and Keras callbacks: thin loop ownership, not a framework to subclass.

---

## 17. Windows to Linux

### Rules that keep the port small

| Concern | Rule |
|---|---|
| Paths | `pathlib` throughout. Relative paths inside run directories. Dataset aliases instead of absolute paths. |
| Process start | Assume `spawn` everywhere. Entry points guarded by `if __name__ == "__main__"`. |
| Stopping | Stop-file, not signals. Forced termination uses the platform call behind one function. |
| Atomic writes | Write temporary, then `os.replace`, with retry on `PermissionError` for Windows readers holding the file. Prefer append-only files. |
| File tailing | Poll offsets. No watcher APIs. |
| Telemetry | One probe interface, platform implementations selected at runtime. |
| Shell | The launcher builds argument lists, never shell strings. |
| Encoding | UTF-8 explicitly on every open. `\n` line endings in all written files. |
| Case | Run ids, which name the directories, use digits and lower-case letters only, so behaviour matches on case-insensitive filesystems. |
| Environments | `pixi.toml` declares `win-64` and `linux-64` from the start. |

### Platform matrix

| Capability | Windows today | Linux target |
|---|---|---|
| SDK and store | Yes | Yes |
| GPU telemetry | Performance counters | `amdgpu` sysfs and hwmon |
| Temperature and power | Yes for AMD via the driver's library (ADL `atiadlxx.dll`, tested at idle on one RX 5700 XT); NVIDIA untested on Windows hardware | Yes, from hwmon (AMD, tested on one RX 5700 XT) and NVML (NVIDIA, tested on one Colab T4) |
| Torch backend | ROCm nightly or DirectML on the development GPU; AMD's PyTorch on Windows for GPUs on its support list | ROCm |
| Dashboard | Yes | Yes |
| CI | `windows-latest` | `ubuntu-latest` |

Linux CI is set up from the first milestone for everything that needs no GPU, so the port is continuous rather than a late event. Viewing a headless Linux training machine from another computer is done with an SSH tunnel to the local port. The server does not gain remote access or authentication.

---

## 18. Repository layout and packaging

```
reapoch/
  AGENTS.md                 for coding agents that change this repository
  ARCHITECTURE.md
  CHANGELOG.md
  CONTRIBUTING.md
  README.md
  SECURITY.md
  LICENSE                   Apache License 2.0
  NOTICE                    the copyright holder; the name and symbol are not licensed with the code
  THIRD_PARTY_NOTICES.md    what the package redistributes from others, and its terms
  pixi.toml                 envs: default (dev and server), torch, web, one per Python version
  pyproject.toml
  src/training_tracker/
    __init__.py             public SDK surface
    settings.py             layered settings (docs/configuration.md)
    store/                  run directory readers and writers, bundles, shareable-field
                            rules, registry, lineage, analysis results, cleanup
      read_output.py        bounded log and traceback reader
      diagnose.py           the facts of `tt diagnose`: completion, numbers, backend, declared
                            metrics, validation, curve numbers, step time; reads files only
      energy.py             trapezoid GPU energy, cost and carbon account
      data/carbon_intensity.csv  bundled Ember yearly grid carbon-intensity table
    sdk/                    run, config, checkpoints, timing, callbacks, datasets
    probes/                 cpu, darwin, gpu_windows, gpu_adl, gpu_nvml, gpu_linux, hardware,
                            hardware_darwin, provenance, metrics
    remote/                 `tt pull` transport, pull client and remote agent (docs/remote.md)
    backends/               registry and base class; cuda (also rocm), directml, mps, cpu
      xpu.py                native Intel GPU backend (tested against fakes only)
    torch/                  select_device, capability probes, smoke test, pre-flight memory
                            account, checkpoint I/O, ONNX export; data: a share of the data
                            each epoch, a recorded subset, a schedule that can be cut
    launcher/               cli, supervisor, detach (`tt run --detach`), envspec, queue, sweeps and searches with cuts
                            (sweep, sweep_cli, sweep_optuna), registry, lineage and remote
                            commands, `tt config`, `tt gc`, `tt storage`, `tt env`,
                            `tt project`, `tt preflight`
      read_cli.py           `tt metrics`, `tt logs`, `tt wait`, `tt status`, JSON errors
      diagnose_cli.py       `tt diagnose`
      energy_cli.py         `tt energy` CLI and JSON output
    envs/                   creating environments and projects: tools, PyTorch presets,
                            validation, plan, runner, jobs, registry (docs/environments.md)
    server/                 indexer, app, envs_api, built dashboard under static/
    report/                 static HTML and Markdown reports, log-entry drafts
    trainer/                the optional Trainer
    integrations/           optional training-library callbacks (docs/integrations.md)
      __init__.py           shared callback guard, backend registration and wall timing
      transformers.py       Transformers Trainer callback
      lightning.py          Lightning callback (`lightning.pytorch` / `pytorch_lightning`)
    analysis/               loss-landscape, attribution, representation and
                            interpretability analyses and the pre-flight runner; spec:
                            ready-made specs for classification, segmentation and regression
  skills/                   the two coding-agent skills (reapoch-read, reapoch-run), shipped
                            in the wheel as training_tracker/skills
  web/                      dashboard source
  examples/                 mnist_vae/, nuclei_unet/, vessel_3d/, lausanne_mra/,
                            experiment_loop/, finetune_text/
  assets/                   brand files and README screenshots
  scripts/                  scan_secrets.py (the secret scanner); build_grid_tables.py and
                            build_world_map.py (rebuild the bundled grid tables and the
                            dashboard's world map); remote_check/ (Colab, Intel and Mac
                            check kits)
  .githooks/pre-push        runs the scanner before a push
  .github/workflows/        ci.yml, publish.yml
  tests/
  docs/                     agents.md, analysis-spec.md, api.md, commands.md,
                            compatibility.md, configuration.md, energy.md,
                            environments.md, integrations.md, json.md, limits.md,
                            preflight.md, privacy.md, pypi.md, releasing.md, remote.md,
                            remote-check.md, search.md, stability.md, tutorial.md,
                            windows-check.md
```

### Packaging

The package is not published on a package index; install it from a checkout (see [README.md](README.md#install)). `server` is the only extra (`fastapi`, `uvicorn` for `tt serve`). The torch helpers, the Trainer and the analyses import `torch`, which is supplied by the training environment and never pinned by this package. A `torch` extra was in the original plan and was not added, because it would have declared nothing.

A test (`tests/test_sdk_stdlib_only.py`) enforces that nothing under `sdk/`, `store/`, `probes/`, `launcher/` or `envs/` imports a third-party package at module load, and that the SDK imports with site-packages switched off. CI runs it on every supported Python version. The original plan named import-linter for this; it is not used.

### Tooling

pixi with both platforms, ruff, pytest, a secret scanner with a pre-push hook, and CI. Section 19 describes the scanner and the CI jobs.

---

## 19. Security and privacy

[docs/privacy.md](docs/privacy.md) has the user-facing account and [docs/api.md](docs/api.md) the server's rules in full. This section states the design.

### What is recorded

- The SDK makes no network calls, and the server fetches no prices or mixes: it reads them from the cache only. A network call happens only where the user turned one on (an electricity price or a live generation mix, fetched by `tt`: [docs/privacy.md](docs/privacy.md)) or asked for one (`tt pull`, and the package tool that `tt env create` runs, or that the dashboard's environment page runs when actions are on).
- Environment variables are captured by allow-list only (section 10).
- What names the machine or the user is kept apart from what describes the run: in the `local` block of `provenance.json`, in `status.json` (host, process ids) and in `launch.json` (working directory, environment paths). Section 10 lists the block.
- On Linux and macOS every directory the tracker creates in the store has mode 0700. Existing directories are left as they are, and on Windows a new directory inherits from its parent.

### Credentials

Credentials belong in environment variables, which are not recorded unless they are on the allow-list of section 10. One that is given in the config or on the command line anyway is replaced by `<redacted>` before anything is written: in `config.json`, in the record of overrides, and in every record of the command line (`provenance.json`, `launch.json`, events, queue job files once the job has started). `tt run` also replaces a command-line credential of 8 characters or more in the output it captures.

One rule, in `sdk/config.py`, decides what counts. A name is read word by word. Words such as `password`, `secret`, `auth`, `credential` or `apikey` mark a credential; so does `token`, unless a measure word makes the name a setting (`max_tokens`); `api_key`, `access_key` and `private_key` always do, and any other name ending in `key` does when its value is a string of 16 characters or more. Every value under a table with such a name is replaced. A value is also replaced when it has the shape of a credential whatever it is called: a URL carrying a password, a private key block, the token formats of common providers.

The rule is a pattern match. It cannot see inside one quoted argument, and it hides some ordinary settings whose names contain `token`. Because the record no longer holds the credential, `tt resume` refuses a run whose command contained one.

### Sharing a run

`tt export` and the dashboard API share one field-rule module (`store/shareable.py`), which drops `local`, host/PIDs and path env vars and cuts paths in commands and names to their final component; `tt export` also defaults to omitting checkpoints, logs, `dirty.patch` and package names, and scrubs text files for local identifiers. `tt show --json` leaves out `local` unless `--local` is passed, and `tt show` and `tt doctor` write the home directory as `~`. See [docs/privacy.md](docs/privacy.md) and [docs/api.md](docs/api.md#privacy).

### Runs from elsewhere

An imported bundle is someone else's file. Every name in it is checked before anything is written, and the run is marked as imported. From then on nothing it recorded chooses a program, an environment or a directory: `tt resume` refuses it, `tt analyze` runs in an environment of this machine, and `tt repro` inspects only this machine's state. Names read from its manifests are checked like names from a URL, and its artifacts are served as inert files.

Two things do run code. Loading a checkpoint without the weights-only default unpickles whatever the file holds (section 15). `tt analyze` runs the spec file it is given, or `analysis_spec.py` in the current directory or the one a local run was started in. Neither is done on the tracker's own initiative, and for an imported run the directory it recorded is never searched.

### The server

The server binds to `127.0.0.1` and has no authentication. Binding elsewhere requires `--host` and prints a warning. What stands in for authentication is in section 13.

### The repository

- `scripts/scan_secrets.py` scans tracked/staged/untracked files and git history (fail-closed) for token shapes, forbidden filenames, high-entropy strings against `.secrets.baseline`, and `.secrets.local`; see [docs/privacy.md](docs/privacy.md#before-you-push) for commands and pre-push hook setup.
- CI (`.github/workflows/ci.yml`) runs for a pull request into `main` and when started by hand (`gh workflow run ci.yml --ref BRANCH`); a pull request into another branch runs nothing by itself, to spare a free plan's minutes. On Ubuntu and Windows: lint, the tests, and the tree and history scans; the torch tests against a CPU build; the SDK tests on Python 3.11, 3.12 and 3.13. On Ubuntu only: the format check, and a rebuild of the dashboard that fails if the committed bundle differs from what `web/` produces, followed by the dashboard's render tests. A new push to a pull request stops the run for the push before it. Jobs have read-only permissions, and actions and pixi are pinned to exact versions.
- The SDK has no dependencies. The dashboard's bundled libraries are listed in THIRD_PARTY_NOTICES.md.

---

## 20. Milestones

Each milestone ends with a check that can be run, not a judgment.

| | Scope | Acceptance check |
|---|---|---|
| **M0** | Repository scaffold, both platforms in `pixi.toml`, CI on Windows and Linux | `pixi run check` passes on Windows and in CI on both platforms |
| **M1** | Store format, SDK (`init`, `log`, `finish`, config), provenance, `tt run`, `tt ls`, `tt show`, `tt doctor` | The MNIST VAE example run with `--backend rocm`, `--backend directml`, and `--backend cpu` produces three complete run directories that validate against the schema, with no change to the script. The SDK imports in bare Python 3.11 to 3.14. |
| **M2** | Windows GPU telemetry, step-time breakdown, checkpoints, resume, stop-file, fallback detection, `tt doctor --smoke` | A run killed mid-epoch resumes to a continuous series. A run requesting an unavailable backend is flagged. Peak VRAM is recorded under both ROCm and DirectML. The smoke test passes on the installed nightly. |
| **M3** | Indexer, SQLite, API, dashboard with Runs and Run detail views, live stream | A chart updates within about 2 seconds of a `log` call. Deleting `index.sqlite` and running `tt reindex` restores an identical dashboard. |
| **M4** | Compare view, artifacts with image and audio, static reports, `tt log-entry`, bundles | A run made on Kaggle imports and overlays against a local run, with the provenance diff naming hardware as the difference. |
| **M5** | Queue, sweeps, Hardware view, registry, ONNX fidelity gate, Trainer | A 12-run grid sweep completes unattended. The Trainer reproduces the hand-written example's loss curve within noise. |
| **M6** | Linux telemetry probe, ROCm backend on a newer AMD GPU, port validation | The example passes on `linux-64`. The same config run on an older and a newer GPU appears side by side in the Hardware view. |

M1 and M2 deliver a usable command-line tracker. M3 is the largest single piece of work and the dashboard should start with only the two views listed.

### Implementation status (2026-11-16)

| | Status | Notes |
|---|---|---|
| M0 | Done | CI runs on `ubuntu-latest` and `windows-latest`. |
| M1 | Done | Verified on the development machine with the MNIST VAE example on ROCm, DirectML and CPU. SDK tests pass on Python 3.11, 3.12, 3.13 and 3.14. |
| M2 | Done, with gaps | ROCm and DirectML resume, peak VRAM, operator fallbacks, backend changes and Windows ADL GPU temperature/power (idle) are implemented. `torch.compile` probing remains opt-in and untested. |
| M3 | Done | Runs, Run detail, Compare and Hardware views. Checked in a headless browser in both themes, including a live run. |
| M4 | Mostly done | Compare, static reports, `tt log-entry`, bundles, and artifact display are implemented, and Colab T4 runs were imported as bundles. Nothing logs audio yet. |
| M5 | Done, with gaps | Queue and sweeps (a 12-run sweep ran unattended on ROCm), the registry, the Trainer (same final loss as the hand-written loop on ROCm and DirectML), and ONNX export with the fidelity check. Queue and Models pages in the dashboard. Gaps: ONNX export and Trainer mixed precision are tested on CPU only; no Bayesian search. |
| M6 | Mostly done | Linux CPU, Linux ROCm (TheRock nightly on RX 5700 XT, in a venv made by hand and in one made by `tt env create`), Linux CUDA (Colab T4, L4 and A100), and Linux AMD (`sysfs`/`hwmon`) and NVIDIA (`NVML`) probes have run on real hardware. See [docs/limits.md](docs/limits.md) for exact scope and remaining untested targets (MPS, Windows CUDA). |

Added after the original plan:

- **Analysis** (`training_tracker.analysis`, `tt analyze`). Loss landscape and sharpness, input attribution, and representation analysis, plus a gradient monitor for use during training. Analyses run in the training environment and write plain JSON and PNG files into the run directory (`analysis/<name>.json`, `artifacts/analysis/<name>/`), which the dashboard renders without needing PyTorch, and which `tt analyses RUN [NAME ...]` lists or prints. A user-written spec function rebuilds the model and data, because a checkpoint holds neither. Each analysis declares the context fields it needs and is skipped when they are absent.
- **Traceability** (`training_tracker.store.lineage`, `tt trace`, `tt verify`, `tt repro`). Runs declare their inputs in `lineage.jsonl`; outputs are derived from the checkpoint, artifact and registry records that already carry hashes. Files are traced by content hash, so a renamed or moved checkpoint still resolves to the run that produced it.
- **Mixed-precision speed** is measured by `tt doctor --smoke` alongside correctness. On the RX 5700 XT under ROCm it is slower than full precision.
- **Layered settings** (`training_tracker.settings`, `tt config`). A per-user file, a committed project file and an uncommitted local one replace the single machine config that the original plan kept in the store (section 7). The `[capture]` settings switch parts of a run's record off, and two settings let a project require a question and a prediction.
- **Cleanup** (`training_tracker.store.gc`, `tt gc`). Removes checkpoints that runs which ended a while ago no longer need, keeping the newest, the best, the ones the run was set to keep (`keep_every`, `keep_improved`) and any that another run started from, and empties old entries of the trash. It reports only, unless `--apply` is given, and never follows a link or leaves the store.
- **Storage** (`training_tracker.store.usage`, `tt storage`). The size of each part of a run, and a forecast of what a run like it would take with a given number of checkpoint saves under a retention policy.
- **SHAP and M-PHATE** (`analysis/attribution.py`, `analysis/m_phate.py`, `analysis/activations.py`). Three SHAP methods against a background of inputs; DeepSHAP uses Captum when the run's environment has it, and nothing else in the project imports it. M-PHATE is implemented here from the paper, because the authors' package and its dependencies are GPL-3.0 and unmaintained. It reads a history of activations that an `ActivationRecorder` saves during training (section 6), or else the run's checkpoints.
- **Trash and restore** (`training_tracker.store.trash`, `tt rm`, `tt restore`). A removed run moves to the trash by one rename, its record sealed with a SHA-256 for each file, and comes back the same way with one `restored` event added. Every move is a line in an append-only journal, under one lock (section 11).
- **A Settings page** in the dashboard, which changes appearance only (sections 13 and 14).
- **The analysis spec as a standard** (`analysis/spec.py`, `analysis/runner.py`; [docs/analysis-spec.md](docs/analysis-spec.md)). The contract is one function, `build(request)`, returning a `Context`. Factories for classification, segmentation and regression fill the `Context` from a model, held-out data and a loss, and write what they chose into `Context.about`, which is stored in each result's `params.spec`. `NEEDS` in the runner lists the fields each analysis needs; `tt analyze --check` prints it for a spec without analysing, and a test runs every analysis against four specs to hold the table to what the analyses do.
- **Analyses share passes over the data** (`Context.cache`): the representation analyses, and the unit analyses for all their layers, run the model over the same data once. The landscapes can evaluate several points in one call of the model (`torch.func.vmap` over stacked weights, the `chunk` option); the default does so only where it was measured to pay ([docs/limits.md](docs/limits.md)).
- **Searches with cuts** (`launcher/sweep.py`, `store/search.py`, `tt sweep --cuts`; section 11, [docs/search.md](docs/search.md)): seed noise, successive halving by epoch budgets, a plan from measured pace, a report of what the cuts cost, and Optuna as an optional proposer.
- **Named sets of extra packages** for `tt env create --set` (`envs/presets.py`): `analysis`.
- **Interpretability analyses**, run by `tt analyze` like the others: examples, ablation and attribution for single hidden units, activation and attribution patching, steering, sparse autoencoders, and a timeline of measurements across a run's checkpoints.

Differences from the design above, all deliberate:

- Runs are stored flat under `runs/<run_id>/` (section 6).
- The index holds the run list and series only; small documents are read from the run directory (section 12).
- Capability probes run in a child process, because an unsupported feature can abort the interpreter instead of raising. Requesting a bfloat16 tensor under DirectML does exactly that.
- Partial CPU fallback is detected from the framework's warnings rather than from a throughput heuristic (section 8).
- The launcher puts its own copy of the SDK on `PYTHONPATH` for the child, so a training environment needs no install and is never modified.
- ONNX export is a function called from a script, `export_onnx(run, model, example_input)`, not a `tt export-onnx` command. A checkpoint holds weights, not the model class, so a command could not rebuild the model.
- The Trainer takes the optimizer as a factory and refuses one that does not hold the model's parameters. Moving a model to the DirectML device replaces its parameters, so an optimizer built before the move trains nothing and raises no error. This was found when the first Trainer run on DirectML finished with an unchanged loss.
- The queue worker exits when a job is stopped by hand, instead of starting the next one.
- `tt resume` hands the run to the script through `TT_RUN_DIR`, the way `tt run` does, together with `TT_RESUME`. `TT_RESUME_FROM` is for a script started by hand (section 6).
- Machine details are kept apart in the provenance and left out of bundles, API responses and `tt show --json`, and credential values are replaced before a record is written (sections 10 and 19). The original plan had a shorter rule for both.
- Checkpoints load weights only by default, and an imported run is marked and never executed (sections 15 and 19).

Planned in this document and not built:

- A migration command for old run directories (section 6).
- The optional use of `psutil` (section 9).
- Baselines given as fixed metric values (section 10).
- CPU-only jobs running beside a GPU job, and a detached queue worker (section 11).
- Reordering jobs from the dashboard (section 14).
- A `torch` extra, and import-linter (section 18).

---

## 21. Open questions and risks

| Item | Position |
|---|---|
| **Name** | The product is Reapoch, the Python package installs as `reapoch`, the import name is `training_tracker`, and the CLI command is `tt`. The package is not on a package index, so it is installed only from a checkout (section 18). |
| **Dashboard cost** | A custom UI is the largest ongoing maintenance cost. Mitigation: two views at M3, static reports as a fallback that always works, no feature added to the UI before it exists in the CLI. |
| **Frontend stack** | React and TypeScript are chosen for familiarity to reviewers and ecosystem depth. A server-rendered approach would be lighter. Revisit only if the toolchain becomes a burden. |
| **ROCm nightly is a moving target** | The preferred local backend is an unofficial nightly for this card. Mitigation: backend swap is one flag, each new nightly passes `tt doctor --smoke` before use, and the build string is recorded on every run so a regression can be traced to a build. Keep the verified build frozen and install any newer nightly into a second environment rather than upgrading in place. |
| **DirectML is frozen** | The fallback backend cannot move past its pinned torch. Treat it as legacy: support it, do not design around its limits. |
| **AMD PyTorch on Windows is partial** | When this was written, AMD's support matrix said the entire ROCm stack is not yet supported on Windows (section 22). Capability probing exists so that what works is measured per machine. |
| **JSONL at high frequency** | Logging thousands of scalars per second will produce large files. Mitigation: buffered writes, guidance to log every N steps, optional compaction of finished runs. Measure before optimising. |
| **Histograms and tensors** | Not in the first milestones. When added they go to chunked `.npz` files with a JSONL index, not into the scalar stream. |
| **Windows counter quirks** | Counter instances are created and destroyed with processes and adapters. The probe must re-enumerate and tolerate missing instances. |
| **Aim's current Windows status** | Checked in November 2026 against the issue and the pull request linked in section 22, not by installing a current release. It does not change the decision to build, but section 3 should be corrected if it has changed. |
| **Scope** | Multi-GPU, remote access, and collaboration stay out. Each would change the storage model. |

---

## 22. References

- AMD, Windows support matrices by ROCm version: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html
- AMD, PyTorch on Windows release notes (7.2): https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-7-2.html
- AMD ROCm nightly wheel indexes: https://nightly.repo.amd.com/rocm/core/whl-next/ and https://nightly.repo.amd.com/rocm/pytorch/whl-next/
- Microsoft DirectML, whose README states that it is in maintenance mode: https://github.com/microsoft/DirectML
- AMD, The Road to ROCm on Radeon for Windows and Linux: https://www.amd.com/en/blogs/2025/the-road-to-rocm-on-radeon-for-windows-and-linux.html
- Trackio documentation: https://huggingface.co/docs/trackio/index.md
- Aim, Windows installation issue, open since 2022: https://github.com/aimhubio/aim/issues/2064
- Aim, Windows support pull request, closed without being merged in 2025: https://github.com/aimhubio/aim/pull/2415
- MLflow: https://mlflow.org
- Weights & Biases: https://wandb.ai
- TensorBoard: https://www.tensorflow.org/tensorboard
- uPlot: https://github.com/leeoniya/uPlot
