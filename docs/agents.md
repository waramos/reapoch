# Agent mode and guardrails

`tt` can enforce guardrails when a coding agent drives it. People working by hand
see no change in behaviour, except that `--max-runs` / `--max-minutes` budgets
and untrusted-text markings apply whenever used or read.

## Switching agent mode on

Agent mode is active when the environment variable `TT_AGENT` is set to anything
other than an empty string or `"0"` (for example `TT_AGENT=1`).

- `tt status --json` includes `"agent_mode": true` or `false`.
- `tt status` prints `agent mode: on` when active.
- `tt doctor` prints `agent mode   on` or `agent mode   off`.

## Confirmation (`--yes`)

In agent mode, every command that deletes, overwrites, executes a file other
than the training command, changes the machine's configuration, or reaches
another machine requires `--yes`.

Without `--yes` in agent mode, the command changes nothing, writes a message on
standard error stating what it would have done and that `--yes` is needed, and
exits with code `8`. Commands that only append a new entry, write a new report
or log entry, or launch/control a training run do not require `--yes`.

| Command | Needs `--yes` in agent mode | Why / condition |
|---|---|---|
| `tt rm` | Yes | Moves runs to trash (unless `--dry-run`) |
| `tt restore` | Conditional | Only with `--force` (overwrites an existing run in the store) |
| `tt gc` | Conditional | Only with `--apply` when the plan deletes checkpoints, temp files or aged trash |
| `tt models-rm` | Yes | Deletes one or all registered versions of a model |
| `tt queue clear` | Yes | Deletes finished queue job records |
| `tt queue rm` | Yes | Cancels a queued job |
| `tt env remove` | Yes | Removes an environment from configuration (and deletes it with `--delete`), unless `--dry-run` |
| `tt env create` | Yes | Runs environment tools and edits configuration (unless `--dry-run`) |
| `tt project new` | Conditional | With `--tool` (creates an environment) or `--git` (runs `git init`), unless `--dry-run` |
| `tt import` | Conditional | Only with `--force` (replaces an existing run in the store) |
| `tt export` | Conditional | Only when the target bundle file already exists (would overwrite) |
| `tt config set` | Conditional | When setting a machine key (`store`, `remotes.*`, `backends.environments.*`, `datasets.*`, `projects.roots`, `gc.*`, `energy.*`; see [configuration.md](configuration.md#machine-settings-and-approval)) |
| `tt config unset` | Conditional | When unsetting a machine key |
| `tt config init` | Conditional | Only with `--local` when creating and trusting a new `tt.local.toml` |
| `tt config trust` | Yes | Approves a project directory's local machine configuration |
| `tt config untrust` | Yes | Changes machine trust configuration |
| `tt analyze` | Yes | Executes an external Python spec file (including with `--check`) |
| `tt doctor` | Conditional | Only with `--smoke` (runs smoke-test training code and writes cache files) |
| `tt remote add` | Yes | Saves a remote store target in machine configuration |
| `tt remote rm` | Yes | Removes a remote store target from configuration |
| `tt pull` | Yes | Connects to another machine and copies runs |
| `tt serve` | Conditional | Only with `--allow-actions` (lets the dashboard create environments and execute code) |
| `tt agent install` | Conditional | Only with `--force` when differing destination files would be overwritten (unless `--dry-run`) |
| `tt run` | No | Launches the training command itself (governed by device strictness and GPU lock) |
| `tt resume` | No | Relaunches the training command itself (governed by device strictness and GPU lock) |
| `tt stop` | Conditional | Only with `--kill` (ends the run's process tree). A plain stop request, and `--cancel`, need nothing |
| `tt ls` | No | Read-only |
| `tt show` | No | Read-only |
| `tt compare` | No | Read-only |
| `tt metrics` | No | Read-only |
| `tt logs` | No | Read-only |
| `tt wait` | No | Read-only |
| `tt status` | No | Read-only |
| `tt validate` | No | Read-only |
| `tt diagnose` | No | Read-only |
| `tt energy` | No | Read-only |
| `tt grid` | No | Reads an opt-in live mix and changes only its own cache |
| `tt price` | No | Reads an opt-in price source and changes only its own cache |
| `tt region` | No | Read-only selected region and bundled source plan |
| `tt region list` | No | Read-only bundled catalogue |
| `tt region show` | No | Read-only source plan and yearly tables |
| `tt region set` | Yes, in agent mode | Changes a global machine setting, like `tt config set energy.region` |
| `tt home` | No | Read-only |
| `tt storage` | No | Read-only in this version (reports usage and forecasts; has no delete mode) |
| `tt tag` | No | Appends an annotation entry; never deletes or overwrites |
| `tt report` | No | Writes a new report only |
| `tt log-entry` | No | Writes a new log entry only; never replaces existing files |
| `tt reindex` | No | Rebuilds only the derived SQLite index cache from run directories |
| `tt demo` | No | Runs the built-in plain-Python demo |
| `tt promote` | No | Registers a new model version; never deletes or overwrites |
| `tt models` | No | Read-only |
| `tt trace` | No | Read-only |
| `tt verify` | No | Read-only |
| `tt repro` | No | Read-only |
| `tt analyses` | No | Read-only |
| `tt preflight` | No | CPU estimate from a trusted local analysis spec; no run changes |
| `tt agent path` | No | Read-only |
| `tt agent template` | No | Prints project instructions to stdout only |
| `tt config show` | No | Read-only |
| `tt config path` | No | Read-only |
| `tt config get` | No | Read-only |
| `tt config validate` | No | Read-only |
| `tt env tools` | No | Read-only |
| `tt env list` | No | Read-only |
| `tt env check` | No | Runs only the built-in read-only probe script in the configured environment |
| `tt queue add` | No | Adds a new queued job record |
| `tt queue ls` | No | Read-only |
| `tt queue run` | No | Runs queued training commands (governed by budgets and GPU lock) |
| `tt queue stop` | No | Writes a worker stop request |
| `tt sweep` | No | Queues or runs sweep jobs/searches (run-starting forms require budgets and take GPU lock) |
| `tt remote ls` | No | Read-only |

## Devices and one GPU job at a time

In agent mode:

- **Strict backends**: any requested backend that is unavailable fails as an
  error and never silently falls back to another backend (`TT_STRICT_DEVICE=1`).
  This applies to `tt run`, `tt resume`, `tt analyze`, `tt doctor --smoke`,
  queued jobs and searches.
- **Smoke tests**: `tt doctor --smoke` is refused without `--yes`.
- **Single GPU launch lock**: any launch on a backend other than `cpu`
  (`tt run`, `tt resume`, `tt queue run`, or a `tt sweep` run) takes a
  machine-wide lock file (`launch.lock`) in the store for the lifetime of the
  run. A second non-CPU launch while that process lives is refused immediately
  with exit code `8` and prints the ID of the run holding the lock. Locks left
  behind by processes that died are recognised as stale and taken over.
  Launches on `cpu` do not take the lock, and outside agent mode nothing is locked.
  The store must be the same for all participating launches on the machine;
  separate stores have separate locks. A small `launch.mutex` file serialises
  lock updates, including stale takeover. Its operating-system lock is released
  when a process exits; the file itself remains. A live training child still
  prevents takeover if its supervisor has died.

## Budgets

`tt queue run` and every run-starting form of `tt sweep` (`tt sweep --cuts`,
`tt sweep --run`, `tt sweep continue`, and `tt sweep noise --seeds`) accept
`--max-runs N` and `--max-minutes M`, both in and out of agent mode.

- When either limit is reached, no further run is started.
- When `--max-minutes` expires while a run is training, the active run is asked
  to stop after its current step.
- The command prints which limit (`--max-runs` or `--max-minutes`) ended it.
- In agent mode, starting `tt queue run` or any run-starting form of `tt sweep`
  without at least one of `--max-runs` or `--max-minutes` is refused with exit
  code `8` and a message naming both options.

### A budget of energy or money

`--max-runs` and `--max-minutes` limit a queue or a search by count and by time. A loop that
an agent drives one run at a time can also keep a budget of energy, or of money at an
electricity price: after each run `tt energy RUN --json` gives what the run used
(`gpu_energy_kwh`, `total_energy_kwh` when a rest-of-machine figure is entered, and `cost`),
and `tt price --json` gives the day's price when a source is set
([energy.md](energy.md#a-live-price)). [`examples/experiment_loop/`](../examples/experiment_loop/README.md)
is such a loop, written out: it changes one setting at a time, decides across seeds on the
declared validation metric, and stops before the run that would take it past its budget.
It is a script that calls the commands above, not a part of the tool: nothing in `tt`
refuses a run for its energy.

## Untrusted text

Runs imported from bundles (`tt import`) or pulled from remote machines
(`tt pull`) carry text that someone else wrote. Both in and out of agent mode:

- In text output, `tt show` and `tt logs` print a one-line notice stating where
  the run came from and that its text is data, not instructions.
- In JSON output (`tt ls`, `tt show`, `tt logs`, `tt metrics`, `tt compare`,
  `tt diagnose`), untrusted runs include `"untrusted_text": true` and
  `"untrusted_source"`; see [json.md](json.md#untrusted-text).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | General error (or failed run / `models-rm` outside agent mode) |
| `2` | Usage error, or a search paused before completion (`--within`, `--max-runs`, `--max-minutes`) |
| `3` | Run, metric, project or comparison match not found |
| `4` | Ambiguous run reference |
| `5` | `tt wait` / `tt logs --follow`: a waited-for run failed or became stale |
| `6` | `tt wait` / `tt logs --follow`: a run stopped, none failed |
| `7` | `tt wait`: timed out |
| `8` | Refused by an agent-mode guardrail (missing `--yes`, missing `--max-runs` / `--max-minutes`, or active GPU `launch.lock`) |
| `130` | Interrupted (Ctrl+C) |

## A project's training contract

`tt project new DIR` includes an `AGENTS.md` template unless `--no-agents-md` is
set. It never replaces existing instructions, and `--dry-run` lists the file
without writing it. For an existing project, `tt agent template` prints the same
template to stdout; redirect it to `AGENTS.md` only when you intend to create or
replace that file. Fill in the training contract with the user: data splits,
metric direction, target transforms, schedule, baseline, checkpoint and seed
policy are project knowledge that the run record cannot supply.

## Eight runs as an acceptance test

The eight CPU runs in `tests/test_flawed_runs.py`, made by
`tests/fixtures/flawed_runs/train.py`, are the tool's own acceptance test for
“can an agent tell what went wrong from the command line?”. They use synthetic
data in a temporary store, with hardware and provenance collection faked and
telemetry disabled. The tests inspect diagnosis facts, never demand a verdict.
The shared test settings reduce training and validation sizes and input dimensions;
these are CPU checks, not evidence about any GPU backend.

| Name | Settings | The truth |
|---|---|---|
| a | Defaults | Healthy classifier; validation accuracy rises to about 0.75. |
| b | `lr=8.0` | Learning rate far too high; near chance with high loss and no NaN. |
| c | `train_size=96 hidden=512 epochs=80 label_noise=0.35 lr=0.1` | Severe overfit; training accuracy reaches 1.0 and validation loss rises from an early minimum. |
| d | `lr=0.000001` | No learning; loss stays flat. |
| e | `data_delay_ms=25 epochs=6` | Slow data loading, otherwise healthy. |
| f | `break_at_epoch=4` | Training crashes with RuntimeError: shapes cannot be multiplied. |
| g | `task=regression target_scale=2000 lr=0.01` | Loss overflows to NaN in the first epoch. |
| h | `task=regression target_scale=1.0 lr=0.01` | Healthy regression; validation MAE falls. |
