# Configuration

Reapoch runs without any configuration. Settings say where runs are stored, which environment provides each backend, what a run records, how many checkpoints are kept, and how the dashboard looks.

## The idea

Settings come from several files. Each file is a layer, and a later layer overrides an earlier one, setting by setting. One file holds your own defaults for every project. A project can add a file that is committed with it, and a second file that never is.

Some settings describe one machine: where the store is (the directory that holds your runs), which Python interpreters to start, where datasets are, how the store is cleaned up, and in which directories the dashboard may create environments. These are called machine settings here. They are of no use on another machine, and they name your disks and directories, so they do not belong in a repository. They also decide which program is run and where files are written and deleted. A file that arrived with someone else's project must never be able to set them. Machine settings are therefore read only from files that are yours: one file per user that sits outside every repository, and one file per project that git ignores.

Everything else is a portable setting. A project can commit those.

A problem in a settings file never stops a training run. The entry is ignored, a warning is printed, and `tt config validate` lists every problem.

## Layers

| # | Layer | File | Committed? | What it may set |
|---|---|---|---|---|
| 1 | defaults | Built in | | |
| 2 | global | `config.toml` in the config directory (the folder `training-tracker` keeps its earlier name):<br>Windows: `%APPDATA%\training-tracker\config.toml`<br>macOS: `~/Library/Application Support/training-tracker/config.toml`<br>Linux: `$XDG_CONFIG_HOME/training-tracker/config.toml`, or `~/.config/training-tracker/config.toml` when that variable is not set | No. It is outside every repository. | Everything |
| 3 | project | `tt.toml` in the project directory, on every system | Yes | Portable settings only. A machine setting written here is ignored, with a warning. |
| 4 | local | `tt.local.toml` in the project directory, on every system | No. Git must ignore it. | Everything. Its machine settings count only if git does not track the file and the project directory has been approved (see [below](#machine-settings-and-approval)). |
| 5 | environment | The variables `TT_HOME` and `TT_STRICT_DEVICE` | | `TT_HOME` is the store. `TT_STRICT_DEVICE` is `run.strict_device`: `1`, `true`, `yes` or `on` turn it on, and any other value that is not empty turns it off. |
| 6 | explicit | Command-line flags and arguments to `tt.init()` | | What the flag or argument names, for that one command or run |

The config directory also holds three files that the tools write themselves: `ui.json`, what the dashboard's Settings page saved; `trusted.json`, the list of approved project directories; and `envs.json`, the list of environments that `tt env create` made (see [environments.md](environments.md#what-is-recorded-where)).

How layers combine:

- Tables merge, so a file only needs the settings it changes. A list replaces the list below it.
- In `[datasets]` and `[backends.environments]` each entry is a setting of its own. A project's local file can add `mnist` without losing the `cifar` entry of the global file.
- A value of the wrong type or outside its limits is ignored, and the value from the layer below stands. An unknown name is ignored, which makes a typing mistake visible. A file that is not valid TOML is ignored as a whole.
- In a path, `~` is the home directory. A relative path starts at the directory of the file it is written in. Environment variables in a path are not expanded.
- A warning names the layer (`tt.toml: ...`), never a path.

### How the project directory is found

The project directory is the first directory that holds a `tt.toml` or a `tt.local.toml`. The search starts in the working directory and climbs through its parents. It stops at the root of the git repository, the directory that holds `.git`, and never looks above it. A file left in a shared parent directory can therefore not configure the tool. Outside a git repository only the working directory itself is looked at.

The two files are looked for separately, each by the same climb. The `tt.toml` that applies is the nearest one, and so is the `tt.local.toml`, and they need not be in the same directory. A repository can therefore hold several projects, each with its own committed `tt.toml` (an example folder, say), and a single `tt.local.toml` at its root that tells this machine where runs and datasets are. Approval belongs to the directory that holds the `tt.local.toml`.

Two environment variables override the locations:

| Variable | Effect |
|---|---|
| `TT_CONFIG_DIR` | The config directory. `config.toml`, `ui.json`, `trusted.json` and `envs.json` are read from and written to this directory. |
| `TT_PROJECT_DIR` | The project directory, with no search. Set to an empty value, it turns project settings off: neither `tt.toml` nor `tt.local.toml` is read. |

`tt config path` prints what was found (sample output captured on Windows):

```
global: ~\AppData\Roaming\training-tracker\config.toml (exists=True)
project: D:\projects\my-project\tt.toml (exists=True)
local: D:\projects\my-project\tt.local.toml (exists=True tracked=False trusted=True)
store: D:\ml-runs (local)
config dir: ~\AppData\Roaming\training-tracker
project root: D:\projects\my-project
```

The word after the store is the layer that chose it. Outside a project the `project` and `local` lines are missing and the last line reads `project root: none`.

## Machine settings and approval

These are the machine settings:

- `store`
- every entry of `[remotes]`
- every entry of `[backends.environments]`
- every entry of `[datasets]`
- `roots` under `[projects]`
- everything under `[gc]`
- everything under `[energy]`

They are read from the global file and from `tt.local.toml`, and from nowhere else. Three rules keep that safe.

**A committed project file cannot set them.** `tt.toml` comes with a clone. If it could set `store`, a stranger's repository could choose where your runs are written. If it could set `[backends.environments]`, `tt run --backend` and `tt doctor` would start an interpreter of their choosing. If it could set `[projects]`, it could widen where the dashboard may create directories. If it could set `[gc]`, it could make `tt gc` delete more. A machine setting in `tt.toml` is ignored, and the warning says where to put it:

```
tt.toml: 'store' describes one machine and is ignored here; put it in tt.local.toml, which is not committed
```

**`tt.local.toml` is ignored when git tracks it.** A tracked file is a committed file: everyone who clones the repository gets it, so it is treated exactly like `tt.toml`. Its machine settings are ignored and its portable settings still apply. The warning names the fix: `git rm --cached tt.local.toml`, then list the file in `.gitignore`. The check asks git whether it tracks the file (`git ls-files`). Outside a repository the file counts as not tracked. Inside one, when git cannot be asked (git is not installed, does not answer, or will not open the repository), the file may be a committed one and is treated as if it were: its machine settings are ignored with a warning, and `tt config set --local` and `tt config init --local` refuse to write machine settings into it. Use `--global` for those until git answers.

**A project directory must be approved once.** The git check cannot see everything. A downloaded archive of a repository that committed `tt.local.toml` contains the file and no git history, so nothing shows that the file came from someone else. For that reason the machine settings in `tt.local.toml` count only when the project directory is on this machine's approved list, `trusted.json` in the config directory. Until then they are ignored:

```
tt.local.toml: 'store' is ignored because this project directory has not been approved on this machine. If you wrote tt.local.toml yourself, run 'tt config trust' in the project
```

`tt config trust` approves the project directory you are in. It prints what that allows:

```
Approved this project directory. Its tt.local.toml, as long as git does not track it, may now choose where runs are stored, which interpreters are run, where datasets are, how the store is cleaned up and where the dashboard may create environments.
```

Read `tt.local.toml` before you approve a directory you did not create. `tt config untrust` withdraws the approval.

Approval is for one directory, by its full path. A copy of the project, or the project after it was moved or renamed, is not approved.

Approval happens on its own in exactly two cases, both of which create the file:

- `tt config init --local`, when there was no `tt.local.toml` and the command wrote one.
- `tt config set` of a machine setting, when there was no `tt.local.toml` and the command wrote one.

It does not happen in any other case:

- `tt config init --local` when `tt.local.toml` already exists. The file is kept, and the command says that the project is not approved.
- `tt config set` of a machine setting when `tt.local.toml` already exists and the project is not approved. The command refuses and writes nothing: the file may have arrived with the project.
- `tt config set --local` of a portable setting. It is written, and nothing is approved.
- Writing or editing `tt.local.toml` by hand. Run `tt config trust` afterwards.

An unapproved or tracked `tt.local.toml` is not ignored as a whole. Its portable settings apply, as they would from `tt.toml`.

## Getting started

Run these in the project directory. A directory becomes a project when it holds a `tt.toml` or a `tt.local.toml`. Before that, `tt config set` without a flag writes to the global file, so start with `init`.

`tt config init --local` writes a commented `tt.local.toml`. In a git repository it first adds the file to the project's `.gitignore`, unless git ignores it already (the sample output below was captured on Windows; on Linux, paths such as `~/ml-runs`, `~/venvs/example` and `~/data/mnist` work the same way):

```
> tt config init --local
Added tt.local.toml to the project's .gitignore.
Approved this project's local machine settings.
local: D:\projects\my-project\tt.local.toml
```

`tt config set` picks the file from the setting: machine settings go to `tt.local.toml`, everything else to `tt.toml`. It prints what it set, as JSON, and the file it wrote (paths as on Windows).

```
> tt config set store D:/ml-runs
store = "D:/ml-runs"
local: D:\projects\my-project\tt.local.toml
> tt config set backends.environments.rocm venv:D:/venvs/example
backends.environments.rocm = {"venv": "D:/venvs/example"}
local: D:\projects\my-project\tt.local.toml
> tt config set datasets.mnist D:/data/mnist
datasets.mnist = "D:/data/mnist"
local: D:\projects\my-project\tt.local.toml
> tt config set checkpoints.keep_last 5
checkpoints.keep_last = 5
project: D:\projects\my-project\tt.toml
```

`tt config show --origin` lists every setting with the layer its value came from (sample output captured on Windows). Values are printed as JSON, which is why a Windows path has doubled backslashes. The home directory is printed as `~`.

```
> tt config show --origin
project = "" (default)
store = "D:\\ml-runs" (local)
backends.preference = [] (default)
backends.environments.rocm.venv = "D:\\venvs\\example" (local)
datasets.mnist = "D:\\data\\mnist" (local)
run.config = "" (default)
...
checkpoints.keep_last = 5 (project)
checkpoints.best_metric = "" (default)
...
```

Warnings, if there are any, follow the list.

`tt config validate` prints every warning, and also checks that the store's parent directory, each configured interpreter or manifest, and each dataset directory exist. It exits with 1 if it found a problem. In a terminal a warning can appear twice: once in this list, and once on the error stream with `[tt] warning:` in front.

```
> tt config validate
backends.environments.rocm: interpreter or manifest does not exist
datasets.mnist: path does not exist
```

```
> tt config validate
Settings are valid.
```

To set up defaults for every project instead, use `tt config init --global` and `tt config set ... --global`. A committed `tt.toml` can be this small (see [examples/mnist_vae/tt.toml](../examples/mnist_vae/tt.toml)):

```toml
project = "mnist-vae"

[capture]
git_patch = false          # do not save uncommitted changes with each run

[checkpoints]
keep_last = 2
best_metric = "val/loss"
```

## Every setting

All settings are optional. Text is at most 1000 characters. A colour is `#` and six hex digits, such as `#3b82f6`, and nothing else is accepted.

### Top level

| Setting | Type | Default | What it does |
|---|---|---|---|
| `project` | text | `""` | The project that runs started in this directory belong to. `tt run --project` and `tt.init(project=...)` come first. With none of the three, the name of the working directory is used. |
| `store` | path | not set | Machine setting. Where runs are stored. `TT_HOME` overrides it, and without either the store is `~/.training-tracker` (the folder keeps its earlier name). `tt home` prints the store in use and the layer that chose it. |

`tt config show` prints the `store` setting, which is `null` when no file sets it. It does not show `TT_HOME`; `tt config path` and `tt home` do.

A store may sit inside a project directory, for example `store = ".tt"` in `tt.local.toml`. The tracker writes a `.gitignore` holding `*` into every store it creates, so the contents cannot be committed by accident.

### `[backends]`

| Setting | Type | Default | Limits | What it does |
|---|---|---|---|---|
| `preference` | list of names | `[]` | At most 64 names | The order in which backends are tried when a run does not ask for one. The built-in order `rocm`, `cuda`, `directml`, `mps`, `cpu` is used when the list is empty, and for backends the list leaves out. A request for one backend (`tt run --backend`, the `TT_BACKEND` variable, or `backend` in the run's config) comes before this list. |

### `[backends.environments]`

Machine setting. Each entry names the environment that provides one backend. `tt run --backend NAME` runs the command in it. An entry has one of four forms:

```toml
[backends.environments]
rocm  = { venv = "~/venvs/example" }                 # a virtual environment directory
cpu   = { python = "/usr/bin/python3" }              # an interpreter
cuda  = { pixi = "cuda", manifest = "~/projects/workspace/pixi.toml" }
torch = "torch"                                      # a pixi environment of the project the command is run from
```

On Windows, a path such as `D:/venvs/example` works the same way, and `directml = { pixi = "directml", manifest = "D:/projects/workspace/pixi.toml" }` configures the Windows-only DirectML backend.

Names are at most 100 characters. With `tt config set`, write the value as `venv:PATH`, `python:PATH`, `pixi:NAME` or `pixi:NAME@MANIFEST`.

`tt env create --register-as NAME` creates an environment and writes its entry here in one go, by the same rules as `tt config set`. See [environments.md](environments.md).

### `[datasets]`

Machine setting. Each entry is a short name for a dataset directory. A script asks for it with `run.dataset("mnist")`, and the run records the name and a fingerprint of the files, never the path.

The fingerprint is one of two kinds. `stat`, the default, hashes file names, sizes and modification times: it is quick and it misses a change that keeps a file's size and time. `content` hashes the bytes of every file: it catches any change and reads the whole dataset. Ask for it in the script with `run.dataset("mnist", method="content")`, or make it the default with `dataset_fingerprint` under `[capture]`. Either kind is cached for a day; `run.dataset("mnist", refresh=True)` computes it again. A comparison lists the fingerprints under `data`, and adds a caution for a run whose fingerprint is `stat`.

```toml
[datasets]
mnist = "~/data/mnist"
```

### `[remotes]`

Machine setting. Each entry maps a short name to a remote store URL (`ssh://...` or `colab://...`) for `tt pull`. Manage them with `tt remote add` and `tt remote rm`; see [remote.md](remote.md) and [commands.md](commands.md#follow-runs-on-another-machine).

### `[projects]`

| Setting | Type | Default | Limits | What it does |
|---|---|---|---|---|
| `roots` | list of directories | `[]` | At most 64 | Machine setting. The workspace roots: the directories in which the dashboard may create environments and projects, when it was started with `tt serve --allow-actions`. With an empty list it can create environments only in the store, under `envs`. |

```toml
[projects]
roots = ["~/ml", "~/experiments"]
```

A request from the dashboard names a root and a path below it. The path is refused if it leaves the root or passes through a symbolic link or a junction. The command line is not bound by this setting: `tt env create --path` and `tt project new` take the directory you type.

A list replaces the list of the layer below it, like every list. With `tt config set`, write the value as JSON: `tt config set projects.roots '["~/ml"]'`.

### `[run]`

| Setting | Type | Default | What it does |
|---|---|---|---|
| `config` | path | `""` | A TOML or JSON file of default hyperparameters. It is applied after the defaults in the script (`tt.init(config=...)`) and before a `--config FILE` argument and `key=value` overrides. It must be an existing file inside the project directory, otherwise it is ignored with a warning. |
| `require_question` | true or false | `false` | `tt run`, `tt queue add` and `tt sweep` refuse to proceed without `--question`. |
| `require_prediction` | true or false | `false` | `tt run`, `tt queue add` and `tt sweep` refuse to proceed without `--predict`. |
| `strict_device` | true or false | `false` | A run fails if the backend it asked for is unavailable, instead of using another one. `tt run --strict` and `TT_STRICT_DEVICE` override it. |

The two `require_` settings are enforced for `tt run`, `tt queue add` and `tt sweep`. A script started directly is not checked.

### `[capture]`

What a run records. All of these are portable, so they can be set per user or per project. Turning one off makes runs lighter and more private. Each switch affects runs started afterwards; existing runs are not changed.

| Setting | Type | Default | Limits | When it is on | What is left out when it is `false` |
|---|---|---|---|---|---|
| `telemetry` | true or false | `true` | | CPU, memory, GPU use and supported GPU sensors are sampled while the run is alive. | No `metrics/system.jsonl`. No sampler runs, under `tt run` or in the script. The run has no telemetry peaks (memory, temperature or power). |
| `telemetry_interval` | number | `2.0` | 0.2 to 3600 | Seconds between samples. `tt.init(telemetry_interval=...)` overrides it. | |
| `step_timing` | true or false | `true` | | Step time is split into data loading, transfer and compute. | No `metrics/timing.jsonl`. `run.timed()` only iterates, and `run.phase()` does nothing. |
| `timing_every` | whole number | `50` | 1 to 1,000,000 | Every Nth step is timed in full. `tt.init(timing_every=...)` overrides it. | |
| `stdout` | true or false | `true` | | `tt run` keeps the script's output. | No `stdout.log` and no `stderr.log`. The output is still shown in the terminal. A run that fails has no tail of its error output in the failure record, and an out-of-memory message in the output is not recognised. |
| `git_patch` | true or false | `true` | | Uncommitted changes are saved as a patch. | No `artifacts/dirty.patch`. The commit, the branch, whether the tree was dirty, the number of changed files and the hash of the changes are still recorded. |
| `dataset_fingerprint` | `stat` or `content` | `stat` | | `stat` hashes names, sizes and modification times. `content` hashes every file's bytes. `run.dataset(..., method=...)` overrides it. | |
| `packages` | true or false | `true` | | The installed packages are listed with their versions. | No package names or versions in `provenance.json`. A hash of the list and the environment fingerprint are still recorded, so two runs can still be told apart by environment. |
| `env_vars` | true or false | `true` | | The environment variables on the [allow-list](privacy.md) are recorded. | No environment variable is recorded anywhere in the run. |
| `host_details` | true or false | `true` | | What identifies the machine and the user is recorded, in places that `tt export` leaves out. | No `local` block in `provenance.json`: no host name, user name, working directory, git root, interpreter or environment path, and no paths of the settings files. No host name in `status.json`. `launch.json` has no working directory, and only the kind and name of the environment. In the recorded command line (`shareable_argv`), any standalone argument that is an absolute path (such as a script path or the argument after a space-separated flag like `--config /abs/path.toml`) is cut to its last component, and any `name=value` or `--flag=value` argument whose value after `=` is an absolute path has that value cut to its last component while keeping `name=`. Process ids are still recorded. |

Three things to know before turning switches off:

- **A file that came with a project can turn a switch off, never back on.** A `tt.toml` you cloned, or a `tt.local.toml` that is committed or not approved, may switch recording off. It cannot switch on what your own settings turned off: that line is ignored, with a warning. Your global file and an approved `tt.local.toml` are your own and can set a switch either way.
- **`host_details = false` takes away what `tt resume` needs.** The record then has no working directory and no environment path, and paths in the command are cut to their last part, so `tt resume` refuses such a run and says why. Continue it by starting the script yourself, in the same directory and environment, with `TT_RESUME_FROM=<run>` set. `tt analyze` runs in the current environment, or in the one given with `--env` or `--backend`.
- **`host_details = false` also cuts paths you typed or printed.** In `config.json`, an absolute path in a config value is cut to its last component (`"/data/mnist"` is stored as `"mnist"`), while in the recorded command line `data=/data/mnist` is stored as `data=mnist` and a standalone path argument is cut to its last component. Absolute paths in the message of the error that ended the run and in the captured output files are also cut to their last component. Your terminal still shows the output as the script wrote it.
- **The queue.** The file of a waiting job holds the working directory and the command, because the queue has to run them. Once the job has run they are cut down in the same way. The lock file of a running queue worker holds the host name.

### `[checkpoints]`

Which checkpoints (saved model states) a run keeps while it trains.

| Setting | Type | Default | Limits | What it does |
|---|---|---|---|---|
| `keep_last` | whole number | `3` | 0 to 1,000,000 | The newest checkpoints kept. `0` keeps every checkpoint. |
| `best_metric` | text | `""` | | The metric that decides which checkpoint is best, such as `val/loss`. When it is set, the best checkpoint is kept as well as the newest ones. |
| `mode` | `min` or `max` | `min` | | Whether a lower or a higher value of the metric is better. |
| `keep_every` | whole number | `0` | 0 to 1,000,000 | Also keep every Nth checkpoint saved, counted from the first. `10` with a checkpoint each epoch keeps epochs 10, 20, 30 and so on. `0` keeps none for this reason. |
| `keep_improved` | true or false | `false` | | Also keep each checkpoint that was the best so far when it was saved. It needs `best_metric`. |

A script can override these with `run.checkpoints.configure(...)`. The Trainer sets `best_metric` and `mode` from its own `monitor` and `mode` arguments.

A checkpoint is kept when any of the rules keeps it. Some common choices:

| To keep | Set |
|---|---|
| the newest three and the best (the default, with a metric named) | `keep_last = 3`, `best_metric = "val/loss"` |
| only the checkpoints that improved, and the newest one to resume from | `keep_last = 1`, `keep_improved = true`, `best_metric = "val/loss"` |
| every tenth epoch as a history, and the newest to resume from | `keep_last = 1`, `keep_every = 10` |
| everything | `keep_last = 0` |

The newest checkpoint is always kept unless `keep_last = 0` keeps them all, because `tt resume` continues from it. `tt gc` leaves the checkpoints kept by `keep_every` and `keep_improved` alone. `tt storage <run> --saves N` works out what a policy would take on disk before a long run starts ([commands.md](commands.md#how-much-a-run-takes-and-how-much-it-would)).

Which save was the Nth, and which improved, is counted over the whole run, a resumed one included. A setting changed half-way applies from the next save and does not bring back what was already deleted.

### `[analysis]`

Defaults for `tt analyze`. They are read for the directory that holds the spec file. `--option KEY=VALUE` overrides them.

Use `--option ANALYSIS.KEY=VALUE` to override a value for just one analysis, such as
`--option ablation.mode=mean --option sparse_autoencoder.mode=topk`.
This also separates limits with different meanings, such as `top_examples.top_k=20`
and `sparse_autoencoder.top_k=3`. A scoped option takes precedence over a shared one.
For `--checkpoint best`, use `--option checkpoint_metric=val/acc --option checkpoint_mode=max`.
The older shared `metric` and `mode=min|max` spellings still select checkpoints.

| Setting | Type | Default | Limits | What it does |
|---|---|---|---|---|
| `max_batches` | whole number | `4` | 1 to 10,000 | The most batches of data an analysis reads. |
| `points` | whole number | `21` | 3 to 201 | Points along each axis of a loss-landscape plot (`landscape_1d`, `landscape_2d`, `interpolation`, `trajectory`). |
| `colormap` | one of `viridis`, `magma`, `inferno`, `plasma`, `cividis`, `greys` | `viridis` | | Colours baked into attribution overlay images. Unknown names passed through analysis options fall back to viridis with a note. The dashboard's own heat maps follow `ui.colors.sequential`. |

### `[gc]`

Machine settings. Defaults for [`tt gc`](#tt-gc). Each has a flag on the command line that overrides it.

| Setting | Type | Default | Limits | Flag | What it does |
|---|---|---|---|---|---|
| `older_than_days` | number | `14.0` | 0 to 36,500 | `--older-than` | Runs that ended more recently than this keep all their checkpoints. |
| `keep_last` | whole number | `1` | 0 to 1,000,000 | `--keep-last` | The newest checkpoints kept per run. |
| `keep_best` | true or false | `true` | | `--no-keep-best` | Also keep the best checkpoint. |
| `trash_days` | number | `30.0` | 0 to 36,500 | `--trash-days` | Runs removed with `tt rm` are deleted for good after this long. Until then `tt restore` brings one back. |

The two `keep_last` settings read differently at zero. `[checkpoints] keep_last = 0` keeps every checkpoint while a run trains. `[gc] keep_last = 0` keeps no checkpoint for being new.

### `[energy]`

Machine settings. Defaults for [`tt energy`](energy.md). The flags below override settings for one call. Live prices are opt-in; see [A live price](energy.md#a-live-price).

| Setting | Type | Default | Limits | Flag | What it does |
|---|---|---|---|---|---|
| `region` | text | `""` | catalogue code | `--region` | Choose once with `tt region set CODE`. |
| `live` | boolean | `false` | | `tt energy --live / --no-live`, `tt grid --live` | Use the region’s opt-in live generation mix and intensity, with yearly fallback and comparison. |
| `other_watts` | number | not set | 0 to 1,000,000 | `--other-watts` | Your own constant estimate in watts for the rest of the machine (CPU, memory, fans, disks, losses). Multiplied by the covered time and labelled as entered, not measured. |
| `price_per_kwh` | number | not set | 0 to 1,000,000 | `--price` | Entered electricity tariff per kWh; fallback when a configured source has no day price. `--price` overrides the source for this call. |
| `use` | text | `"personal"` | `personal`, `enterprise` | | Enterprise installations cannot use services recorded as personal-only; Energinet instead requires an effective mirror for enterprise use (supplied by default for DK1 and DK2). Never read from shared `tt.toml`. |
| `mirror` | text | `"https://raw.githubusercontent.com/waramos/reapoch-energy-data/main"` | HTTP(S) base URL or empty string | | Default applies only to `energinet:DK1` and `energinet:DK2`; an explicit URL applies to every source, and an empty string disables it. Machine setting, ignored in shared `tt.toml`; existing price lookup, cache and offline gates apply. See [energy.md](energy.md#an-optional-static-mirror). |
| `price_source` | text | `""` | `provider:zone` | `tt price --source`, to look only | A published price to use for cost, fetched once a day: `energy-charts:ZONE`, `energinet:AREA`, `octopus-agile:PRODUCT:REGION`, `caiso:NODE` or `nyiso:ZONE`. Empty uses a region's price zone if present, otherwise nothing is fetched. [energy.md](energy.md#a-live-price) |
| `price_adder_per_kwh` | number | not set | 0 to 1,000,000 | | What you add to each kWh of a fetched price for delivery, fees and taxes, in that price's currency. Not added to `price_per_kwh`. |
| `currency` | text | `""` | | `--currency` | Currency label for entered prices, such as `GBP`, `EUR` or `USD`; fetched prices supply their own currency. |
| `country` | text | `""` | | `--country` | ISO 3166 alpha-3 country code (any case) or exact English area name from the bundled carbon table, or `WLD` for the world average. |
| `g_co2e_per_kwh` | number | not set | 0 to 10,000 | `--intensity` | Hand-entered grid carbon intensity in g CO2e/kWh. Wins over `country` when both are set in configuration. |


`energy.region` is a machine text setting, default empty: choose a catalogue code
with `tt region set CODE`. It supplies the country's carbon factor and the zone's
price source unless an explicit source is set. Entered intensity wins; region
wins over `energy.country`. Unknown configured regions are reported without
stopping energy accounts. `energy.live` is a machine boolean, default false,
using the region’s live mix only when enabled; yearly figures fill missing intervals.
See [energy.md](energy.md#a-region).

### `[ui]`

How the dashboard looks. These are portable, and they are the only settings the dashboard's Settings page can change. One other setting can be written from the dashboard, and only when it was started with `tt serve --allow-actions`: a job that creates an environment can make it the environment of a built-in backend, in the global file (see [environments.md](environments.md#from-the-dashboard)).

| Setting | Type | Default | Limits | What it does |
|---|---|---|---|---|
| `theme` | `system`, `light`, `dark` or `custom` | `system` | | `system` follows the operating system. `dark` is near-black, grays and off-white with one red accent; the red never marks how a run went. `custom` uses `[ui.custom_theme]`. |
| `accent` | colour, or `""` | `""` | | A colour for one project. It marks the project's name and tints the page when that project is in view. |
| `density` | `comfortable` or `compact` | `comfortable` | | `compact` reduces padding and row height. |

`[ui.custom_theme]`, used when `theme = "custom"`. Each is a colour.

| Setting | Default |
|---|---|
| `background` | `#101418` |
| `panel` | `#1a1e24` |
| `text` | `#e4e8ee` |
| `muted` | `#9aa5b3` |
| `border` | `#303742` |
| `accent` | `#6cb6ff` |

`[ui.colors]`, the colours of data.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `series` | `okabe-ito`, `tableau`, `tol-bright`, `tol-muted`, `mono`, or a list of 2 to 12 colours | `okabe-ito` | Lines, bars and classes. |
| `sequential` | `viridis`, `magma`, `inferno`, `plasma`, `cividis` or `greys` | `viridis` | Heat maps of a quantity that runs from low to high, such as a loss surface. |
| `diverging` | `blue-orange`, `blue-red` or `purple-green` | `blue-orange` | Quantities with a sign, such as token attribution. |

`[ui.views]`. Each is true or false and defaults to `true`. A view that is turned off is hidden and makes no request to the server.

| Settings | What they show |
|---|---|
| `metrics`, `system`, `step_time`, `analysis`, `logs`, `config`, `provenance`, `lineage`, `files`, `events` | Tabs of the run page |
| `queue`, `models`, `hardware`, `environments` | Pages in the top bar |

`[ui.charts]`

| Setting | Type | Default | Limits | What it does |
|---|---|---|---|---|
| `max_points` | whole number | `2000` | 100 to 20,000 | Points requested per series. Longer series are reduced on the server. |
| `live` | true or false | `true` | | Charts and tables update while a run trains. When `false` the dashboard opens no event stream and shows a Refresh button. |
| `smoothing` | number | `0.0` | 0 to 0.98 | The smoothing a chart starts with. |
| `height` | whole number | `220` | 120 to 600 | Chart height in pixels. |

## The dashboard's Settings page

The dashboard has a Settings page, in the top bar and at `#/settings`.

**What it can change.** Appearance only, which is the `[ui]` table: theme, density, the project accent, a custom theme, the colours of plots, chart defaults, and which tabs and pages are shown. A scope selector at the top chooses between all projects and one project. In a project scope each control says whether its value is inherited or overridden, and can be reset. Each section is saved on its own.

The page refuses to save a custom theme whose text has a contrast below 3:1 against the background or the panel. Two presets set the views, and are saved as soon as they are clicked. Lightweight turns off the system, step time, analysis, lineage and events tabs, the hardware page and live updates, and lowers `max_points` to 500. Everything on turns every view and live updates on, and sets `max_points` to 2000.

**What it cannot change.** Anything else. The fourth section, Recording and storage, is read-only. It shows the `[capture]`, `[checkpoints]` and `[gc]` settings in effect, which layers exist, whether there are warnings, and the free space in the store. Those settings decide what is written to disk and which programs run, so they are changed with `tt config set` or by editing a file, never from a browser. The section describes the directory `tt serve` was started in. It shows only that warnings exist, not their text; `tt config validate` prints them. The best metric is shown without its group, so `val/loss` appears as `loss`.

**Where it is stored.** In `ui.json` in the config directory, and nowhere else. The server never writes a TOML file. The file holds one partial `[ui]` table for all projects and one per project. Every value is checked when it is saved and again each time the file is read, and anything unacceptable is dropped. The browser also remembers the selected project, the chosen columns of the run table and the last theme in its own local storage.

**The order for a project.** The dashboard is usually not started inside a project directory, so each run start copies the project's `[ui]` table, from `tt.toml` and `tt.local.toml`, to `projects/<name>.json` in the store. Nothing else from those files is copied. A project's appearance therefore reaches the dashboard with its first run after a change. The name must start with a letter or digit and hold at most 64 letters, digits, spaces, `.`, `_` or `-`.

Appearance settings are combined in this order, later wins:

1. The defaults.
2. `[ui]` in the global `config.toml`.
3. What the Settings page saved for all projects.
4. The `[ui]` table the project registered, when a project is in view.
5. What the Settings page saved for that project.

The two endpoints behind the page are described in [api.md](api.md#settings).

## `tt config`

| Action | What it does |
|---|---|
| `tt config show [--origin] [--json]` | Prints every setting in effect, one `key = value` line each, then any warnings. `--origin` adds the layer each value came from. `--json` prints the settings as JSON; with both flags the JSON also holds the layer of each value and the warnings. |
| `tt config path` | Prints each settings file, whether it exists, and for `tt.local.toml` whether git tracks it and whether the project is approved. Then the store and the layer that chose it, the config directory and the project directory. |
| `tt config get KEY` | Prints one setting, or one table such as `capture`, as JSON. |
| `tt config set KEY VALUE [--global \| --project \| --local]` | Writes one setting and prints the file it wrote. The value is checked first, and nothing is written if it is not acceptable. Comments and other lines of the file are kept. |
| `tt config unset KEY [--global \| --project \| --local]` | Removes one setting from a file. |
| `tt config init [--global \| --project \| --local]` | Writes a commented starter file. An existing file is kept as it is. |
| `tt config validate` | Prints every problem and exits with 1 if there is one. See [Getting started](#getting-started). |
| `tt config trust` | Approves the project directory, so that its `tt.local.toml` may set machine settings. |
| `tt config untrust` | Withdraws that approval. |

Details:

- **Which file.** Without a flag, `set` and `unset` choose `tt.local.toml` for a machine setting and `tt.toml` for any other, inside a project. `init` chooses `tt.toml`. Outside a project all three choose the global file.
- **Values.** `VALUE` is read as JSON where it is JSON, so `true`, `5`, `0.5` and `["rocm", "cpu"]` mean what they say. Anything else is text. A key is written with dots: `capture.telemetry`, `ui.colors.series`, `datasets.mnist`, `backends.environments.rocm`.
- **Refusals.** `set` refuses to write a machine setting to `tt.toml`. It refuses to write one to a `tt.local.toml` that git tracks, or that already exists in a project that is not approved. `init --local` refuses when git tracks `tt.local.toml`.
- **Quiet successes.** `unset` prints the file and exits with 0 even when the setting was not in it. `trust` and `untrust` print the same message whether or not anything changed.
- **Printed paths.** `show`, `path`, `get`, `set`, `unset` and `init` write the home directory as `~`.

## `tt gc`

Checkpoints are what fills a disk. `tt gc` frees space in the store.

```
tt gc [--apply] [--older-than DAYS] [--keep-last N] [--no-keep-best]
      [--trash-days DAYS] [--project NAME] [--json]
```

**It is a dry run without `--apply`.** It reports what it would remove and how much space that frees, and deletes nothing. The report has this shape:

```
> tt gc
Checkpoints of runs that ended more than 14 days ago, keeping the newest 1, the best, any that another run started from. Removed runs that have been in the trash for more than 30 days.

project     runs  checkpoints        size
mnist-vae      2            8      1.2 GB

Would remove: 8 checkpoint(s) from 2 run(s)
Would free: 1.2 GB

Kept:
  2 checkpoint(s): best of their run
  2 checkpoint(s): newest of their run
Left alone: 3 run(s) that ended too recently; 1 run(s) that have not ended.

This was a dry run: nothing has been deleted. Run it again with --apply to delete.
```

**What it keeps.** It looks only at runs that are over: finished, failed, stopped, or stale (a run whose process died). Of those, a run that last wrote anything less than `older_than_days` ago keeps all its checkpoints. For each older run it keeps:

- the newest `keep_last` checkpoints;
- the best one, unless `--no-keep-best` is given. To find which metric and mode define the best checkpoint, `tt gc` checks three places in order: first, the last `policy` record in `checkpoints/manifest.jsonl` (written whenever a checkpoint is saved, including after `run.checkpoints.configure(...)` or through the Trainer), if that record sets a non-empty `best_metric`; second, `settings.checkpoints` (`best_metric` and `mode`) in `provenance.json`, which holds what the settings files said when the run started; third, `val/loss` with mode `min` (lower being better), when at least one present checkpoint carries `val/loss` in its recorded metrics;
- every checkpoint that another run declared as its starting point, so that no lineage is left pointing at a file that is gone;
- every checkpoint without a recorded hash, because nothing shows whether another run started from it.

Registered models are copies outside the run and are never touched.

**What it removes.**

- The other checkpoints of those older runs.
- Temporary files (`*.tmp`) more than a day old inside a run that is over. A crash leaves these behind.
- Runs in the trash, where `tt rm` puts them, once they have been there longer than `trash_days`. With `--project NAME` the trash is left alone, because it holds runs of every project.

**Safety rules.**

- A run that has not ended is never touched.
- With `--apply`, every file is checked again just before it is deleted. A run that became active in the meantime is skipped.
- Nothing is deleted through a symbolic link or a junction, and nothing outside the store. A run directory must be a real directory inside the store's `runs` directory. An entry of the trash must be a real directory directly inside the trash.
- A name that would lead outside its directory is skipped.
- Whatever is skipped is listed with the reason.
- Each run keeps a record of what was removed from it: a line per file in its checkpoint manifest, and one `gc` event with the files and the bytes.
- `[gc]` is a machine setting, so a project that arrived from elsewhere cannot make `tt gc` delete more.

`--json` prints the same report as JSON. It holds names relative to the store, never a full path. Deleting cannot be undone, so read the dry run first.

## What a run records about its settings

`provenance.json` has a `settings` block with the settings that shaped the record:

```json
"settings": {
  "capture": {"telemetry": true, "telemetry_interval": 2.0, "step_timing": true, "timing_every": 50,
              "stdout": true, "git_patch": true, "dataset_fingerprint": "stat",
              "packages": true, "env_vars": true, "host_details": true},
  "checkpoints": {"keep_last": 2, "best_metric": "val/loss", "mode": "min"},
  "run": {"config": "", "require_question": false, "require_prediction": false, "strict_device": false},
  "layers": ["global", "project"]
}
```

- `capture` holds the values the run used, including a `timing_every` or `telemetry_interval` given to `tt.init()`.
- `checkpoints` in `provenance.json` holds what the settings files said when the run started; a later `run.checkpoints.configure(...)` in the script is not written back to `provenance.json`, but is written as a `policy` record in `checkpoints/manifest.jsonl` when a checkpoint is saved. `tt gc` reads the latest `policy` record in `checkpoints/manifest.jsonl` first, then falls back to this `settings.checkpoints` table in `provenance.json`, and then to `val/loss` (`min`) if any checkpoint carries it.
- `run.config` is the name of the file, without its directory.
- `layers` names the files that contributed at least one setting. It never holds a path.

The block holds no path, so it is part of an exported bundle. The paths of the settings files are recorded separately, in the `local` block of `provenance.json`, and only when `capture.host_details` is on. `tt export`, the dashboard and `tt show --json` leave that block out.

Machine settings, `[ui]`, `[analysis]` and `[backends] preference` are not recorded in the run. The project's `[ui]` table goes to `projects/<name>.json` in the store, as described under [the Settings page](#the-dashboards-settings-page).
