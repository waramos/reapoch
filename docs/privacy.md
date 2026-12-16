# Security and privacy

The tracker itself makes no network calls, with two exceptions that are off until you turn them on: a published electricity price and a live generation mix, both described below. The dashboard never fetches either: it shows what a command has already put in the cache. Runs are written to the store, which is `~/.training-tracker` (the folder keeps its earlier name) unless the `store` setting or `TT_HOME` names another directory (`tt home` prints it), and run data leaves it only when you export, report or copy it. A store still describes the machine it was made on. This page says what is recorded and what leaves when you share a run.

**A published electricity price, if you name a source.** Nothing is fetched unless `energy.price_source` is set, a chosen `energy.region` supplies a price zone for an energy account, or `tt price --source` is given for one call. A fetch requests dates and, where required, the chosen zone or tariff from the provider. NYISO uses two local-day files for a UTC day and matches the zone locally; the zone is not sent. The provider sees the machine's IP address, as with any request, and a neutral client name (`energy-price-client/1.0`). Nothing about a run goes with it: no name, metric, hardware or energy figure. The tool never works out where the machine is; the zone is what you typed. A day is fetched once and kept in the store ([energy.md](energy.md#a-live-price) says when it is asked for again). To turn it off, clear explicit price sources and any chosen price-zone region (including a run's recorded region); `TT_OFFLINE=1` stops every request and keeps using what is cached.

For `energinet:DK1` and `energinet:DK2`, a due price fetch uses the default
mirror at `raw.githubusercontent.com/waramos/reapoch-energy-data/main`.
The host sees the provider, zone and date in the public file path and the
requesting IP address, with no run data. Existing price-source, cache, retry,
offline and cache-only gates apply; SDK initialisation makes no request.
`energy.live` controls generation separately and does not enable price lookups.
An explicitly configured `energy.mirror` is tried for every source; an empty
string disables the default. See [energy.md](energy.md#an-optional-static-mirror).


**A live generation mix, if you enable it.** `energy.live=true`, `tt energy --live`
or `tt grid --live` permits requests to the selected region’s NESO, Energy-Charts,
CAISO or NYISO source. The requests send dates and a region identifier (NESO) or
country code (Energy-Charts); CAISO and NYISO request whole-area daily files,
without a smaller zone. The provider sees the requesting IP address and the same
neutral client name as prices. No run name, metrics, hardware, energy, store path
or snapshot is sent. The region is what you typed; there is no location lookup.
Fetched days stay locally in `cache/grid/` under the same retry rules as prices.
Turn off `energy.live` to use yearly figures; `TT_OFFLINE=1` prevents all requests
and permits cached intervals. SDK initialisation only reads the cache.


**What the PyTorch build you train with does is its own.** "Makes no network calls" describes the tracker. The training environment holds other people's software, and one build that `tt env create` can install says it reports home: `torch-directml`'s own notice on PyPI says it collects "the GPU device info and operators that fall back to CPU" and may send them to Microsoft (read on 2026-11-16; no way to turn it off is given there). [environments.md](environments.md#what-these-builds-bring-with-them) lists what each build brings.

**What a run records about you and the machine.** Optional `grid.json` keeps the region or country you entered, its source plan and the relevant energy settings at run creation; this record is included when sharing a run. No location is inferred. `provenance.json` has a `local` block: host name, user name, working directory, git root, the interpreter and environment paths, the paths of the settings files, and the recorded environment variables that hold a path (`VIRTUAL_ENV`, `TT_HOME` and `TT_RUN_DIR` whenever set). `status.json` has the host name and process ids. `launch.json`, and the file of a queued job, have the working directory and the path of the environment `tt run` chose. So has the record of a search with cuts (`sweeps/` in the store) for as long as the search can still go on; when it is over the directory is dropped and the command is stored with credential values replaced. Outside those, a run keeps its command line, the git commit and the uncommitted diff (`artifacts/dirty.patch`), the list of installed packages, a hardware description, and the script's output. Environment variables are recorded from a short allow-list only: `PIXI_ENVIRONMENT_NAME`, `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `VIRTUAL_ENV`, and names starting with `PYTORCH_` or `TT_`.

`tt show`, `tt doctor` and `tt config` write the home directory as `~`, because their output gets pasted into bug reports. `tt show --json` also leaves the `local` block out unless `--local` is given.

**What you can switch off.** The `[capture]` settings leave parts of that record out of every new run: `host_details` (the `local` block, the host name, the working directory, and absolute paths in the recorded command), `env_vars`, `packages` (the names and versions; a hash of the list stays), `git_patch` (the uncommitted diff), `stdout` (the two log files) and `telemetry`. [configuration.md](configuration.md#capture) says exactly what each one leaves out, and what stops working without it. These settings can come from a project's `tt.toml` as well as from your own files, and the later file wins in either direction. `tt config show --origin` shows what is in effect where you are, and which file decided it.

**What `tt export` leaves out.** A bundle is made to be handed to someone else. By default it holds no checkpoints, learned analysis dictionaries or recorded activations (`artifacts/activations/`), no `stdout.log` or `stderr.log` and no uncommitted diff. The names and versions of installed packages are left out too, because a package name can be private: the bundle holds their number. The `local` block, host name, process ids, working directory and environment variables that hold a path are dropped. Standalone absolute paths and path values after `=` in the recorded command are cut to their last component, and a credential value still in it becomes `<redacted>`. Then this machine's user name, host name, home directory and store path are replaced by `<redacted>` in every text file. `--checkpoints` adds checkpoints, learned dictionaries and recorded activations, which can retain training information. `--include-logs`, `--include-patch` and `--include-packages` add those items back. `--keep-local` turns the rewriting off; it does not add the package list. Config values, metrics, events and other artifacts are exported as they were recorded, and binary files are not searched, so read a bundle before you publish it. `tt export --help` has the full list.

Reports and log-entry drafts do not contain the `local` block, but they print the command line, events and failure messages as recorded. Read those before you publish them too.

**Credentials.** Pass tokens and passwords to a training script through environment variables, not on the command line or in the config. If one is given there anyway, it is replaced by `<redacted>` before anything is written to disk. This covers config values and command-line arguments whose name looks like a credential (`api_key=...`, `--token ...`, `password`, everything under a `[secrets]` or `[auth]` table) and values shaped like one (a URL with a password in it, the token formats of common providers, a private key). The script still receives the real value. `tt run` also removes a credential given on its command line from the output it captures, if it is at least 8 characters long.

This is pattern matching, and it errs in both directions. It cannot see inside one quoted argument (`bash -c "..."`) or recognise a secret under an ordinary name. A word like `token` or `tokens` is hidden only when it has no measurement word beside it, no vocabulary word just before it and only value-like words after it: `pad_token_id`, `token_dropout`, `pad_token` and `max_tokens` are kept, while `hf_token`, `hub_token` and `token_value` are recorded as `<redacted>`. Under the plural `tokens` a number is a count and is kept (`batch_tokens = 3072`, on the command line too), unless the name also says whose they are (`api_tokens`, `access_tokens`); text under the same name is hidden. An unusual setting whose name contains `session` without a measurement word is still hidden. `tt resume` refuses a run whose command held a credential, because the record no longer contains it.

**Settings that arrive with a project.** A committed `tt.toml` cannot set machine settings (`store`, `[backends.environments]`, `[datasets]`, `[remotes]`, `projects.roots`, `[gc]`): those are ignored with a warning. `tt.local.toml` can set them only when git does not track it and you have approved the project directory (`tt config trust`), and the search never climbs above the git root: see [configuration.md](configuration.md#machine-settings-and-approval).

**The dashboard.** `tt serve` binds to `127.0.0.1` and has no authentication: anything that can reach the port can read runs and stop them. `--host` binds another address and prints a warning; use it only on a network you trust. To keep other web sites out, the server refuses requests addressed to a host name that is not the local machine, requests a browser marks as coming from another site, and request bodies that are not JSON. It sends no header that would let another origin read a response, and its responses leave out the machine details listed above. The Settings page can change the dashboard's appearance and nothing else: what a run records, where runs are stored and which programs are started cannot be changed from a browser. [api.md](api.md) describes every check.

**Actions from the dashboard are off by default.** `tt serve --allow-actions` (CLI flag only, refused with non-loopback `--host`) lets the Environments page create or check environments and cancel that job. The dashboard still has no password and its request checks stop browsers, not local programs, so any program on the machine that reaches the loopback port could start a package-manager job as you; use `--allow-actions` only where you trust every account and program on the machine. Even then, requests are limited to `PATH` tools found at start-up, store or `projects.roots` directories, one 30-minute job at a time, and writing at most a built-in backend entry to the global settings file: see [environments.md](environments.md#from-the-dashboard). The same flag lets the Energy page write `energy.region` and `energy.live` to the global settings file (`PUT /api/settings/energy`). The write itself fetches nothing. Afterwards a region with a price zone makes `tt energy`, `tt price` and `tt compare` ask the price providers listed above, with `energy.live` on or off, and `energy.live` makes `tt energy` and `tt grid` ask for the live generation mix.

**Imported runs are untrusted.** `tt import` checks every name in a bundle before it writes anything, and refuses a bundle that could put a file outside the run directory. The run is tagged `imported`, and nothing it recorded is executed: `tt resume` refuses it, and `tt analyze` and `tt repro` ignore the environment and directory it names. The dashboard serves every artifact as an inert file. PNG, JPEG, GIF and WebP images and common audio types are shown; everything else, including HTML and SVG, is a download.

**Checkpoints and analysis specs run code.** A checkpoint file holds pickled data, and unpickling can run whatever the file's author put in it. `training_tracker.torch.load_checkpoint` loads weights only by default, which cannot run code, and refuses a file that needs more. Pass `weights_only=False` only for a file you created yourself. `tt analyze` loads checkpoints the same safe way, but `--spec FILE.py` is a Python file that it runs: read a spec that came from someone else before you use it.

**File permissions.** On Linux and macOS, every directory the tracker creates in the store is readable by its owner only (mode 0700), and that includes the directories `tt pull` makes for a pulled run. Directories that already exist keep their permissions. The files inside get the permissions your umask gives (0644 under the usual 022): it is the directories that keep other accounts out. On Windows a new directory gets the permissions of its parent folder.

**Reporting a security problem.** [SECURITY.md](../SECURITY.md) says how to report one privately. Please do not describe a vulnerability in a public issue.

## Before you push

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
