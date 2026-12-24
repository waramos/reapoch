# Dashboard API

The server started by `tt serve` listens on `http://127.0.0.1:8765` by default. Everything is JSON, except artifacts and the dashboard's own files. There is no authentication. What the server does instead is described under [Security](#security) and [Privacy](#privacy).

Non-finite numbers are never sent. A NaN or infinite value appears as `null`.

Times are Unix seconds (floats). Durations are seconds.

## Security

The server is meant for one person on one machine. Anything that can send it a request can read runs and stop them, so it refuses the requests a web page on another site could make a browser send.

### Requests that are refused

| Check | Applies to | Response |
|---|---|---|
| The `Host` header must be a loopback name (`127.0.0.1`, `localhost`, `[::1]`). This stops DNS rebinding. It is switched off when `tt serve --host` binds another address. | every request | 403 |
| `Sec-Fetch-Site`, if sent, must be `same-origin` or `none`. | every request under `/api/`, and every `POST`, `PUT`, `PATCH` and `DELETE` | 403 |
| `Origin`, if sent, must name a loopback host. If there is no `Origin`, the same is required of `Referer`. When the server is bound to another address, the origin must instead equal the `Host` header. | `POST`, `PUT`, `PATCH`, `DELETE` | 403 |
| A request with a body must have `Content-Type: application/json`. | `POST`, `PUT`, `PATCH`, `DELETE` | 415 |

A browser adds `Origin` and `Sec-Fetch-Site` itself; a page cannot set them. Clients that are not browsers, such as `curl` or a script, send none of these headers and are accepted. The dashboard is accepted because it is served from the same origin, and so is the development server on `http://localhost:5173`.

Reading is restricted as well as writing because `GET /api/runs/{id}/verify` hashes files and `GET /api/runs/{id}/repro` runs `git`. A link from another site to the dashboard itself (`/`) works; a link from another site to a path under `/api/` is refused.

The server sends no `Access-Control-Allow-Origin` header, so a page on another origin can never read a response.

### Actions

By default no request can make the server start a program. `tt serve --allow-actions` lets the dashboard create environments and start their interpreters: it turns on `POST /api/envs/jobs`, `POST /api/envs/jobs/{id}/cancel` and `POST /api/envs/check`. The flag also allows `PUT /api/settings/energy` (below), which starts no program but writes `energy.region` and `energy.live` to the global settings file. Without the flag the three `/api/envs` requests answer 403 with `{"detail": "actions are off: start the dashboard with tt serve --allow-actions"}`, and everything else under `/api/envs` still answers, so the page can show the plan and the command to copy.

- The flag exists on the command line only. No settings file and no environment variable turns it on, so nothing that arrives with a project can.
- It is refused together with a `--host` that is not a loopback address: `tt serve` then prints why and exits with status 2.
- `tt serve` prints one line at start when actions are on. `GET /api/settings` and `GET /api/envs/tools` both say whether they are, in `actions`.
- The checks in the table above apply to these routes like to any other. They stop web pages, not programs. There is no authentication, so with actions on any program on this machine that can reach the port, under any account, can start a job, and a job installs packages, which is running code as the account that started `tt serve`. Turn actions on only where you trust every account and program on the machine: see [environments.md](environments.md#from-the-dashboard).

What a request can and cannot name with actions on is described under [Environments](#environments).

### Response headers

Every response, including errors, carries:

```
X-Content-Type-Options: nosniff
X-Frame-Options: DENY
Referrer-Policy: no-referrer
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Resource-Policy: same-origin
```

Every response except an artifact also carries this policy, under which the dashboard loads scripts, styles, images and data only from the server itself:

```
Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'
```

FastAPI's interactive pages (`/docs`, `/redoc`) are not served: they load scripts from a public CDN. The schema is at `/openapi.json`.

### Artifacts

Artifacts are untrusted. A run can be imported from a bundle made by someone else, and an HTML or SVG file opened from the dashboard's origin could otherwise call this API. Every artifact response carries:

```
X-Content-Type-Options: nosniff
Content-Security-Policy: default-src 'none'; sandbox
```

| Extension | `Content-Type` | `Content-Disposition` |
|---|---|---|
| `.png` | `image/png` | `inline` |
| `.jpg`, `.jpeg` | `image/jpeg` | `inline` |
| `.gif` | `image/gif` | `inline` |
| `.webp` | `image/webp` | `inline` |
| `.wav` | `audio/wav` | `inline` |
| `.flac` | `audio/flac` | `inline` |
| `.mp3` | `audio/mpeg` | `inline` |
| `.ogg` | `audio/ogg` | `inline` |
| anything else, including `.svg`, `.html`, `.js`, `.json` and files with no extension | `application/octet-stream` | `attachment` |

The type comes from the extension alone, never from the file's content. An `<img>` or `<audio>` element in the dashboard can show the inline types. Everything else is a download: an SVG artifact cannot be shown in an `<img>` element.

## Privacy

Responses are what people screenshot and paste into issues, so they leave out what identifies the machine. Only the responses are affected: the files in the run directory are not changed.

The rules for single fields are the ones `tt export` applies to a bundle. Both use `training_tracker/store/shareable.py`, so a field is treated the same way in a response and in an exported run. Responses and default exports both have `environment.package_count` in place of the package list; an export includes the list only with `--include-packages`. A response keeps `failure.stderr`, the end of the run's error output, and `failure.traceback`, the traceback the SDK recorded, which an export leaves out together with the logs; here it goes through the free-text rules below, like the log itself.

Fields that are never sent:

- `provenance.local` (host, user, working directory, interpreter).
- `host`, `pid` and `supervisor_pid` from `status.json`.
- In `provenance.env_vars`: `TT_HOME`, `TT_RUN_DIR`, `VIRTUAL_ENV`, and any other variable whose value is an absolute path. Such a variable is left out, not shortened.
- Everything but `kind` and `name` in the launcher's choice of environment. That removes `path` and `manifest`, which are the venv directory, the interpreter and the pixi manifest. It applies to `launched_as` in run detail (`provenance.environment`) and in lineage (`inputs.environment`), and to a job's `request.environment`.
- The store path. `GET /api/meta` gives only the name of the store directory.
- The working directory of a queue job, and the process id and host of the queue worker.
- The path of a registered model's file.

These fields are cut down to their final component, so `D:/venvs/example` is sent as `example` and `configs/base.toml` as `base.toml`:

- The environment's `name`, and the `name` in its `launched_as`, in run detail, in lineage and in a comparison.
- `RunRow.environment`, wherever a run row appears.
- `provenance.config_sources.config_file`.

In a command line, each argument that is an absolute path is cut down in the same way. An argument of the form `--option=/absolute/path` keeps its option name. Relative paths are sent as recorded. A path counts as absolute in either style on every system: `D:\data`, `\\server\share`, `/data` and `~/data` all do.

Command lines are `provenance.command.argv`, a job's `request.command`, the `command` of a `relaunch` event and the `command` of `GET /api/runs/{id}/repro`. They also lose credential values, by the rule that writes `<redacted>` into `config.json`: `api_key=VALUE` is sent as `api_key=<redacted>`, `--token=VALUE` as `--token=<redacted>`, the argument after `--token` as `<redacted>`, and so is any argument that has the shape of a credential whatever it is called. The same rule is applied to the `params` of a job's `sweep`. The queue file of a waiting job keeps the real command and values, because the worker has to run them.

Free text cannot be listed field by field: log tails, failure messages and their `stderr`, config values, notes, event fields. In every string of every JSON response and every event-stream message:

- the store directory is replaced by `<store>`;
- the home directory of the user running the server is replaced by `~`;
- anything of the form `C:\Users\NAME`, `/home/NAME` or `/Users/NAME` is replaced by `~`, because a run can come from another machine.

Either path separator is recognised, single or doubled, in any letter case, and so are the spellings other tools use for the same directories: a Windows drive below a mount, as Git Bash, WSL and Cygwin write it (`/c/Users/NAME`, `/mnt/c/Users/NAME`, `/cygdrive/c/Users/NAME`), and separators or the colon percent-encoded as in an address (`C:%5CUsers%5CNAME`, `C%3A/Users/NAME`). Other paths in free text, such as a dataset directory in the config or a script's location in a traceback, are sent as recorded. This is a best effort: a script that prints a user name or a host name on its own, outside a path, will still show it in the log.

The environment routes are covered by the same rule, and by nothing more: the argument lists of a plan, an environment's location, the label of a workspace root, the problems of a refused request and every line of a job's log go through it. So `D:/ml/demo` is sent as it is, and an environment in the store is at `<store>/envs/demo`. The log file of a job, in the store, keeps what the package manager printed. Where a tool is installed is never sent: in a step, the first argument is the tool's bare name, such as `uv` or `python`.

Artifacts and their file names are sent as they are.

## Objects

### RunRow

Returned by the run list and embedded in run detail, comparisons and live `run` messages. A value of the wrong type, as a run brought in with `tt import` can hold, is answered as not recorded (`null`, an empty list or object, or left out), and the rest of the run is kept; the other objects below follow the same rule.

| Field | Type | Notes |
|---|---|---|
| `id` | string | `YYYYMMDD-HHMMSS-xxxx`, where `xxxx` is random. Order runs by `created`, not by `id`: an id has a resolution of one second. |
| `name`, `project` | string or null | `null` when the recorded value is not text |
| `group` | string or null | Runs launched together share a group |
| `tags` | string[] | Entries that are not text are left out |
| `note` | string | |
| `archived` | boolean | |
| `created`, `started_at`, `ended_at` | number or null | |
| `duration_s` | number or null | Elapsed seconds while running (when `started_at` is set), or final duration once ended |
| `state` | string | `created`, `running`, `finished`, `failed`, `stopped`, `stale`; `unknown` when `status.json` holds a state that is not text |
| `stop_requested` | string or null | Pending control-file request: `step`, `epoch`, or null. Updated when a request is replaced or cancelled. |
| `exit_code` | number or null | |
| `failure` | object or null | `{type, message, stderr?, traceback?}` |
| `last_step` | number or null | |
| `peaks` | object | Maxima of observed `proc/vram_mb`, `gpu/vram_used_mb`, `proc/rss_mb`, `gpu/torch_peak_mb`, `gpu/temp_c`, `gpu/temp_hotspot_c`, `gpu/temp_mem_c`, `gpu/power_w`; absent keys were not read. A run that used the CPU only has no `gpu/` key here: those readings are the machine's, such as a desktop drawing on the card, and stay in the system series |
| `question`, `prediction`, `baseline` | string or null | |
| `instrumented` | boolean | false if the script never called `tt.init()` |
| `backend` | string or null | `rocm`, `cuda`, `xpu`, `directml`, `mps`, `cpu` |
| `backend_requested` | string or null | Registered request, current session request, or launch request, even if uninstrumented |
| `backend_status` | string | `confirmed`, `reported`, `failed`, `fallback`, `mixed`, or `unverified`; see below |
| `fallback_from` | string or null | Set when the requested backend was unavailable |
| `device_name`, `framework`, `gpu` | string or null | |
| `hardware_fingerprint`, `environment_fingerprint` | string or null | |
| `environment`, `environment_kind` | string or null | `environment` is a name, never a directory |
| `commit` | string or null | |
| `dirty` | boolean or null | |
| `flags` | string[] | Any of `backend_fallback`, `op_cpu_fallback`, `oom`, `nonfinite_metric`, `stop_forced`, `backend_changed`, `onnx_fidelity_failed`, `backend_arch_unsupported`, `hsa_override` |
| `params` | object | Flattened config: `{"optim.lr": 0.001}` |
| `metrics` | object | `{key: {last, last_step, count, min, max, mean}}` |

`confirmed` requires recorded evidence that the FP32 capability probe ran on the selected device: a 64-by-64 linear forward pass with CPU-reference cosine above 0.999, possibly cached for that device, driver and torch build. It does not verify the training workload. `reported` means registered without that evidence (including older records, skipped probes and probe processes that crashed before reporting); `failed` means the probe ran and its FP32 check raised an error or did not match the CPU, as when a torch build has no GPU code for the card; `fallback` means an unavailable request was replaced; `mixed` takes precedence when backend history exists; `unverified` means the current session never registered a device. Display the last state as plain words, for example "backend not verified: the script never reported which device it used (requested: rocm)". `op_cpu_fallback` names **reported fallbacks** read from framework warning text, not proof that no other operators fell back.

### Series

Metric series: `{"step": number[], "t": number[], "value": (number|null)[]}`.
System series: `{"t": number[], "value": number[]}`.

Arrays in one series have equal length. A `null` value is a gap; break the line there. A metric point needs a whole-number step and a finite time, and a system sample a finite time; other records are left out, here and in the event stream.

### Job

`{id, created, state, request: {command, backend, name, group, environment: {kind, name?}, ...}, run_id, run_state, exit_code, started_at, ended_at, sweep: {id, params} | null, note?}`. `state` is `queued`, `running`, `done`, `failed`, `stopped` or `cancelled`. `run_id` is set as soon as the job starts. The job's working directory and the directories of its environment are not sent, and `request.command` and `sweep.params` are treated as described under [Privacy](#privacy). The queue is not part of the event stream; poll it.

### ModelVersion

`{name, version, created, note, file, size, sha256, run_id, run_name, project, step, metrics, selected_by, lineage: {commit, dirty, environment, backend, framework, hardware_fingerprint, gpu, datasets, config}}`. A version whose `step` is not a number is left out of `GET /api/models`.

## Endpoints

| Method and path | Query | Response |
|---|---|---|
| `GET /api/meta` | | `{version, store_name, now, hardware}`. `store_name` is the name of the store directory, not its path. |
| `GET /api/projects` | | `[{project, runs, running, last_created}]`. A run whose `project` is not text, as an imported run's can be, counts under `null`. |
| `GET /api/runs` | `project`, `state`, `q` (substring search), `archived` (bool, default false), `limit` (default 200), `offset` | `{runs: RunRow[], total, metric_keys: string[], param_keys: string[]}`, newest first: ordered by `created`, and by `id` only between runs with the same `created`. A run with no `created` comes last. |
| `GET /api/runs/{id}` | | Run detail, below |
| `GET /api/runs/{id}/metrics` | `keys` (comma-separated; default all), `max_points` (default 2000) | `{series: {key: Series}}` |
| `GET /api/runs/{id}/system` | `max_points` (default 1000) | `{series: {key: Series}, metadata: {key: {label, unit}}}` |
| `GET /api/runs/{id}/timing` | | `{records: TimingRecord[], breakdown: Breakdown}` |
| `GET /api/runs/{id}/logs` | `stream` (`stdout` or `stderr`), `tail` (bytes, default 65536) | `{text, size}` |
| `GET /api/runs/{id}/artifacts/{path}` | | The file, shown inline or sent as a download: see [Artifacts](#artifacts). 404 for a path that is not inside the run's `artifacts/` directory: see [Names in URLs](#names-in-urls). |
| `GET /api/compare` | `runs` (comma-separated ids, at least two) | Comparison, below |
| `POST /api/runs/{id}/stop` | Optional `{kind: "step" \| "epoch"}` or `{cancel: true}` | Empty body or `{}` requests `step`. Returns `{ok: true, stop_requested: "step" \| "epoch"}`. Cancel returns `{ok: true, stop_requested: null, cancelled: boolean}`; `cancelled` says whether a control file was removed, not whether the script had already acted. Kind and cancel are mutually exclusive. |
| `POST /api/runs/{id}/annotations` | JSON body: any of `{tags, add_tags, remove_tags, note, archived}`: each tag field a list of strings, `note` a string, `archived` a boolean | `{tags, note, archived}`. 400 if a field has another type, and nothing is written then. 415 if the body is not sent as `application/json`. |
| `GET /api/runs/{id}/analysis` | | `[{name, kind, title, step, created}]`, oldest first. Entries of the run's analysis manifest whose `name` is not a result name, or whose `kind` is not text, are left out. |
| `GET /api/runs/{id}/analysis/{name}` | | The full analysis record. Its images are artifacts at `analysis/{name}/{key}.png`; entries of `images` that would lead outside `artifacts/` are left out. 404 if `name` is not a result name. |
| `GET /api/runs/{id}/lineage` | | `{run, inputs, parents, outputs, children, ancestry}` |
| `GET /api/runs/{id}/verify` | | `{run_id, files_checked, problems: string[], ok}`. Hashes every file, so it can take a while. |
| `GET /api/runs/{id}/repro` | | `{run_id, command: string[], seed, reproducible, checks: [{name, recorded, current, status, note}]}`; `status` is `same`, `differs` or `unknown` |
| `GET /api/queue` | | `{jobs: Job[], worker: {started} \| null}`, oldest job first. `worker` is null when no worker is running. |
| `POST /api/queue/{id}/cancel` | | The cancelled job. The id must be given in full; unlike `tt queue rm`, a suffix is not accepted. 409 if the job is running or finished, 404 if unknown or not shaped like a job id. |
| `GET /api/models` | | `[{name, versions: ModelVersion[]}]` |
| `GET /api/settings` | `project` (optional) | Settings, below |
| `PUT /api/settings/ui` | JSON body: `{scope, project?, values}` | Saves the dashboard's appearance and returns the settings for that scope: see Settings, below. 400 if anything in the body is not acceptable, and nothing is saved then. 415 if the body is not sent as `application/json`. |
| `GET /api/stream` | | Server-sent events, below |
| `GET /api/envs/tools` | | The tools found, the PyTorch builds, the workspace roots and whether actions are on: see [Environments](#environments) |
| `GET /api/envs` | | `{envs: Env[]}`: the environments the tracker created or the settings name |
| `POST /api/envs/plan` | JSON body: an environment request | `{request, location, steps, command, command_text, warnings}`. Runs nothing. 400 with a list of problems. |
| `GET /api/envs/dirs` | `root` (the id of a workspace root), `path` (relative, default empty) | `{root, path, parent, dirs: [{name, project}], truncated}`. 400 for a path that is refused or does not exist. |
| `POST /api/envs/jobs` | JSON body: an environment request | 201 `{job: EnvJob}`. Needs actions: 403 without. 400 with a list of problems, 409 while another job runs. |
| `GET /api/envs/jobs` | | `{jobs: EnvJob[]}`, newest first, at most 20 |
| `GET /api/envs/jobs/{id}` | | `{job: EnvJob}`, or 404 |
| `GET /api/envs/jobs/{id}/log` | `after` (a line number, default 0) | `{lines: string[], next, done}`, or 404 |
| `POST /api/envs/jobs/{id}/cancel` | | `{job: EnvJob}`. Needs actions: 403 without. 404 if unknown. |
| `POST /api/envs/check` | JSON body: `{name}` | What the environment's interpreter reports. Needs actions: 403 without. 404 if nothing has that name. |

A stop request (`POST /api/runs/{id}/stop`) replaces the previous kind. Unknown kinds, a non-boolean `cancel`, unknown fields, and `kind` with `cancel: true` return 400. The host, origin and JSON content-type checks apply to all three forms of the body. The run row's `stop_requested` reflects the control file, not an acknowledgement from the script.

The state-changing endpoints (`POST` and `PUT`) return 403 to a request from another site: see [Security](#security). `POST /api/envs/plan` changes nothing, but it is a `POST` and is checked like one.

### Names in URLs

A run id, a job id, an artifact path and an analysis name each become part of a path on disk, so each is checked before anything is looked up. A name that fails the check gets 404, the same answer as a name that does not exist.

| Name | Accepted |
|---|---|
| Run id, in the path and in `runs=` of `GET /api/compare` | Exactly `YYYYMMDD-HHMMSS-xxxx` (digits, then four characters from `0-9a-z`), optionally followed by `-N`. This is the shape `tt run` and `tt.init()` give a run; a directory under `runs/` with any other name, or one that is a symbolic link or junction to a place outside `runs/`, cannot be opened through the API. |
| Job id | The same shape. |
| Artifact path | A relative path inside the run's `artifacts/` directory. Both `/` and `\` separate components. Refused: `..` or `.` as a component, an absolute path, a drive letter or any other `:`, a NUL character, a Windows device name such as `nul` or `con.png`, and a path that leaves the directory through a symbolic link or junction. |
| Analysis name | A letter or digit followed by up to 99 letters, digits, `.`, `_` or `-`, and not a Windows device name. |
| Environment job id | Exactly `YYYYMMDD-HHMMSS-xxxxxx` (digits, then six characters from `0-9a-f`). The server makes the id; the log file is named after the id it made, never after one from a URL. |
| Directory of an environment or project | Never a path on its own: the id of a workspace root and a relative path below it, see [Environments](#environments). |

The same checks apply to names read from files in a run directory, which may have been imported from a bundle that someone else made: the `name` of a line in `analysis/manifest.jsonl`, and the entries of `images` in an analysis record.

### Run detail

```
{
  "run": RunRow,
  "config": { ...nested config... },
  "provenance": {
    "code": {available, commit, branch, dirty, changed_files, source?},
    "command": {argv, entry, cwd_in_repo},
    "environment": {kind, name, python, fingerprint, freeze_sha256, lock_sha256?, lock_environment_sha256?, package_count, launched_as?: {kind, name?}},
    "hardware": {gpu, gpu_driver, gpu_vram_mb, cpu, cpu_cores, cpu_threads, ram_gb, os, os_name, fingerprint, ...},
    "env_vars": {...},
    "datasets": {alias: {sha256, files, bytes, method}},
    "seed": {value, generators} | null,
    "backend": {backend, device, device_name, driver, vram_total_mb, framework, requested,
                selected_by, fallback_from, capabilities: {fp32, amp, fp16, bf16, memory_api, sync, compile, errors?}} | null,
    "config_sources": {config_file, overrides, unknown_keys}
  },
  "status": {state, started_at, ended_at, exit_code, failure, peaks, last_step, ...},
  "timing": Breakdown,
  "checkpoints": [{file, step, t, size, sha256, metrics}],
  "artifacts": [{file, kind, step, size, sha256, t}],
  "patch_saved": boolean,
  "events": [{t, type, ...}],
  "metric_keys": string[],
  "system_keys": string[],
  "system_metadata": {key: {label: string, unit: string}}
}
```

`provenance` has no `local` block and `status` has no `host`, `pid` or `supervisor_pid`. `env_vars` has no variable that names a local path, `environment.launched_as` has only `kind` and `name`, and paths in `command.argv`, `environment.name` and `config_sources.config_file` are cut down to their final component: see [Privacy](#privacy). `environment.package_count` stands in for the recorded package list. An event needs a text `type` and a finite `t`, a checkpoint a numeric size and step, and an artifact a numeric size and a text kind; other records are left out.

Artifact `kind` is one of `image`, `audio`, `model`, `report`, `data`, `patch`, `file`. Fetch an artifact at `/api/runs/{id}/artifacts/{file}`. Only PNG, JPEG, GIF and WebP images and WAV, FLAC, MP3 and Ogg audio can be shown in the page; every other file, including an SVG image and an HTML report, is a download.

`patch_saved` says whether the run holds `artifacts/dirty.patch`, which `artifacts` never lists. A run with uncommitted changes has none when its only changes were untracked files, its patch was over 5 MB, `capture.git_patch` was off, it was imported without `--include-patch`, or the launching machine reported its code (`code.source` is `"launcher"`).

### Timing

`TimingRecord`: `{step, t, session?, total, data, phases: {name: seconds}, inclusive?: {name: seconds}, other, synced, warmup?, mean_total?, n?}`. A phase timed inside another is counted once: `phases` holds each phase's own time, and `inclusive` (present only when phases were nested) holds, for a phase that had others inside it, its time with theirs. One record per profiled step whose `step`, `t`, `total`, `data` and `other` are finite numbers and whose `synced` is true or false; a phase time that is not a finite number is left out. New records always have integer `session` (zero at first init, incremented per resume); it is absent in old runs. `mean_total` is the mean wall time of the `n` unprofiled steps since the previous record. Trailing unprofiled steps without a later sampled record are not included.

`Breakdown` (mean over profiled steps, warm-up excluded; `{}` if there is no timing):
```
{
  profiled_steps: integer, total: number|null, data: number|null,
  phases: {name: seconds}, other: number|null, outside_compute: number|null, synced: boolean,
  step_time_unprofiled: number|null, unprofiled_steps: integer,
  segments: [{backend: string|null, framework: string|null, device_name: string|null,
             sessions: integer[], profiled_steps, total, data, phases, other,
             outside_compute, synced, step_time_unprofiled, unprofiled_steps}],
  mixed_backends: boolean
}
```

All times are seconds. Top-level figures include only the current backend and framework named by the run summary. Segments are chronological consecutive stretches of the same backend and framework; mixed runs must render one row per segment, never the top-level aggregate as a whole-run timing. `sessions` is empty for old records, whose timestamps are split by `backend_history.until`. `mixed_backends` means more than one segment, including framework changes. A return to an earlier backend creates another segment; its measurements also contribute to the top-level figures if it is current.

`outside_compute` is the fraction outside the `compute` phase, or null. With no non-warm-up samples, `profiled_steps` is zero, `total`, `data`, `other`, and `outside_compute` are null, `phases` is empty, and `synced` is false. `step_time_unprofiled` is the mean of `mean_total` weighted by `n`; `unprofiled_steps` is the sum of `n`. With no such records it is null with a zero count. Label these as unprofiled wall time (no added synchronisation), separately from profiled phase means (added synchronisation when available). The timing route keeps `{records, breakdown}`; the run detail keeps its `timing` field, and comparison keeps its ordered `timing` array.

### Comparison

```
{
  "runs": RunRow[] (without params and metrics),
  "what_changed": string[],            // subset of: config, code, data, environment, hardware, backend
  "config": [{key, values: any[], differs: boolean}],
  "provenance": {section: [{key, values: any[], differs: boolean}]},   // sections: code, data, environment, hardware, backend
  "metrics": [{key, values: ({last, last_step, count, min?, max?, mean?} | null)[]}],
  "declared": {
    "task": (string | null)[],
    "primary": (string | null)[],
    "metrics": {
      key: {
        "directions": ("min" | "max" | null)[],
        "sources": ("declared" | "checkpoint policy" | null)[],
        "best": ({value: number, step: integer} | null)[],
        "best_run": string | null
      }
    }
  },
  "timing": Breakdown[],
  "cautions": [{run: string, section: "backend"|"timing"|"code"|"data"|"declared", kind: string, text: string}]
}
```

The `code` section has the rows `commit`, `dirty`, `patch_sha256` (hash of the uncommitted diff), `untracked_count` and `untracked_sha256` (a hash over the names and sizes of untracked files; their names and contents are not recorded). A run from before these were recorded has null in the last three unless it was clean, and a null is not counted as a difference. The `data` section has, for each dataset alias any of the runs used, the rows `<alias>.present`, `<alias>.sha256` and `<alias>.method` (`stat` or `content`).

Code and data cautions: `code_not_recorded` (the run was started outside a git repository, so nothing about its code was recorded), `missing_patch_hash` (the run had uncommitted changes and no hash of them), `untracked_files` (untracked files, whose contents are not read) and `stat_fingerprint` (the dataset fingerprint did not read file contents). Each means two runs cannot be shown to have used the same code or data, whatever `what_changed` says.

`values` arrays are in the same order as `runs`.

Backend cautions have `section: "backend"` and `kind` equal to `unverified`, `mixed`, or `fallback`, one per qualifying run. `text` is one plain sentence explaining the limitation. Backend status is present in each comparison run and each run-list/detail row. Capability descriptors may include `capabilities.device_checked` (device string or null); older descriptors can omit it. Provenance may include `backend_sessions: [{session: integer, backend: descriptor|null, requested: string|null}]` so an unregistered resume cannot inherit an earlier session's confirmation.

`select_device` adds optional `capabilities.bf16_native` (`true`, `false` or `null`)
to the backend descriptor. `bf16: true` means the small correctness probe computed
correctly, not that bfloat16 is native. Native support is a declaration read on
every selection, including with an older capability cache and with `probe=False`;
a missing or failed declaration is null. On NVIDIA CUDA builds, optional
`compute_capability` in the backend details (and at the top of its serialised
descriptor) records a string such as `"7.5"`; native bfloat16 starts at `"8.0"`.
ROCm's unconditional bfloat16 support flag declares no native capability. XPU's
conversion flag does not establish native arithmetic, and MPS and DirectML have
no clear installed PyTorch declaration, so these return null. The CPU backend
declares nothing: what a processor's instruction flags mean for memory or speed has not
been measured here. No tensor or kernel is used
by these declarations.

`BackendInfo.autocast_dtype()` returns `torch.bfloat16` when its probe passed and
native support is true or unknown, otherwise `torch.float16` if its probe passed,
otherwise `None`. A script can pass the result to `torch.autocast`; float16
training also needs a gradient scaler.

### Settings

`GET /api/settings` returns what the dashboard's Settings page shows. With `project`, `ui` is the appearance for that project. Without it, `ui` is the appearance for no project in particular.

```
{
  "ui": {theme, accent, density, custom_theme, colors, views, charts},   // the [ui] settings in effect
  "ui_defaults": { ...the same table with the built-in defaults... },
  "overrides": {"global": {...}, "project": {...}},     // what PUT /api/settings/ui has saved
  "project_ui": {...},                                  // the [ui] table the project registered at a run start
  "palettes": {name: string[]},                         // the named series palettes
  "capture": {...}, "checkpoints": {...}, "gc": {...},  // read-only
  "layers": [{name, exists, tracked, trusted}],         // the settings files: global, project, local
  "warnings": string[],
  "store_free_bytes": number | null,
  "actions": boolean                                    // whether tt serve was started with --allow-actions
}
```

`ui.views.environments` shows or hides the Environments page, like the other entries of `views`. `actions` is not a setting: see [Actions](#actions).

`capture`, `checkpoints`, `gc` and `layers` describe the settings in effect in the directory `tt serve` was started in. No path appears in the response. A layer is given by its name only. `warnings` has one fixed sentence for each value or file that was ignored, never the warning's own text, which can quote a settings file; `tt config validate` prints the text. `checkpoints.best_metric` is cut to what follows its last `/` or `\`, so `val/loss` is sent as `loss`, and the user name and host name are replaced by `<redacted>` in it.

`PUT /api/settings/ui` saves appearance, and only appearance:

```
{"scope": "global" | "project", "project": string, "values": { ...a whole or partial [ui] table... } | null}
```

- `project` is required when `scope` is `project`. It starts with a letter or digit and has at most 64 letters, digits, spaces, `.`, `_` or `-`.
- `values` replaces what was saved for that scope. A setting that is left out goes back to the value it inherits, and `null` clears the scope.
- Only `[ui]` settings are accepted. A name outside that table, such as `store` or `capture`, is refused.
- The response is the `GET /api/settings` object for that scope.
- 400 with `{"detail": string[]}` if the body has a key other than these three, lacks `scope` or `values`, or holds a value that is not acceptable. Nothing is saved in that case.

The values are written to `ui.json` in the user's config directory, checked on the way in and again whenever the file is read. The server writes no other settings file. [configuration.md](configuration.md#the-dashboards-settings-page) lists the `[ui]` settings and the order in which they are combined.

### Environments

These routes are the dashboard's side of `tt env` and `tt project new`, which [environments.md](environments.md) describes. Looking is always allowed. Starting a job, cancelling it and checking an environment need [actions](#actions).

`GET /api/envs/tools`

```
{
  "actions": false,
  "platform": "win32",
  "tools": [{"name": "uv", "available": true, "version": "0.13.6", "site": "https://docs.astral.sh/uv/"},
            {"name": "conda", "available": false, "version": null, "site": "https://docs.conda.io/"}],
  "presets": [{"name": "cpu", "label": "PyTorch, CPU only", "available": true, "reason": null, "note": "...", "packages": ["torch", "torchvision"]}],
  "python_versions": ["3.11", "3.12", "3.13", "3.14"],
  "default_python": "3.12",
  "roots": [{"id": "store", "label": "<store>/envs"}, {"id": "0", "label": "D:/ml"}],
  "backends": ["rocm", "cuda", "directml", "mps", "cpu"],
  "limits": {"max_packages": 40, "timeout_seconds": 1800},
  "package_sets": {"analysis": {"packages": ["captum", "shap", "scikit-learn", "umap-learn", "matplotlib"], "note": "..."}}
}
```

`package_sets` are the named sets of extra packages that `tt env create --set` takes. A request to the API names packages one by one; the sets are listed so that a page can offer them.

The five tools are always listed, found or not. They are looked for on `PATH` once, when `tt serve` starts, and asked for their version then; no request makes the server look again. A preset that cannot be used on this platform is listed with `available: false` and the `reason`. `roots` are the places an environment can go: the store, and each directory of the `projects.roots` setting under its position in that list. A label is the directory, with the store and the home directory shortened as everywhere else.

`Env`, in `GET /api/envs`:

```
{"name": "demo", "managed": true, "tool": "uv", "kind": "venv", "location": "<store>/envs/demo",
 "exists": true, "python": "3.12", "torch": "cpu", "created": 1731580000.0, "backends": ["cpu"]}
```

`managed` is true for an environment the tracker created. One that is only in `backends.environments` is listed under the name of its backend, with `tool`, `python`, `torch` and `created` null. `python` is also null for a pixi environment created from the command line on a `pixi.toml` that was already there, without `--python`: the manifest decides the version. `kind` is the launcher's kind: `venv`, `python` or `pixi`. `backends` are the backends that run in it.

**The request**, the body of `POST /api/envs/plan` and `POST /api/envs/jobs`:

```
{"name": "demo", "tool": "uv", "python": "3.12", "torch": "cpu", "packages": ["einops"],
 "root": "store", "path": "", "register_as": "cpu", "project": null}
```

| Field | Accepted |
|---|---|
| `name` | A letter or digit followed by up to 63 letters, digits, `.`, `_` or `-`; not a Windows device name; not the name of an environment that is recorded already; not the name of a backend that has another environment in the settings, unless `register_as` is that backend |
| `tool` | `uv`, `pixi`, `venv`, `conda` or `mamba`, and only one that was found at start-up |
| `python` | `3.9` to `3.19`, written like that. venv needs an interpreter of that version: the server's own, or a `pythonX.Y` that was on `PATH` at start-up |
| `torch` | The name of a preset that is available here, or `none` |
| `gpu_target` | Optional string or null, with `torch: "rocm"` on Windows or Linux: a concrete target that AMD lists for that system, such as `gfx1010`, which selects AMD's own build. Null or omitted: on Windows the cached GPU name is recognised; on Linux PyTorch's own ROCm build is planned, with a warning when the card looks unsupported. Refused for other builds and platforms. AMD's build supports uv and venv only. |
| `packages` | At most 40 plain requirements: a name, optional extras in brackets, optional version specifiers. No address, path, option, space or environment marker, and no name that ends like an archive or a wheel (`.zip`, `.whl`, `.tar.gz` and the like), which pip and uv would read as a file |
| `root` | A root id from `/api/envs/tools` |
| `path` | With `root: "store"` it must be empty, and the environment goes to `envs/<name>` in the store. With a workspace root it is a relative path below that root, written with `/` |
| `register_as` | `rocm`, `cuda`, `xpu`, `directml`, `mps`, `cpu` or null |
| `project` | null, or `{"name": ...}` to start a project in the directory `path` names, with the environment at its default place inside it. Needs a workspace root |

Any other key is refused, so a request cannot bring its own steps, a path to a tool, an interpreter or a package index: the index of a PyTorch build comes from the preset table. A `path` is refused if it is absolute, has a drive letter or any other `:`, a backslash, an empty, `.` or `..` part, a part that Windows reads as a device or would rename, or if it passes through a symbolic link or a junction below the root. The directory must not exist yet, except for pixi, which may be given a directory that holds no environment, no `pixi.toml` and no `pixi.lock`, and in which `.gitignore` and `.gitattributes` are not links: pixi writes all four, and a manifest or lock file that is already there would decide what is installed and from where.

A request that is not acceptable gets 400 with `{"detail": string[]}`: every problem at once, each a sentence.

Preset objects from `GET /api/envs/tools` include `needs_gpu_target`, true for Windows ROCm. A plan or job's `request` includes the resolved `gpu_target` (null for other builds), and its copied command includes `--gpu-target` when applicable. The plan's `warnings` include the recognised GPU and selected target, the build's driver requirement, and AMD's warning for targets not marked Sanity Tested. On Windows, an unknown GPU name is refused with the lookup URL and instructions to supply a target. The dashboard's form has no target field yet, and shows these warnings ([environments.md](environments.md#from-the-dashboard)).

`POST /api/envs/plan` answers with what would happen, and does none of it:

```
{
  "request": { ...the request, with defaults filled in... },
  "location": "<store>/envs/demo",
  "steps": [
    {"kind": "mkdir", "label": "Create the directory the environment goes into", "argv": [], "path": "<store>/envs"},
    {"kind": "run", "label": "Create the environment", "argv": ["uv", "venv", "<store>/envs/demo", "--python", "3.12"], "path": null},
    {"kind": "write", "label": "Mark the directory as created by the tracker", "argv": [], "path": "<store>/envs/demo/.tt-env.json"}
  ],
  "command": ["tt", "env", "create", "demo", "--tool", "uv", "--python", "3.12", "--torch", "cpu", "--in-store", "--with", "einops", "--register-as", "cpu", "--global"],
  "command_text": "tt env create demo --tool uv --python 3.12 --torch cpu --in-store --with einops --register-as cpu --global",
  "warnings": ["..."]
}
```

A step is a program to run (`run`, with its argument list), a file to write (`write`) or a directory to create (`mkdir`). Paths have the separators of the machine, so on Windows the location above reads `<store>\envs\demo`.

`command` is the one `tt` command that asks for the same thing, for a dashboard that may not start it. It can be typed anywhere, also inside a project, so it says where the environment goes (`--in-store`, or `--path`) and which settings file is written (`--global`). `command_text` is that command as one line to paste into a terminal, and is what the page copies. The server quotes it for the shells of its own platform, so that a version specifier such as `numpy>=2` is not read as a redirection and a directory name is not read as a second command: single quotes elsewhere, double quotes on Windows, where the line is right in both `cmd.exe` and PowerShell. On Windows `command_text` is null when an argument holds `$`, a backtick, `%` or a double quote, which the two shells read differently whatever the quoting; a directory name can hold the first three.

`POST /api/envs/jobs` validates the same body again, builds the plan again and starts carrying it out. It never reads steps from the request. One job runs at a time. A job is stopped, with every process it started, when it is cancelled, when it has run for `limits.timeout_seconds`, and when the server stops.

`EnvJob`:

```
{
  "id": "20261114-101500-ab12cd",
  "state": "running",                 // queued, running, done, failed, cancelled, timeout
  "request": { ...the request... },
  "location": "<store>/envs/demo",
  "steps": [{"kind", "label", "argv", "path", "state", "exit_code"}],   // state: pending, running, done, failed, skipped
  "current_step": 1,                  // the step in progress; null before the first and after the end
  "created": 1731580000.0, "started": 1731580000.5, "ended": null,
  "error": null,                      // one sentence when the job did not end as done
  "registered": null,                 // {"backend": "cpu"} once the setting was written
  "log_lines": 42
}
```

`exit_code` is set for a `run` step that ended by itself. The step that was running when a job was cancelled or reached the limit is `failed`, and the steps after a failure are `skipped`. Jobs are not part of the event stream; poll them. The last 20 are remembered until the server stops. `register_as` makes the job's last step write `backends.environments.<backend>` to the global settings file, for the environment this job created. A job writes no other setting and no other settings file, wherever `tt serve` was started.

`GET /api/envs/jobs/{id}/log?after=N` returns `{"lines": [...], "next": 57, "done": false}`: the lines after line `N`, at most 500 per call, each cut to 2000 characters. Ask again with `after` set to `next`. `done` is true once the job has ended and its last line has been returned. The log holds a line for each step, the command of a `run` step, and what the command printed; it is kept in `<store>/envs/.jobs/<id>.log`, is never part of an export, and is deleted when its job is no longer among the last 20.

`GET /api/envs/dirs?root=0&path=projects` lists the directories in a directory below a workspace root, for a picker:

```
{"root": "0", "path": "projects", "parent": "", "dirs": [{"name": "vae", "project": true}], "truncated": false}
```

Only directories are listed, at most 500, without links, junctions and names that start with a dot. `project` says whether the directory holds a `tt.toml`. `parent` is null at the root. The store has nothing to pick, so `root` must be a workspace root.

`POST /api/envs/check` with `{"name": "demo"}` starts the interpreter of an environment, found by its name or by the name of a backend, with one fixed script, and returns what it reported:

```
{"name": "demo", "ok": true, "python": "3.12.7", "torch": "2.9.0+cpu", "backend": "cpu", "device": "cpu",
 "tracker_importable": true, "error": null}
```

### Event stream

`GET /api/stream` is a `text/event-stream`. Each message is a default (unnamed) event whose `data` is one JSON object with a `type`:

| `type` | Fields | Meaning |
|---|---|---|
| `run` | `run` (id), `row` (RunRow) | A run is new, or its row changed |
| `scalars` | `run`, `records: [{step, t, m: {key: number\|null}}]` | New metric points |
| `system` | `run`, `records: [{t, m: {key: number}}]` | New telemetry samples |
| `events` | `run`, `records: [{t, type, ...}]` | New run events |
| `removed` | `run` | The run directory was deleted |
| `error` | `error`, `run?` | An indexing problem |

Comment lines (starting with `:`) are sent every 15 seconds to keep the connection open. Points arrive within about two seconds of the `run.log()` call.

## System metric keys

| Key | Meaning |
|---|---|
| `cpu/util` | System CPU utilisation, percent |
| `ram/used_mb`, `ram/total_mb` | System memory |
| `ram/limit_mb`, `ram/cgroup_used_mb` | The memory limit and use of the container the run is in. Linux; present only when a cgroup limits memory |
| `cpu/usable_count` | CPUs the run may use. Linux; present only when an affinity mask or a cgroup allows fewer than the machine has |
| `proc/rss_mb` | Resident memory of the training process |
| `gpu/util` | GPU utilisation, percent |
| `gpu/vram_used_mb`, `gpu/vram_total_mb`, `gpu/vram_shared_mb` | Adapter memory |
| `proc/vram_mb`, `proc/gpu_util` | The training process's share |
| `gpu/torch_allocated_mb`, `gpu/torch_reserved_mb`, `gpu/torch_peak_mb` | PyTorch's own counters, where the backend has them |
| `gpu/mps_driver_allocated_mb` | MPS driver allocated memory, MB (Apple Silicon) |
| `gpu/temp_c` | GPU temperature, °C; edge temperature for AMD (Windows ADL or Linux sysfs), GPU sensor for NVIDIA (NVML, Windows/Linux) |
| `gpu/power_w` | W; AMD ASIC power via ADL or Linux hwmon power; NVML GPU plus associated circuitry (instantaneous or averaged, depending on generation) |
| `gpu/temp_hotspot_c`, `gpu/temp_mem_c` | Hotspot (junction) and memory temperature, °C (AMD: ADL on Windows, sysfs on Linux) |
| `gpu/temp_vrvddc_c`, `gpu/temp_vrmvdd_c`, `gpu/temp_vrsoc_c` | VDDC, MVDD and SoC regulator temperatures, °C (Windows AMD ADL) |
| `gpu/temp_vrmvdd0_c`, `gpu/temp_vrmvdd1_c` | MVDD0 and MVDD1 regulator temperatures, °C (Windows AMD ADL) |
| `gpu/fan_rpm` | Fan RPM (AMD: ADL on Windows, hwmon fan1_input on Linux) |
| `gpu/fan_pct` | Fan speed percentage (ADL or NVML) |
| `gpu/clock_mhz`, `gpu/mem_clock_mhz` | Graphics and memory clocks, MHz (ADL or NVML) |
| `gpu/gfx_voltage_mv`, `gpu/mem_voltage_mv`, `gpu/soc_voltage_mv` | Graphics, memory and SoC voltage, mV (Windows AMD ADL) |

Memory keys use bytes / 1024², labelled MB. NVML also supplies `gpu/util`, VRAM used/total, and `proc/vram_mb` when reported for that PID. It does not provide fan RPM or hotspot temperature here. All sensor keys are conditional on successful calls and support; missing values are omitted, never estimated.

`GET /api/runs/{id}/system` returns `{series, metadata}`, where `metadata` maps each series key to `{label, unit}`. Run detail provides the same metadata for its `system_keys`. Unknown keys retain their key as label and an empty unit. The current frontend still uses fixed chart groups and suffix-based peak units rather than reading `system_metadata`, and omits less common keys such as voltages, fan RPM and regulator temperatures.

Source precedence, selection limits and CUDA mask handling are described in [architecture section 9](../ARCHITECTURE.md#9-telemetry-and-step-time-breakdown).

## Metric and task declarations

A training script can declare what its metrics mean and what kind of task the run performs, so readers never have to guess direction from a metric's name:

- `run.declare_metric(name, direction, *, split=None, primary=False, reduction=None, unit=None)`: `direction` is `"min"` or `"max"` and `split` is `"train"`, `"val"`, `"test"` or `None` (anything else raises `ValueError`). `primary=True` marks the headline metric and replaces any earlier primary. `reduction` and `unit` are short free text truncated to 200 characters. Changing a metric's direction later takes effect and writes a `metric_redeclared` event with the previous and new directions.
- `run.declarations`: read-only property returning a copy of what `declarations.json` holds (`metrics` keyed by metric name, `primary` naming the primary metric or `None`, `task`, and `schema`).
- `run.declare_task(task)`: short free text such as `"classification"`, `"regression"`, `"segmentation"`, `"language-model"` or `"embedding"`, truncated to 80 characters.

Both may be called at any time and more than once; repeating the same declaration changes nothing.

```python
# Segmentation run
run.declare_task("segmentation")
run.declare_metric(
    "val/dice", "max", split="val", primary=True, reduction="mean over slices", unit="%"
)

# Regression run
run.declare_task("regression")
run.declare_metric("val/mae", "min", split="val", primary=True, unit="mm")
```

`tt ls` shows the best value of the primary metric, `tt show` lists each declared metric with its best value and step, `tt compare` sets the runs' best values side by side, and `tt diagnose` reports first, best and last values, whether a checkpoint exists at the best step, and curve numbers. The built-in `Trainer` declares its monitored metric (`monitor`, with `mode`) as the primary one; the Transformers callback declares its losses and its `metric_for_best_model` ([integrations.md](integrations.md)). `store/reader.py` has `RunReader.declarations()` and `RunReader.best(name)` as thin calls into `store/declarations.py`.

When nothing is declared, no `declarations.json` file is written. Readers treat undeclared metrics as having an unknown direction and return no best value or step for them, except when the run recorded a checkpoint policy with `best_metric` and `mode` (which supplies that metric with source `"checkpoint policy"`).

Declarations are saved atomically to `declarations.json` in the run directory (and reloaded on resume), read by `training_tracker.store.declarations` (`load` and `best`), and included in run comparisons (`store/compare.py` under `declared`, with cautions when runs disagree on direction, `primary` or `task`, or when only some runs declare a metric).

## Training library callbacks

Optional `TrackerCallback` classes in `training_tracker.integrations.transformers`
and `training_tracker.integrations.lightning` connect Trainer/Lightning fits to
the SDK and the same run data served here. They accept `project` and `name`.
See [Training library callbacks](integrations.md) for usage, metric names,
ownership, coarse wall-time measurements, stop polling and verification limits.

Metric and task declarations are merged with the current `declarations.json` under
the store's file lock. Independent processes declaring different metrics or a
task preserve each other's declarations; a later declaration of the same field
takes precedence. The single-writer rule for scalar logs and other run files
still applies.

## Dashboard electricity accounts and region settings

The server never fetches from an electricity price or generation provider. All
accounts, including `GET /api/compare`, and all curves use cached days only;
missing days use the account's normal entered-price or yearly-mix fallback.
A page refresh or an open tab cannot initiate a provider request. Use `tt price`
or `tt grid` in a terminal to populate the cache.

`GET /api/runs/{id}/energy` returns:

```json
{
  "account": {"measured": false, "status": "not measured", "reason": "no system telemetry samples were recorded"},
  "settings": {"region": "GBR/13", "live": false, "price_source": "", "price_per_kwh": null},
  "curve": null
}
```

`account` is the full unrounded `account_payload` energy document used by the CLI,
with `statements`, `hints`, `price_description` and `mix_description` added from
the existing account descriptions. `settings` contains all configured energy
settings, as used by `tt show`; the account honours the run's own `grid.json`
location when present. An unknown run returns 404. Without enough power samples,
the account explains why it is not measured and `curve` is null.

With cached intervals, `curve` has the following shape (either quantity can be
null independently):

```text
{
  run: [first_sample_unix_s, last_sample_unix_s],
  window: [start_unix_s, end_unix_s],
  price: {intervals: [[start, end, price_per_kwh]], currency, source, kind} | null,
  mix: {intervals: [[start, end, {source: share}, g_co2e_per_kwh | null]], source} | null
}
```

The window starts an hour before the first sample and ends an hour after the
last, capped at three days from its start. Intervals are clipped to that window;
the run span retains its actual end. Prices are the published rates (including
negative prices), before an entered adder. The account's cost includes the adder.
When neither quantity has cached intervals, `curve` is null. Times are Unix
seconds; cache days are UTC days.

`GET /api/regions` returns:

```text
{
  current: {code, name, level} | null, live: boolean, actions: boolean,
  countries: [{code, name, zones: [{code, name, price: boolean, live: boolean}],
    live: boolean, year: integer | null, g_co2e_per_kwh: number | null,
    shares: {fossil, renewable, nuclear} | null}]
}
```

Countries are sorted by name, with the world (`WLD`) also available as a choice.
Every catalogue country is present, including those without map shapes. Shares
and carbon intensity are bundled yearly figures, not live observations. No map
paths are sent. `current` uses `energy.region`, falling back to `energy.country`.
`actions` reflects the server's `--allow-actions` flag.

`GET /api/regions/{code:path}` accepts catalogue codes (including a slash for a
zone) or exact names. It returns the `regions.resolve` plan (`region` with its
`path`, `price`, `mix`, `carbon`), plus `yearly` (`area`, `iso3`, `year`, `sources:
[{source, share, g_co2e_per_kwh}]`), `provenance` grouped by quantity, and
`description`, the text of `tt region show`, including its live fetch plan and
attribution. `today` is null without a cached live day, otherwise:

```text
{date, mean: {source: share}, g_co2e_per_kwh: number | null,
 kind: [actual | forecast | estimated], complete: boolean, fetched_at: unix_seconds}
```

Means are weighted by published interval duration, not by a run's energy, and
can describe a partial day. Unknown codes return 404 with close matches.

`PUT /api/settings/energy` accepts `{"region": "CODE or empty string", "live":
true}`; either key may be absent. Names resolve to canonical codes; an empty
region clears `energy.region`. Other keys, non-string regions, non-boolean live
values and unknown regions return 400 before writing. Values are written only
to global settings through the same `write_setting` function as `tt region set`
and `tt config set`, preserving unrelated settings and comments. The response
is the refreshed `/api/regions` document, showing the settings actually in force
(a higher-priority local setting can still override the global value).

This machine-setting write requires `tt serve --allow-actions`; otherwise it
returns 403 with `tt region set CODE` and `tt config set energy.live true` as
terminal alternatives. It uses the same loopback host, origin, fetch-site and
JSON content-type checks as the other writes. Choosing a region or enabling live data never fetches data
in the server; it changes what subsequent terminal commands may fetch.

Run rows include `result`: `{metric, value, step, kind: "best"}` for the declared primary metric, or `null` without a primary metric with a best value. This uses the same declared direction and best-value lookup as `tt ls`; it does not fall back to loss. Cached summaries are refreshed automatically.
