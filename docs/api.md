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

The rules for single fields are the ones `tt export` applies to a bundle. Both use `training_tracker/store/shareable.py`, so a field is treated the same way in a response and in an exported run. Responses and default exports both have `environment.package_count` in place of the package list; an export includes the list only with `--include-packages`. A response keeps `failure.stderr`, the end of the run's error output, which an export leaves out together with the logs; here it goes through the free-text rules below, like the log itself.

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

Either path separator is recognised, single or doubled, in any letter case. Other paths in free text, such as a dataset directory in the config or a script's location in a traceback, are sent as recorded. This is a best effort: a script that prints a user name or a host name on its own, outside a path, will still show it in the log.

Artifacts and their file names are sent as they are.

## Objects

### RunRow

Returned by the run list and embedded in run detail and live `run` messages.

| Field | Type | Notes |
|---|---|---|
| `id` | string | `YYYYMMDD-HHMMSS-xxxx`, where `xxxx` is random. Order runs by `created`, not by `id`: an id has a resolution of one second. |
| `name`, `project` | string | |
| `group` | string or null | Runs launched together share a group |
| `tags` | string[] | |
| `note` | string | |
| `archived` | boolean | |
| `created`, `started_at`, `ended_at` | number or null | |
| `duration_s` | number or null | null while running |
| `state` | string | `created`, `running`, `finished`, `failed`, `stopped`, `stale` |
| `exit_code` | number or null | |
| `failure` | object or null | `{type, message, stderr?}` |
| `last_step` | number or null | |
| `peaks` | object | e.g. `{"proc/vram_mb": 35.5, "gpu/vram_used_mb": 1360.8, "proc/rss_mb": 618.3}` |
| `question`, `prediction`, `baseline` | string or null | |
| `instrumented` | boolean | false if the script never called `tt.init()` |
| `backend` | string or null | `rocm`, `directml`, `cuda`, `cpu` |
| `backend_requested` | string or null | |
| `fallback_from` | string or null | Set when the requested backend was unavailable |
| `device_name`, `framework`, `gpu` | string or null | |
| `hardware_fingerprint`, `environment_fingerprint` | string or null | |
| `environment`, `environment_kind` | string or null | `environment` is a name, never a directory |
| `commit` | string or null | |
| `dirty` | boolean or null | |
| `flags` | string[] | Any of `backend_fallback`, `op_cpu_fallback`, `oom`, `nonfinite_metric`, `stop_forced` |
| `params` | object | Flattened config: `{"optim.lr": 0.001}` |
| `metrics` | object | `{key: {last, last_step, count, min, max, mean}}` |

### Series

Metric series: `{"step": number[], "t": number[], "value": (number|null)[]}`.
System series: `{"t": number[], "value": number[]}`.

Arrays in one series have equal length. A `null` value is a gap; break the line there.

### Job

`{id, created, state, request: {command, backend, name, group, environment: {kind, name?}, ...}, run_id, run_state, exit_code, started_at, ended_at, sweep: {id, params} | null, note?}`. `state` is `queued`, `running`, `done`, `failed`, `stopped` or `cancelled`. `run_id` is set as soon as the job starts. The job's working directory and the directories of its environment are not sent, and `request.command` and `sweep.params` are treated as described under [Privacy](#privacy). The queue is not part of the event stream; poll it.

### ModelVersion

`{name, version, created, note, file, size, sha256, run_id, run_name, project, step, metrics, selected_by, lineage: {commit, dirty, environment, backend, framework, hardware_fingerprint, gpu, datasets, config}}`.

## Endpoints

| Method and path | Query | Response |
|---|---|---|
| `GET /api/meta` | | `{version, store_name, now, hardware}`. `store_name` is the name of the store directory, not its path. |
| `GET /api/projects` | | `[{project, runs, running, last_created}]` |
| `GET /api/runs` | `project`, `state`, `q` (substring search), `archived` (bool, default false), `limit` (default 200), `offset` | `{runs: RunRow[], total, metric_keys: string[], param_keys: string[]}`, newest first: ordered by `created`, and by `id` only between runs with the same `created`. A run with no `created` comes last. |
| `GET /api/runs/{id}` | | Run detail, below |
| `GET /api/runs/{id}/metrics` | `keys` (comma-separated; default all), `max_points` (default 2000) | `{series: {key: Series}}` |
| `GET /api/runs/{id}/system` | `max_points` (default 1000) | `{series: {key: Series}}` |
| `GET /api/runs/{id}/timing` | | `{records: TimingRecord[], breakdown: Breakdown}` |
| `GET /api/runs/{id}/logs` | `stream` (`stdout` or `stderr`), `tail` (bytes, default 65536) | `{text, size}` |
| `GET /api/runs/{id}/artifacts/{path}` | | The file, shown inline or sent as a download: see [Artifacts](#artifacts). 404 for a path that is not inside the run's `artifacts/` directory: see [Names in URLs](#names-in-urls). |
| `GET /api/compare` | `runs` (comma-separated ids, at least two) | Comparison, below |
| `POST /api/runs/{id}/stop` | | `{ok: true}`. Requests a graceful stop. |
| `POST /api/runs/{id}/annotations` | JSON body: any of `{tags, add_tags, remove_tags, note, archived}` | `{tags, note, archived}`. 415 if the body is not sent as `application/json`. |
| `GET /api/runs/{id}/analysis` | | `[{name, kind, title, step, created}]`, oldest first. Entries of the run's analysis manifest whose `name` is not a result name are left out. |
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

The state-changing endpoints (`POST` and `PUT`) return 403 to a request from another site: see [Security](#security).

### Names in URLs

A run id, a job id, an artifact path and an analysis name each become part of a path on disk, so each is checked before anything is looked up. A name that fails the check gets 404, the same answer as a name that does not exist.

| Name | Accepted |
|---|---|
| Run id, in the path and in `runs=` of `GET /api/compare` | Exactly `YYYYMMDD-HHMMSS-xxxx` (digits, then four characters from `0-9a-z`), optionally followed by `-N`. This is the shape `tt run` and `tt.init()` give a run; a directory under `runs/` with any other name, or one that is a symbolic link or junction to a place outside `runs/`, cannot be opened through the API. |
| Job id | The same shape. |
| Artifact path | A relative path inside the run's `artifacts/` directory. Both `/` and `\` separate components. Refused: `..` or `.` as a component, an absolute path, a drive letter or any other `:`, a NUL character, a Windows device name such as `nul` or `con.png`, and a path that leaves the directory through a symbolic link or junction. |
| Analysis name | A letter or digit followed by up to 99 letters, digits, `.`, `_` or `-`, and not a Windows device name. |

The same checks apply to names read from files in a run directory, which may have been imported from a bundle that someone else made: the `name` of a line in `analysis/manifest.jsonl`, and the entries of `images` in an analysis record.

### Run detail

```
{
  "run": RunRow,
  "config": { ...nested config... },
  "provenance": {
    "code": {available, commit, branch, dirty, changed_files},
    "command": {argv, entry, cwd_in_repo},
    "environment": {kind, name, python, fingerprint, freeze_sha256, lock_sha256?, package_count, launched_as?: {kind, name?}},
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
  "events": [{t, type, ...}],
  "metric_keys": string[],
  "system_keys": string[]
}
```

`provenance` has no `local` block and `status` has no `host`, `pid` or `supervisor_pid`. `env_vars` has no variable that names a local path, `environment.launched_as` has only `kind` and `name`, and paths in `command.argv`, `environment.name` and `config_sources.config_file` are cut down to their final component: see [Privacy](#privacy). `environment.package_count` stands in for the recorded package list.

Artifact `kind` is one of `image`, `audio`, `model`, `report`, `data`, `patch`, `file`. Fetch an artifact at `/api/runs/{id}/artifacts/{file}`. Only PNG, JPEG, GIF and WebP images and WAV, FLAC, MP3 and Ogg audio can be shown in the page; every other file, including an SVG image and an HTML report, is a download.

### Timing

`TimingRecord`: `{step, t, total, data, phases: {name: seconds}, other, synced, warmup?, mean_total?, n?}`. One record per profiled step. `mean_total` is the mean wall time of the `n` unprofiled steps since the previous record.

`Breakdown` (mean over profiled steps, warm-up excluded; `{}` if there is no timing):
`{profiled_steps, total, data, phases: {name: seconds}, other, outside_compute, synced}`. `outside_compute` is the fraction of step time not spent in the `compute` phase, or null.

### Comparison

```
{
  "runs": RunRow[] (without params and metrics),
  "what_changed": string[],            // subset of: config, code, environment, hardware, backend
  "config": [{key, values: any[], differs: boolean}],
  "provenance": {section: [{key, values: any[], differs: boolean}]},   // sections: code, environment, hardware, backend
  "metrics": [{key, values: ({last, last_step, count, min?, max?, mean?} | null)[]}],
  "timing": Breakdown[]
}
```

`values` arrays are in the same order as `runs`.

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
  "store_free_bytes": number | null
}
```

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
| `proc/rss_mb` | Resident memory of the training process |
| `gpu/util` | GPU utilisation, percent |
| `gpu/vram_used_mb`, `gpu/vram_total_mb`, `gpu/vram_shared_mb` | Adapter memory |
| `proc/vram_mb`, `proc/gpu_util` | The training process's share |
| `gpu/torch_allocated_mb`, `gpu/torch_reserved_mb`, `gpu/torch_peak_mb` | PyTorch's own counters, where the backend has them |
| `gpu/temp_c`, `gpu/power_w` | Linux only for now |
