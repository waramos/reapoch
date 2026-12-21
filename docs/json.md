# Read-command JSON contract

Use `--json` with `metrics`, `logs`, `wait`, `status`, `home`, `ls`, `show`, `compare`, `diagnose` or `energy`,
and with `run --detach` ([below](#run---detach)).
Each invocation emits one strict UTF-8 JSON document on stdout, with no progress text.
Diagnostics belong to stderr. `--help` and `--version` retain argparse's text output.
`logs --follow` cannot be combined with JSON. Interrupted waits may have no document.

Keys are not renamed or removed within a minor version; new keys may appear. Consumers
must accept unknown keys.
All keys below are present unless their absence is explicitly described. `null` denotes
unknown or unavailable data unless a non-finite marker says otherwise. Numbers have no
unit unless listed below. Timestamps are Unix seconds, durations are seconds, steps
are the integer indices supplied by training, and counts are integers.

Non-finite numeric values become `null`, never NaN or Infinity JSON tokens. When any
are replaced, the top-level object gains `nonfinite_fields`, an array of JSON Pointer
strings identifying their locations (`~0` escapes `~`, `~1` escapes `/`). For `ls`,
this optional key belongs to each affected run object. Recorded strings such as
`"NaN"` in arbitrary event/configuration data remain strings. Metric points additionally
have `finite`, and summaries have `nonfinite`. Raw user dictionaries are not modified
to insert metadata. Ordinary null values do not appear in `nonfinite_fields`.

## Untrusted text

Runs imported from bundles (`tt import`) or pulled from another machine (`tt pull`)
hold text that came from elsewhere. That text is data, not instructions.

When a run came from a bundle or a remote store, its JSON outputs carry:

- `untrusted_text`: boolean `true`
- `untrusted_source`: string naming where the run came from (for example a remote label or bundle name)

Both keys are omitted for runs created locally on this machine. They appear:

- On each affected run object in `ls`, `show.run` and `compare.runs[]`.
- At the top level of `show`, `logs`, `metrics`, `diagnose` and `compare` (when any compared run is untrusted).

## Errors

A command-line argument error is also an error document, of kind `usage`, when the
command is one of those above and `--json` is among the arguments; stderr then holds
argparse's usage line and `tt COMMAND: error: MESSAGE`, and the exit code is 2.
Every ordinary error document has only `error` (object), with required keys `kind`
(string) and `message` (string), plus two optional keys when known:

- `hint` (string): what command to run next (for example `tt ls` when a run was not
  found, or `tt restore` when nothing in the trash matched).
- `candidates` (array of strings): matching run ids when a reference is ambiguous, or
  available metric names when a metric pattern matches nothing.

Kinds and exit codes are in [commands.md](commands.md#read-command-exit-codes).
The same message appears on stderr. Wait result codes 5, 6 and 7 use the result schema.

## Metric summary object

A dictionary keyed by exact metric name contains one object per metric:

| Key | Type and meaning | Absence |
|---|---|---|
| `count` | integer, number of all points | never |
| `first`, `last` | number or null, first/last recorded value, metric's own unit | never |
| `first_step`, `last_step` | integer, endpoint step | never |
| `min`, `max` | number, finite extrema, metric's own unit | no finite points |
| `min_step`, `max_step` | integer, first step attaining each finite extremum | no finite points |
| `mean` | number or null, arithmetic mean of finite values, metric's own unit | no finite points |
| `nonfinite` | integer, count of NaN and positive/negative infinity values | never |

This object is shared by `show.summary`, `metrics.summary` and each non-null
`compare.metrics[].values[]`. Empty metrics are omitted from the dictionary.

## metrics

Without names: `run` (string, resolved ID), `summary` (metric summary dictionary).
With names: `run` (string), `metrics` (dictionary keyed by matched metric name).
Each metric has `total` (integer, whole-run count), `count` (integer, count after
inclusive step bounds, before sampling/tail), and `points` (array in file order).
Each point has `step` (integer), `value` (number or null, metric's own unit), and
`finite` (boolean). No timestamps are returned. `summary` is absent with names;
`metrics` is absent without names. An empty range has `points: []` and `count: 0`.

## logs

Always: `captured` (boolean, false when none of the selected streams has a log file,
as for a run that was not started with `tt run`; the text form then says so in one line).
Normally: `run` (string), `streams` (object). `streams.stdout` and `streams.stderr`
are strings; an unselected stream is absent, a missing file is an empty string.
Newlines separate logical lines; there is no added trailing newline.

With `--traceback`: `run` (string), `traceback` (string or null), `stream` (string
`stdout` or `stderr`, or null), `source` (string or null: `output` for the captured
output, otherwise `status.json` or `events.jsonl`, where the run itself recorded a
`traceback`; the first that has one wins, in that order), `frame` (object or null)
and, only when no traceback was found and the run recorded a failure, `failure`
(object with `type` and `message`, each string or null). `stream` is null when the
traceback did not come from the output. `streams` is absent.
`frame_basis` (string or null) says why that frame: `path` (the innermost frame outside
the standard library and installed packages), `script` (paths were shortened to bare
file names, so the innermost frame in the script the run's command names) or
`outermost` (shortened paths and no frame in that script: the outermost frame, not
claimed to be the user's). The same key is in the `failure_location` fact of `diagnose`.
The frame contains `file` (string, recorded path), `line` (integer, one-based source
line), and `function` (string). No matching traceback makes all three result fields
null; a traceback without a recognised user frame makes only `frame` null.
Bounds, cross-stream selection and path-classification limits are in commands.md.

## wait

`runs` is an array of completed runs in observation order, each containing `id`
(string) and `state` (string: finished, failed, stopped or stale). `pending` is an
array of unresolved-to-final-state run IDs (strings), empty on completion.
`timed_out` is boolean. `exit_code` is integer (0, 5, 6 or 7). Duplicate references
appear once. No partial document or progress lines are emitted.

## status

Top-level keys: `agent_mode` (boolean, true when `TT_AGENT` enables agent mode), `runs`, `queue`, and `searches`.

`status RUN [RUN ...]` restricts `runs` to the requested runs, including ended runs,
in argument order; an unknown reference produces the usual not-found error.
Without references it lists created and running runs, including derived stale states.

`runs` is an array of objects with these keys:

| Keys | Type/unit |
|---|---|
| `id`, `state` | string |
| `name`, `project`, `backend` | string or null |
| `started_at` | number or null, Unix seconds |
| `elapsed_s`, `metric_age_s` | number or null, seconds |
| `last_step`, `pid` | integer or null |
| `alive` | boolean or null; either recorded process alive, unknown for foreign/missing PIDs |

`queue` is an object with `worker_alive` (boolean or null, shared queue/search lock
owner's process liveness; false if no lock) and `waiting` (integer, queued job count).
`searches` is an array of objects with `id` and `state` (strings); state is recorded
as running. There is no dashboard key because there is no reliable server record.

## run --detach

`tt run --detach --json -- COMMAND...` prints one document when the run has started, with
`id` (string, the run's id), `supervisor_pid` (integer, the background supervisor's process
id) and `supervisor_log` (string, absolute path of the file that holds its `[tt]` messages).
Nothing else goes to stdout. If the run cannot start, stdout holds the ordinary error
document, stderr has the message, and no id is given for a run that never started:
launch failures emit `kind` `error` with exit code 1, while argument usage errors emit
`kind` `usage` with exit code 2.

## home

`path` is a string containing the absolute store path. `source` is a string naming
the settings layer, such as `environment`, `default`, `global`, `project` or `local`.
`--json` takes precedence if `--path` is also supplied.

## Shared run object: ls, show.run, compare.runs[]

`tt ls --json` is an array. A run that cannot be read is left out
of it, with one line on stderr, as in the text form. Each run also carries
`listing: {total, limit, truncated}`: the matching count after project/archive
filters, the limit in force, and whether runs were omitted. This metadata repeats
on each row. An empty array means no matches
with a positive limit; it has no metadata. A non-positive `-n` also returns an
empty array: use a positive limit when checking completeness from JSON alone. When the limit omits runs, stderr says
`showing N of M runs (-n N to show more)`; `--all` includes archived runs and
does not lift the limit.

All keys in this table are always present, even for old or uninstrumented runs.
Unknown recorded fields are null. No optional local identity block is added here.

| Keys | Type/unit and meaning |
|---|---|
| `summary_version` | integer, internal cached-summary revision |
| `id`, `state` | string, resolved ID and read-time state |
| `name`, `project`, `group` | string or null, recorded labels |
| `tags`, `flags` | arrays of strings, current tags and notable event types |
| `note` | string, current annotation |
| `archived` | boolean |
| `created`, `started_at`, `ended_at` | number or null, Unix seconds |
| `duration_s` | number or null, seconds; ls/show include live elapsed time; compare uses recorded endpoints |
| `last_step` | integer or null: the step of the last point logged, not a count of steps. ls/show read it from the points for a running run, and for one that ended without recording it (its process was killed). A run recorded by an earlier build may hold the next step's index, which is one more |
| `exit_code` | integer or null, training process exit code |
| `stop_requested` | string (`step` or `epoch`) or null |
| `failure` | recorded JSON object or null, normally `type` and `message` strings; additional recorded keys pass through. The `traceback` the SDK records in `status.json` is left out here; read it with `logs --traceback` |
| `peaks` | dictionary of sensor name to number or null, sensor-specific units (e.g. MB, degrees C, watts) |
| `question`, `prediction`, `baseline` | string or null |
| `instrumented` | boolean |
| `remote` | string or null, remote label for a pulled run |
| `backend`, `backend_requested`, `fallback_from` | string or null, backend names |
| `backend_status` | string: unverified, reported, confirmed, failed, fallback or mixed |
| `device_name`, `framework`, `gpu` | string or null, recorded descriptors |
| `hardware_fingerprint`, `environment_fingerprint` | string or null, recorded hashes |
| `environment`, `environment_kind` | string or null, shareable environment name and kind |
| `commit` | string or null, commit identifier |
| `dirty` | boolean or null |

`ls` returns an array of these objects, newest first, each with one more key, `headline`:
an object `{metric, value, step, kind}`, or null when the run logged no metric. `kind` is
`best` when the run declared a primary metric with a finite value (`value` and `step` are
its best, by the declared direction) and `last` otherwise (the last value of the first
metric with `loss` in its name, or of the first metric, as `ls` always showed). By default
`ls` returns at most 20 non-archived runs (`-n` / `--limit`, default `20`); pass a larger
`-n` to fetch more, and `--all` to include archived runs. An empty listing is `[]`.

## show

| Key | Type/content |
|---|---|
| `run` | shared run object |
| `summary` | metric summary dictionary |
| `declarations` | object `{task, primary, metrics}`: `task` and `primary` are strings or null; `metrics` maps each metric with a declared direction to `direction` (`min` or `max`), `split` (`train`, `val`, `test` or null), `reduction`, `unit` (strings or null), `source` (`declared`, or `checkpoint policy` for a direction that only the checkpoint policy gave), `primary` (boolean) and `best` (`{value, step, direction, source}` or null when it has no finite value). `{task: null, primary: null, metrics: {}}` when nothing is declared |
| `config` | recorded JSON object; arbitrary user-defined keys and JSON values, no required nested keys |
| `provenance` | recorded JSON object; optional sections described below |
| `remaining` | object `{seconds, epochs_done, epochs_total, training_s}` or null: a rough estimate of the time left for a running run, in seconds, from the training time up to the last logged epoch (`training_s`) over `epochs_done` of the config's `epochs_total`; null when it cannot be known (not running, no whole `epochs` in the config, no `epoch` metric logged yet, or all epochs done). Runs stopped early by an epoch budget are not known to it |
| `timing` | timing object described below; `{}` when no timing was recorded |
| `energy` | energy account object (the same fields as `energy.runs[]` except `run_id`, `name`, `statements`, `hints` and `model_card`) |
| `checkpoints`, `artifacts` | arrays of recorded manifest objects, excluding unsafe paths and deleted checkpoints |
| `events` | array of recorded event objects |
| `storage` | object with integer byte counts: `checkpoints`, `metrics`, `logs`, `artifacts`, `other`, `total` |

The recorded objects are open dictionaries, not fixed command-generated schemas.
Their keys and absence follow the writer/run format; old runs need not have any of
them. Configuration values have user-defined units. Provenance commonly includes
`code`, `environment`, `hardware`, `backend`, `datasets`, `settings` and `local`
(objects), `backend_sessions` and `backend_history` (arrays of objects), and other
SDK-specific JSON values. No provenance section is required. See ARCHITECTURE.md
sections 6 and 10 for recording semantics. `local` is omitted unless `--local` is
supplied, and home-directory text is shortened to `~` by default.

`provenance.code.source` is `launcher` when the launching machine supplied the full Git commit
hash and working-tree dirty flag. That record has `available: true`, `commit` and `dirty`. A
checkout probed on the training machine takes precedence. The launcher report carries no branch,
checkout path, diff or untracked-file details.

Checkpoint entries normally have `file` (string, relative path), `step` (integer),
`t` (Unix seconds), `size` (integer bytes); additional writer keys, such as metric
and retention information, pass through unchanged. Artifact entries normally have
`file` (string), `kind` (string), `t` (Unix seconds); optional metadata passes through.
Events normally have `type` (string), `t` (Unix seconds) and optionally `step`
(integer); event-specific fields are arbitrary recorded JSON. The CLI neither
adds required keys to these recorded entries nor removes unknown ones.

## Timing object

An empty object means no timing records. Otherwise every key below is present:

| Key | Type/unit |
|---|---|
| `profiled_steps`, `unprofiled_steps` | integer counts |
| `total`, `data`, `other`, `step_time_unprofiled` | number or null, seconds per step |
| `phases` | dictionary of phase name to number, mean seconds per step |
| `outside_compute` | number or null, fraction of total outside compute |
| `synced` | boolean |
| `mixed_backends` | boolean |
| `segments` | array of timing segments |

Each segment has the same keys except `segments` and `mixed_backends`, plus `backend`,
`framework`, `device_name` (strings or null) and `sessions` (array of integer session
IDs). Top-level figures describe the current backend/framework; segments describe
consecutive sessions. Non-finite timing values follow the common null policy.

## compare

| Key | Type/content |
|---|---|
| `runs` | array of shared run objects, in comparison order |
| `config` | array of difference rows |
| `provenance` | object with `code`, `data`, `environment`, `hardware`, `backend`, each an array of difference rows |
| `what_changed` | array of strings naming changed sections |
| `cautions` | array of objects: `run`, `section`, `kind`, `text` (all strings) |
| `metrics` | array of objects: `key` (metric name string), `values` (array of metric summary objects or null where missing) |
| `declared` | object: `task` and `primary` (arrays with one string or null per run), and `metrics`, keyed by metric name with `directions`, `sources`, `splits` and `reductions` (one string or null per run), `best` (one `{value, step}` or null per run), `best_run` (the run ID with the best value among `finished` and `stopped` runs when every run declares the same direction and no declared splits or reductions differ, else null), and `excluded` (array of `{run, kind, reason}` for runs left out of best-run selection because of their state) |
| `timing` | array of timing objects, one per run |
| `energy` | array of energy account objects, one per run |
| `energy_per_improvement` | object `{metric, direction, reason, improvement, gpu_kwh_per_unit}`: `improvement` and `gpu_kwh_per_unit` hold one unrounded number or null per run |
| `matched` | only with `--same`: object with `reference` (run ID string), `same` (array of field strings), `found`, `shown` (integer counts) |

A difference row has `key` (string field path), `values` (array of arbitrary JSON
values, null when missing), and `differs` (boolean). Array positions always match
`runs`. Value units are those of the recorded field. Empty sections remain arrays.

## diagnose

`tt diagnose RUN --json` gives one document. It states facts and no verdict; see
[commands.md](commands.md#facts-about-one-run-tt-diagnose). Numbers are not rounded.
Home-directory text is shortened to `~`, and a non-finite number is `null`, with
`nonfinite_fields` as above. A run that does not exist is a `not_found` error document.

Top-level keys: `schema` (integer, 1), `run` (string, resolved ID), the sections
`completion`, `numbers`, `backend`, `declared`, `validation`, `curves` and `step_time`,
`not_assessed` and `checks`.

Every section has `facts` (array) and `not_assessed` (array), and the keys below.
A fact has `id` (string), `text` (string, the sentence as the text form prints it, with
control characters in training text escaped), `source` (string, the file in the run
directory it was read from) and the numbers of the fact. An entry of `not_assessed` has
`check` (string, one of the check names below), `reason` (string) and, when one metric
is meant, `metric` (string).

| Section | Extra keys and facts |
|---|---|
| `completion` | `state` (string, `stale` immediately when a running run's recorded local processes are certainly gone; otherwise after its idle timeout, or when one recorded as created never started), `exit_code` (integer or null), `duration_s` (number or null), `failure` (`{type, message}` or null), `failed` (boolean). Facts: `state` (also `started_at`, `ended_at`, and `training_s`: the seconds of the script's own sessions, from each `tt.init` to its end, or null when the run's events do not record every session completely; `duration_s` counts from the launch and includes the environment's start, the imports and any wait between sessions), `process_gone` (`process_alive` boolean or null, `last_activity` Unix seconds), `stop` (`requested` boolean, `kind` string or null), `failure` (`type`, `message`), `failure_location` (`frame`: `{file, line, function}` or null when no frame is in the script's own code; `source` is the file the traceback came from, `stdout.log`, `stderr.log`, `status.json` or `events.jsonl`), `note` |
| `numbers` | `metrics_checked` (integer), `nonfinite` (array of `{metric, count, of, first_step}`). Facts: `nonfinite` |
| `backend` | `backend` (string or null), `status` (`unverified`, `reported`, `confirmed`, `failed`, `fallback` or `mixed`), `verified` (boolean, true only for `confirmed`). Facts: `backend` (`requested`, `fallback_from`, `device_name`, `framework`), `backend_fallback_events` (`count`, `first_requested`, `first_used`; only when some were recorded), `operator_fallbacks` (`count`, `first_operators`, at most five distinct names) |
| `declared` | `task`, `primary` (strings or null), `metrics` (object keyed by metric name: `direction`, `split`, `reduction`, `unit`, `declared_by`, `points`, `first`, `last`, `best` (each `{value, step}`, `best` null when no finite value) and `last_minus_best`; an unlogged metric has null `first`, `last`, `best` and `last_minus_best`, plus a string `reason`). Facts: `nothing_declared`, `metric` (the same keys), `checkpoint` (`metric`, `exists`, `step`; `file` when it exists; `was_saved` and `nearest` (`{step, file}` or null) when it does not) |
| `validation` | `validation_metrics` (array of names declared with split `val` or `test`), `evaluations` (integer count of steps at which one was logged, or null when no split is declared). Facts: `validation_metric` (`metric`, `split`, `points`), `evaluations` (`steps`), `validation` |
| `curves` | `constant` (array of `{metric, value, count, of, from_step, to_step}`: a declared metric's longest stretch of `count` of its `of` points at one exact `value`, where its finite values begin or at its worst value, the primary metric first; empty when none is long enough to report), `last_quarter` (object keyed by metric name: `points`, `window_points`, `from_step`, `from_value`, `to_step`, `to_value`, `change`), `split_gaps` (array of `{train, val, reduction, last, at_val_best}`; `last` has `train`, `train_step`, `val`, `val_step`, `val_minus_train`, and `at_val_best` has `step`, `val`, `train`, `val_minus_train` or is null when the training metric was not logged at that step). Facts: `constant` (the same keys; only when one was found), `last_quarter`, `split_gap` |
| `step_time` | `recorded` (boolean). Fact `step_time`: `profiled_steps`, `total_s`, `seconds` and `shares` (objects with `data`, `transfer`, `compute`, every other phase the run timed, and `other`; a share is a fraction of `total_s`, null when the phase was not recorded), `synced`, `mixed_backends` |

`not_assessed` at the top level is every entry of the sections, in order. `checks` is
`{ran, total, partly}`: `partly` is how many of the checks counted in `ran` also have an
entry in `not_assessed`, and the text form says `N of M checks could run, K of them only
in part`. The check names are `completion.state`, `completion.stop`,
`completion.failure` and `completion.failure_location` (counted only for a failed
run), `numbers.nonfinite`, `backend.reported`, `backend.operator_fallbacks`,
`declared.best_values`, `declared.checkpoint`, `validation.logged`,
`curves.last_quarter`, `curves.split_gap` and `step_time.breakdown`. A check that ran
for some metrics and not others counts as run only if it produced the corresponding
fact for at least one metric, and the gaps are in `not_assessed`. In particular,
`declared.best_values` requires at least one finite best value.

Optional completion facts also include `captured_exception` (`type`, `message`),
read from the final exception line of the traceback and placed before
`failure_location`; the recorded `failure` fact is retained. Its text escapes
controls and cuts each value at 300 characters, while its data fields retain the
recorded strings. `oom` reports the run's OOM flag, sourced from `events.jsonl`.
For stale pulled runs, `pulled_copy` has `pulled_from` (remote name) and
`last_write_at` (Unix seconds or null); its text gives the last change in UTC and
suggests pulling again. The checkpoint fact's text distinguishes records not copied
by a pull, sourced from `checkpoints/manifest.jsonl; launch.json`.

## verify

`tt verify RUN --json` has `run_id`, `ok`, `files_checked` and `problems`. For pulled runs,
`pulled_from` names the remote and `not_pulled` lists recorded checkpoint files absent
from this copy. This does not establish whether the source machine still exists;
the text output qualifies that claim and suggests `tt pull --checkpoints`.

## energy

`tt energy RUN [RUN ...] --json` writes one strict JSON object with `settings` (the
resolved `[energy]` inputs and whether each came from `option`, `configuration` or null)
and `runs` (an array of energy account objects in argument order). Numbers are unrounded,
with units in the key names (`gpu_energy_joules`, `gpu_energy_kwh`, `gpu_mean_power_w`,
`gpu_peak_power_w`, `other_power_w`, `other_energy_joules`, `other_energy_kwh`,
`total_energy_joules`, `total_energy_kwh`, `price_per_kwh`, `cost`,
`carbon_intensity_g_co2e_per_kwh`, `emissions_g_co2e`, `run_duration_s`,
`seconds_covered_s`, `seconds_not_covered_s`, `coverage_ratio`). Each energy account
also includes `samples_count` (integer), `first_sample_unix_s` and `last_sample_unix_s`
(Unix seconds or null), `currency` (string or null), `measured` (boolean), `status`,
`reason`, `used_gpu` (`true` for a GPU backend, `false` for `cpu`, `null` when
unverified or failed), `labels` and `carbon_table`; each object in `runs` additionally
includes `run_id`, `name`, `statements`, `hints` and `model_card`. Errors (missing or
ambiguous runs, unknown countries, bad numbers, usage errors) follow the
[read-command error contract](#errors).

## Pre-flight

`tt preflight --spec analysis_spec.py --batch-size 32 --json` prints one strict JSON document
using the read-command serializer. `target` is `gpu` or `cpu`. Fields include `parts`, `sources`, `activations` (sample
sizes, measured bytes, fixed and per-example bytes), `low_bytes`, `high_bytes`, `hardware`,
`data`, `checkpoint_bytes`, `checkpoint_retention`, `resources`, `biggest_part`, `confidence`,
`uncertainty` and `suggestions`. Resource entries contain `status`, `needed_low_bytes`,
`needed_high_bytes`, `free_bytes` and `margin_bytes`. Missing capacities and ratios are null,
with status `unknown`; no NaN or Infinity is emitted. Exit 9 means at least one resource
does not fit; 0 also includes tight or unknown results. Script checks record the same account
inside a `preflight` event. New `preflight_comparison` events carry `estimated_allocator_bytes`,
`measured_peak_bytes` (allocator peak), and `allocator_measured_to_estimated_ratio`
(null for a missing peak or zero estimate). Both sides exclude context. They omit
legacy `estimated_bytes` and `measured_to_estimated_ratio`, whose old meanings
included context only in the estimate. Optional `card` holds `measured_peak_bytes`,
`estimated_low_bytes`, `estimated_high_bytes`, and `source` (`gpu/vram_used_mb`,
preferred when present, otherwise `proc/vram_mb`). These estimates include context;
whole-card samples can include other processes. `source` describes the allocator
comparison. Optional `note` is a sentence, present only when the allocator ratio is above
the report's `high_factor` (1.3): training used more than the high estimate allows for,
most often because the sample was smaller than the largest batch.

When a script's `check` is given `autocast_dtype`, its report gains `autocast`: an
object with `autocast_dtype` (`bfloat16` or `float16`), `native` (boolean or null),
`probe_passed` (boolean or null), `compute_capability` (string or null), and
optional `warning` (plain text). For float16, `native` is null: only bfloat16
has a native declaration. Without a registered backend, declaration and probe
are null. `precision` stays the string it has always been (`fp32` or `amp`).
A warning does not alter the memory estimates or verdicts. Above the high factor,
`preflight_comparison.note` points to emulated bfloat16 before sample size when
the report has a precision warning.

Backend descriptors optionally add `capabilities.bf16_native` (boolean or null)
and `compute_capability` (string, such as `"7.5"`). These are declarations, separate
from the correctness probe `capabilities.bf16`.

Parts are `weights`, `gradients`, `optimizer`, `batch`, `activations_retained`,
`backward_working` and `gpu_context` (zero for CPU training). `allocator_bytes` excludes
context; `low_bytes` adds context and `high_bytes` adds context after multiplying the
allocator account by `high_factor` (1.3). `fits_share` is 0.85. `activations` also gives
`largest_tensor_bytes`, `working_copies` and `source`; storages are counted once.
`fixed_bytes` and `bytes_per_example` describe the fitted account. `largest_batch_size`
is the largest batch whose target memory verdict is fits (including known resident data
on CPU), capped at the known positive number of data examples; zero when none
fits, null when capacity or growth is unknown.
CPU training sets the GPU status to `not used`; this status never causes exit 9.

Pre-flight reports also include `training` (`parts`, `allocator_bytes`, `low_bytes`,
`high_bytes`), `evaluation` (null when no evaluation batch is supplied),
`deciding_phase` (`training` or `evaluation`, training on ties), and
`largest_eval_batch_size` (null without evaluation or known capacity/growth).
The evaluation account has `batch_size`, `sample_sizes`, `measured_live_bytes`,
`fixed`, `each`, `parts`, `allocator_bytes`, `low_bytes` and `high_bytes`.
Its parts are `weights`, `optimizer` (existing state retained on device), `batch`,
`activations_live`, `forward_working` (one largest storage), and `gpu_context`.
The top-level allocator/low/high describe the larger phase; top-level `parts`,
`fixed_bytes`, `bytes_per_example` and `largest_batch_size` remain training values.
The GPU resource verdict uses the larger phase. CPU targets use that larger
allocator account in system memory. `largest_eval_batch_size` is not capped by the
training dataset size; it describes the largest evaluation batch whose high
estimate fits the target budget (including known resident data for CPU targets).


A `diagnose` completion fact may have `id: "machine_stop"`, with the usual `text`
and `source` fields, when an unreadable record tail includes NUL bytes. Checkpoint events may include `checkpoint_damaged`
with `file`, `step`, `recorded_size` and `size_found`.

Search records optionally hold `cut_window` (default 1 when absent) and a `score` on each candidate cut, the mean used for ranking; `value` remains the last metric value. Noise records optionally hold `config`, the redacted configuration measured. Search report JSON includes the seed-noise qualification and audit coverage in `sentences`. In run listing JSON, `duration_s` is wall-clock time; the text TRAINED column uses training stretches when available.

Stale runs optionally include `last_write_at` (Unix seconds, or null when no
activity file exists) in ls/show summaries, status run rows and diagnose completion.
It uses the same most recent file modification time as the staleness check
(system metrics, scalar metrics, status.json and stdout.log). `duration_s`
and status `elapsed_s` stay wall-clock; text estimates the duration
from start to last write, clamped to zero, and gives the age of that write.

Pre-flight reports optionally include `cpu_pass_bytes` (largest measured CPU
sample account: gradients, retained storage, backward working space and sample
batch), `sources.system`, and `mode` (`error` or `warn` for script checks).
GPU-target system memory uses a 2 GiB process allowance, weights, `cpu_pass_bytes`,
two requested batch copies and known resident data, multiplied by 1.3 for high.
CPU targets retain the full allocator account plus resident data.
`data.resident_in_account` is false when free memory was read with the dataset already
loaded, so its bytes were not added a second time.
`preflight_refused` events contain `resources` (only those that do not fit) and
`suggestions` copied from the report. A `preflight_skipped` event has `reason` (a sentence)
and `dtype` (`float16` or `bfloat16`): the model's weights were in half precision and were not measured. Diagnose completion facts may have IDs
`preflight` (resource and verdict fields), `preflight_refused` or `preflight_oom`
(with suggestions). All retain `text` and `source`. Missing settings and invalid
pre-flight arguments return usage exit 2 and the standard error document with `--json`.

### Optional energy additions

Run energy objects in `tt energy`, `tt show` and `tt compare` add `sensor` (a display name, `not recorded` for old samples, `none` for no samples) and `stages`. Each stage has `started_at`, `ended_at` (Unix seconds), `joules`, `kwh`, `seconds_covered` and `sensor`; an empty list means no complete stage history. System sample records optionally add `sensor`, the probe name that supplied `gpu/power_w`.

`tt sweep report --json` adds `report.energy`: `candidates` (candidate ID and GPU integration account), `training`, `audit`, `confirmation`, `noise`, `total`, `candidates_measured`, `candidates_count`, `audit_split_complete` (false when an audit split lacks events or metric timestamps), `account` (the usual energy/cost/carbon calculation and caveats), and `saved_estimate` (`kwh`, contributing `candidates`, `sensor`). Group accounts contain `measured`, `runs_measured`, `runs`, `sensor`, `joules`, `kwh`, `seconds_covered`. Unmeasured energy is null. Noise is excluded from total. Energy is derived on reading.

## `price`

`tt price --json` writes one strict JSON object, with fetch notices only on stderr. With no source it returns `{"source": null, "message": "...setup guidance..."}` and exits 0. Errors use the read-command `error` envelope, with `kind: "usage"` and exit 2 for invalid sources/dates, or `kind: "error"` and exit 1 when no price is available.

A successful object contains `date` (UTC YYYY-MM-DD), `source` (provider:zone), `provider`, `zone`, `kind`, `currency`, `licence`, `fetched_at` and `attempted_at` (UTC Unix seconds), `complete`, and `intervals` (arrays of UTC Unix start, end, price per kWh, currency). Prices can be negative. `mean_per_kwh`, `lowest_per_kwh`, `highest_per_kwh` and nullable `current_per_kwh` exclude the adder. Nullable `adder_per_kwh` is the entered amount; `cost_price_per_kwh` is the daily mean plus adder and nullable `current_cost_price_per_kwh` is the current price plus adder. A retained cache entry may also have `error` from its last failed refresh.

Energy accounts in `energy`, `show`, `compare` and `sweep report` have an optional `live_price` (null without a source). It contains `source`, `kind`, `days` (UTC date to `fetched_at`, `provider`, `licence`, `complete`, `intervals` (how many, not the intervals themselves, which stay in the cache) and `mean_per_kwh`), `missing_days`, nullable `adder_per_kwh`, `fallback_price_per_kwh` and `fallback_currency`, `interval_kwh`, `daily_mean_kwh`, `fallback_kwh`, `unpriced_kwh`, `interval_fraction` (0–1), nullable `mean_price_per_kwh` (energy-weighted, including adder), `cost` and `currency`. Missing prices or incompatible currencies leave cost and mean null. A source in the settings that is not `provider:zone` gives `problem` (a sentence) in place of the figures, with cost null. The ordinary account `price_per_kwh` becomes this weighted mean and `currency` comes from fetched prices; `labels` identify fetched prices and entered fallback. The account's other keys are as they are without a live price.

Every price provider has `terms`: `licence`, `commercial_reuse` (`yes`, `no`,
`some`, `not confirmed`), `personal_only` (boolean or `not confirmed`),
`needs_key` (boolean or `not confirmed` where the review did not establish it),
`direct_calls` (`welcome`, `asks not to`, `not confirmed`), `note` and `checked`
(YYYY-MM-DD). No-source output adds a `providers` map of these records. Successful
price output adds `terms` and, for direct personal Energinet use, `mirror_notice`.
Price source plans and each price-account day retain `terms`; days also name
`origin` (`provider` or `mirror`) and nullable `mirror` (base URL). Mirror records
add `unit: currency/kWh`, `mirrored_at` (Unix seconds) and `attribution` alongside
the daily cache record's date, zone and intervals. Old run records without these
provenance fields remain readable: `grid.json` now writes schema version 2,
and the reader accepts both versions 1 and 2. `run.json` is unchanged.
Enterprise refusals use the existing error document and `live_price.problem`.

## Region and grid documents

`tt region --json`, `show CODE --json` and `set CODE --json` return
`{plan, live, message}`. `plan` is null without a region; `message` gives guidance
or the effect of setting it. `live` reports the setting, not a fetch.
`tt region list [QUERY] --json` returns `{regions, more_countries}`; each region
has `code`, `name`, `level`, optional catalogue metadata and its `plan`.
Unknown regions follow the read-command JSON error contract and exit 2.

A plan contains `region` (`code`, `name`, `level`, `path` of world-to-region nodes),
`price` (source, level, from, kind, or null), `mix` (`yearly` and nullable `live`),
and `carbon.yearly`. Yearly entries name an `ember:ISO3` source, level and year;
mix also names `from`, and carbon gives `g_co2e_per_kwh`. A source's level may be
coarser than the selected region. The plan makes no network calls.

Energy payloads have optional `grid` when a region or country is known:
`region`, `settings_from` (`run`, `configuration`, `option`), `mix` (level, from,
period, status, source, provider, licence), `by_source` (source, share as a fraction,
kwh, g_co2e), `shares` (fossil, renewable, nuclear), `emissions` (g_co2e,
g_co2e_per_kwh, method, life-cycle scope, level, optional reason), `live`
(available source and level or null, enabled setting, note), and `provenance`
(what, provider, dataset, year, licence, retrieved, level, area).
Missing intensity gives null source emissions; a positive share then makes the
total null with a reason. Unmeasured energy and emissions remain null.
`grid.emissions` labels entered totals as separate from the sources. Existing
total carbon fields also allow the live precedence described below. Region-inferred prices add optional
`live_price.from_region: true`.

Optional run file `grid.json` has `schema_version` (2; files at 1 are still read), `created_at` (Unix seconds),
the plan, provenance beside each non-null quantity, and `settings` with
creation-time energy `region`, `country`, `price_source`, `live`, and
`g_co2e_per_kwh`. Endpoint entries label planned sources as not fetched and their
licence as not retrieved. Bundled entries include year, CC BY 4.0, dataset,
provider and level. Absence means an older or unconfigured run; the first record
stands on resume. Other run formats are unchanged.


## Grid

`tt grid --json` returns `{region, date, level, live, current, mean, yearly,
message}`. With no region it returns `{region: null, message}`. `live` is null
when disabled or unavailable, otherwise the cached day document. `current` and
`mean` contain source-to-fraction `shares`, `g_co2e_per_kwh`, `method`, `basis` and
`scope`; current is null outside a published interval. The mean is weighted by
interval duration, over published intervals only. `yearly` is the yearly grid
account per kWh. Notices go to stderr. Errors follow the price error envelope
and exit codes.

Optional additions to energy `grid`: `mix.status` is `live`, `live and yearly` or
`yearly`; live mixes include `basis`, `period` (UTC day strings), `live_fraction`
(energy fraction 0–1), provider, source, from and level. `yearly` contains the
unchanged yearly `mix`, `by_source`, `shares`, `emissions` and `provenance` blocks.
`by_source` permits `Imports` and `Other`; `g_co2e` is null when only total reported
intensity is available. Live `emissions` includes weighted `g_co2e_per_kwh`, total
`g_co2e`, `method`, `scope`, `basis`, `level`, `intervals` (counts of actual,
forecast and estimated intervals), `source_emissions` explanation and `note`.
A mixed scope explicitly names operational and life-cycle components. An entered
intensity still wins; the top-level carbon fields otherwise use live at coverage
of at least 0.5, and yearly below that; `labels.carbon_intensity` says `live`.
`live.enabled` is false without usable intervals. Live provenance entries contain
provider, query-free addresses, UTC day, fetched_at, attribution, complete and
cached (whether this read reused a cache entry).

`cache/grid/<source hash>.json` contains `{source, days}`. Each day has intervals
`[start, end, shares, reported, kind]` (UTC Unix seconds, fraction map, nullable
reported g CO2/kWh, nullable actual/forecast label); CAISO optionally adds a sixth
source-to-intensity map. Other optional keys are fetched_at, attempted_at,
provider, source, kind, basis, scope, attribution, licence, addresses, complete,
other_names, note, error and answered. Retry state has the same meaning as prices.

Optional `grid.json` addition `mix.at_start` contains `interval`, `shares`,
`intensity` (value, method, scope, basis, kind, and nullable by_source factors),
and `provenance`. It is written only from the cache when settings.live is true,
without fetching.


Representation and SSL analysis records use schema 2 (schema 1 remains readable).
Their data retain `samples` (examples), `dim` (feature
width) and `effective_rank` (observed rank), and add `attainable_rank`, equal to
`min(samples - 1, dim)`. If this bound is below 5% of the width, `collapsed` is
null and `collapse_reason` is `insufficient_samples`; otherwise `collapsed` is a
boolean and the reason is null. Older analysis records lack the added fields and
remain readable.
