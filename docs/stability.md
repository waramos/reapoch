# Stability

Reapoch is in `0.x` (`0.1.0a1`, a pre-release, Alpha). Any part of the public surface may change between minor versions (`0.1` to `0.2`) as the tool matures. This page defines what counts as the public surface, what stays stable within a minor version, and how deprecations work.

## What counts as the public surface

- **CLI commands and options:** the `tt` commands, subcommands, and flags documented in [commands.md](commands.md).
- **JSON output:** the strict `--json` schemas and error documents documented in [json.md](json.md).
- **Exit codes:** the read-command exit codes (`0`–`7`, `130`) documented in [commands.md](commands.md#read-command-exit-codes) for `metrics`, `logs`, `wait`, `status`, `home`, `ls`, `show`, `compare`, `diagnose`, and `energy`. Other commands keep their documented exit behaviour.
- **SDK and local API:** the Python SDK calls exported from `training_tracker` and the declarations, callbacks, and local HTTP API endpoints documented in [api.md](api.md).
- **Run directory format:** the store and run directory layout, file formats, and `schema_version` specified in [ARCHITECTURE.md section 6](../ARCHITECTURE.md#6-run-directory-specification).

Human-readable terminal table layouts, prose wording, internal Python modules not documented in [api.md](api.md), and the dashboard's internal frontend state are not part of the stability surface. Scripts and coding agents should pass `--json` rather than parsing terminal text.

## What the project promises in 0.x

- **Changes are recorded in the changelog:** notable additions, breaking changes, and deprecations are listed in [CHANGELOG.md](../CHANGELOG.md).
- **The run format is versioned and old runs stay readable:** `run.json` records `schema_version` (currently `1`), and readers tolerate runs written by older versions that omit newer optional files or fields. No standalone migration command has been built yet; one is planned if a breaking format revision is ever introduced.
- **JSON keys are stable within a minor version:** in the `--json` contract of [json.md](json.md), keys are not renamed or removed within a minor version. New keys may be added, so consumers must ignore unrecognised keys.

## Deprecation rule

Before a public `tt` command or option is removed, it is marked as deprecated in its `--help` output and listed as deprecated in [CHANGELOG.md](../CHANGELOG.md) for at least one minor version.
