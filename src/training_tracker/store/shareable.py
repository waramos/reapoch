"""What a run's records may say once they leave the run directory. Standard library only.

A run directory records where it was made: the host and user, the working
directory, process ids, the directory of the environment, the paths on the
command line. Two things show those records to someone else. `tt export`
(`store/bundle.py`) writes them into a bundle, and the dashboard API
(`server/app.py`) sends them to a browser, where they get screenshotted and
pasted. Both take the same fields out, with the functions below, so that the
rule for a field is written once and the two cannot drift apart.

The rules, field by field:

- `provenance.json`: `shareable_provenance`
- `launch.json`, and the `request` of a queue job: `shareable_launch`
- `status.json`: `shareable_status`
- a command line, wherever it is recorded: `shareable_argv`
- the `environment` block of provenance on its own: `shareable_environment`
- a name that may have been recorded as a path: `shareable_name`

Every function returns a new object and leaves its argument as it was. A
record of the wrong type (a list where an object belongs) gives an empty
object, because nothing in it can be vouched for.

Not covered here: free text such as logs, failure messages, notes and config
values, which cannot be listed field by field. Each caller has its own pass
for that. The export replaces the user name, host name, home directory and
store wherever they occur; the API replaces the store and home directories.
"""

from __future__ import annotations

import os
import re
from pathlib import PureWindowsPath
from typing import Any

from ..sdk.config import redact_argv

__all__ = [
    "LOCAL_STATUS_KEYS",
    "final_component",
    "is_absolute_path",
    "shareable_argv",
    "shareable_environment",
    "shareable_launch",
    "shareable_name",
    "shareable_provenance",
    "shareable_status",
    "shareable_text",
    "without_paths",
]

# Fields of status.json that describe the machine, not the run.
LOCAL_STATUS_KEYS = ("host", "pid", "supervisor_pid")
# Recorded environment variables whose value is always a local path.
_PATH_ENV_VARS = ("TT_HOME", "TT_RUN_DIR", "VIRTUAL_ENV")

_SEPARATORS = re.compile(r"[\\/]+")


def is_absolute_path(value: Any) -> bool:
    """True for text that is an absolute path in Windows or POSIX style, or starts at `~`.

    `D:/data`, `D:\\data`, `\\\\server\\share`, `/data`, `\\data` and `~/data`
    are all absolute, on every platform: a run can be recorded on one system
    and shown on another. `D:data` and `data/set` are not.
    """
    if not isinstance(value, str) or not value:
        return False
    return value[0] in "/\\~" or PureWindowsPath(value).is_absolute()


def final_component(path: str) -> str:
    """The last component of a path written with either kind of slash.

    `D:/venvs/example` and `/opt/envs/example/` both give `example`. Text
    without a component, such as `/`, is returned as it is.
    """
    parts = [part for part in _SEPARATORS.split(path) if part]
    return parts[-1] if parts else path


def shareable_name(value: Any) -> Any:
    """A name that may have been recorded as a path, cut to its final component.

    For the name of an environment or of a config file, which is a path when
    that is how it was given: `D:/venvs/example` and `envs/example` both
    become `example`. A value that is not text is returned unchanged.
    """
    return final_component(value) if isinstance(value, str) else value


# An absolute path inside running text: a drive (`D:\\x`), a network share, the
# home directory (`~/x`) or the root (`/x`). A slash inside a word, a URL, a
# fraction or a metric name such as `val/loss` is not one.
_PATH_IN_TEXT = re.compile(
    r"""(?<![\w/\\.~:-])
        (?:[A-Za-z]:[\\/]|\\\\|~[\\/]|/(?=[^\s/\\]))
        (?:[^\s"'<>|:*?\\/]+[\\/])*[^\s"'<>|:*?\\/]*""",
    re.VERBOSE,
)


def shareable_text(text: Any) -> Any:
    """Running text, such as an error message, with each absolute path cut to its last part.

    `cannot open D:/data/secret-project/train.csv` becomes `cannot open
    train.csv`: what went wrong stays readable, where things are on the
    machine does not. Anything that is not text is returned unchanged.
    """
    if not isinstance(text, str):
        return text
    return _PATH_IN_TEXT.sub(lambda match: final_component(match.group(0)), text)


def without_paths(value: Any) -> Any:
    """A JSON value with every string in it treated as in `shareable_text`.

    This is the rule for config values and events. A path typed as
    `data=D:/datasets/x` is part of the config, and a dataset's location says
    as much about a machine as its user name does.
    """
    if isinstance(value, os.PathLike):
        # A `Path` in a config, as a dataclass keeps it, is written out as its text.
        value = os.fspath(value)
    if isinstance(value, str):
        # A value that is a path as a whole is cut as one. Read as running text, a path
        # with a space in it would end at the space and keep everything after it.
        return final_component(value) if is_absolute_path(value) else shareable_text(value)
    if isinstance(value, (list, tuple)):
        return [without_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: without_paths(item) for key, item in value.items()}
    return value


def shareable_argv(argv: Any) -> Any:
    """A command line without directories and without credential values.

    Credential values go first, by `sdk.config.redact_argv`, the rule that
    also keeps them out of `config.json`: the value in `api_key=VALUE` and
    `--token=VALUE`, the argument after `--token`, and any argument shaped
    like a credential become `<redacted>`. Then every argument that is an
    absolute path is cut to its final component, and so is an absolute path
    after `name=`. Relative paths and everything else stay as they are.

    Anything that is not a list is returned unchanged.
    """
    if not isinstance(argv, list):
        return argv
    shown = []
    for item in redact_argv(argv):
        if isinstance(item, str):
            name, equals, value = item.partition("=")
            if is_absolute_path(item):
                item = final_component(item)
            elif equals and is_absolute_path(value):
                item = f"{name}={final_component(value)}"
        shown.append(item)
    return shown


def _env_spec(spec: Any) -> dict[str, Any]:
    """The launcher's choice of environment: its kind, and a name with no directory part.

    Every other key is left out. `path` and `manifest` are the venv
    directory, interpreter or pixi manifest behind the choice, each of them
    an absolute path on the machine that made the run.
    """
    shown: dict[str, Any] = {}
    if isinstance(spec, dict):
        if spec.get("kind") is not None:
            shown["kind"] = shareable_name(spec["kind"])
        if isinstance(spec.get("name"), str) and spec["name"]:
            shown["name"] = final_component(spec["name"])
    return shown


def _env_vars(env_vars: Any) -> dict[str, Any]:
    """Recorded environment variables, without those that name a local path.

    `TT_HOME`, `TT_RUN_DIR` and `VIRTUAL_ENV` go whatever they hold, and so
    does any variable whose value is an absolute path. They are dropped, not
    shortened: half a path would read as if the variable had been set to it.
    """
    if not isinstance(env_vars, dict):
        return {}
    return {
        key: value
        for key, value in env_vars.items()
        if key not in _PATH_ENV_VARS and not is_absolute_path(value)
    }


def shareable_environment(environment: Any, *, include_packages: bool = False) -> dict[str, Any]:
    """The `environment` block of provenance, without directories.

    `name` is cut to its final component: a run that never called `init()`
    has the path of its environment there. `launched_as` keeps only its
    `kind` and a `name` with no directory part. The other fields (`kind`,
    `python`, the hashes) are kept. The package list becomes a count unless
    `include_packages` is explicitly set: package names can be private.
    """
    if not isinstance(environment, dict):
        return {}
    shown = dict(environment)
    if "packages" in shown and not include_packages:
        packages = shown.pop("packages")
        shown["package_count"] = len(packages) if isinstance(packages, list) else 0
    if "name" in shown:
        shown["name"] = shareable_name(shown["name"])
    if "launched_as" in shown:
        shown["launched_as"] = _env_spec(shown["launched_as"])
    return shown


def shareable_provenance(provenance: Any, *, include_packages: bool = False) -> dict[str, Any]:
    """`provenance.json` without what identifies the machine it was recorded on.

    - The `local` block (host, user, working directory, interpreter) is dropped.
    - `env_vars` loses `TT_HOME`, `TT_RUN_DIR`, `VIRTUAL_ENV` and every other
      variable whose value is an absolute path.
    - `environment` is treated as in `shareable_environment`.
    - `command.argv` is treated as in `shareable_argv`.
    - `config_sources.config_file` is cut to its final component, and absolute
      paths among `config_sources.overrides` likewise.
    """
    if not isinstance(provenance, dict):
        return {}
    shown = {key: value for key, value in provenance.items() if key != "local"}
    if "env_vars" in shown:
        shown["env_vars"] = _env_vars(shown["env_vars"])
    if "environment" in shown:
        shown["environment"] = shareable_environment(
            shown["environment"], include_packages=include_packages
        )
    command = shown.get("command")
    if isinstance(command, dict) and "argv" in command:
        shown["command"] = {**command, "argv": shareable_argv(command["argv"])}
    sources = shown.get("config_sources")
    if isinstance(sources, dict):
        sources = dict(sources)
        if "config_file" in sources:
            sources["config_file"] = shareable_name(sources["config_file"])
        # The same `key=value` arguments as in the command line, kept by key.
        if "overrides" in sources:
            sources["overrides"] = without_paths(sources["overrides"])
        shown["config_sources"] = sources
    return shown


def shareable_launch(launch: Any) -> dict[str, Any]:
    """`launch.json`, or the `request` of a queue job, without local paths.

    `cwd` is dropped, `environment` keeps only its `kind` and a `name` with
    no directory part, and `command` and `recorded_command` are treated as in
    `shareable_argv`.
    """
    if not isinstance(launch, dict):
        return {}
    shown = {key: value for key, value in launch.items() if key != "cwd"}
    if "environment" in shown:
        shown["environment"] = _env_spec(shown["environment"])
    for key in ("command", "recorded_command"):
        if key in shown:
            shown[key] = shareable_argv(shown[key])
    return shown


def shareable_status(status: Any, *, keep_log_excerpt: bool = False) -> dict[str, Any]:
    """`status.json` without the host name and the process ids.

    `failure.stderr`, the end of what the run wrote to stderr, and
    `failure.traceback`, the traceback the SDK recorded, are dropped as well
    unless `keep_log_excerpt` is set. Both are pieces of the log, and a
    traceback is full of local paths. Set the flag only where the log itself
    is shown and goes through the caller's pass for free text: the dashboard
    does that, and an export, which leaves the logs out, does not.
    """
    if not isinstance(status, dict):
        return {}
    shown = {key: value for key, value in status.items() if key not in LOCAL_STATUS_KEYS}
    failure = shown.get("failure")
    if isinstance(failure, dict):
        if not keep_log_excerpt:
            failure = {
                key: value for key, value in failure.items() if key not in ("stderr", "traceback")
            }
        # An exception message often quotes the file it could not open.
        shown["failure"] = {**failure, "message": shareable_text(failure.get("message"))}
    return shown
