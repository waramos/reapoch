"""Creating the environments a training command runs in. Standard library only.

The launcher runs a command in an environment the settings point at (see
`launcher/envspec.py`). This package creates such an environment with uv,
pixi, venv, conda or mamba, optionally with a PyTorch build and a project
directory around it, and keeps a record of what it created so that it can be
listed, checked and removed again.

The work is split so that each part can be trusted on its own:

    tools.py      which tools are on this machine
    presets.py    the PyTorch builds, each with the source of its install line
    validate.py   every rule a request must meet; all problems at once
    planner.py    `plan`: a pure function from a request to the list of steps
    runner.py     `run_plan`: carries a plan out step by step, and can be stopped
    registry.py   what was created: the registry, the marker, listing, removal
    checker.py    `check`: starts an environment's interpreter and asks what it has
    probe.py      the script `check` runs inside the environment
    scaffold.py   the files of a new project
    jobs.py       `JobManager`: a plan run as a job with a log, for the dashboard

Both the command line (`tt env`, `tt project`) and the dashboard go through
the same functions: `this_machine`, `validate_request`, `plan`, `run_plan`.
"""

from .checker import check
from .jobs import Busy, JobManager
from .model import (
    BACKENDS,
    DEFAULT_PYTHON,
    MARKER_FILE,
    MAX_PACKAGES,
    PYTHON_VERSIONS,
    REGISTRY_FILE,
    TIMEOUT_S,
    TOOLS,
    Machine,
    Project,
    Registration,
    Request,
    Step,
    Tool,
    normal_platform,
)
from .planner import (
    command_text,
    describe,
    equivalent_command,
    paste_text,
    plan,
    project_steps,
    step_dict,
)
from .presets import PACKAGE_SETS, PRESETS, Preset, presets_for
from .registry import (
    Found,
    Refused,
    Removal,
    delete_directory,
    find,
    list_environments,
    remove,
)
from .runner import PlanResult, StepResult, run_plan
from .tools import batch_file_problem, detect_tools, find_python, on_path, this_machine
from .validate import inside_root, list_directories, validate_project, validate_request

__all__ = [
    "BACKENDS",
    "DEFAULT_PYTHON",
    "MARKER_FILE",
    "MAX_PACKAGES",
    "PRESETS",
    "PYTHON_VERSIONS",
    "REGISTRY_FILE",
    "TIMEOUT_S",
    "TOOLS",
    "Busy",
    "Found",
    "JobManager",
    "Machine",
    "PlanResult",
    "Preset",
    "Project",
    "Refused",
    "Registration",
    "Removal",
    "Request",
    "Step",
    "StepResult",
    "Tool",
    "batch_file_problem",
    "check",
    "command_text",
    "describe",
    "describe_tools",
    "detect_tools",
    "delete_directory",
    "equivalent_command",
    "find",
    "find_python",
    "inside_root",
    "list_directories",
    "list_environments",
    "normal_platform",
    "on_path",
    "paste_text",
    "plan",
    "presets_for",
    "project_steps",
    "remove",
    "run_plan",
    "step_dict",
    "this_machine",
    "validate_project",
    "validate_request",
]


def describe_tools(machine: Machine) -> dict:
    """What can be created on this machine: the tools, the PyTorch builds and the limits.

    This is the part of the dashboard's `/api/envs/tools` answer that does not
    depend on how the server was started; `tt env tools --json` prints it.
    """
    return {
        "platform": machine.platform,
        "tools": [machine.tools[name].as_dict() for name in TOOLS if name in machine.tools],
        "presets": presets_for(machine.platform),
        "python_versions": list(PYTHON_VERSIONS),
        "default_python": DEFAULT_PYTHON,
        "backends": list(BACKENDS),
        "limits": {"max_packages": MAX_PACKAGES, "timeout_seconds": TIMEOUT_S},
        "package_sets": {
            name: {"packages": list(packages), "note": note}
            for name, (packages, note) in PACKAGE_SETS.items()
        },
    }
