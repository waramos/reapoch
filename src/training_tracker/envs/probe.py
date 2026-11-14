"""The script `tt env check` runs inside an environment. Standard library only.

It is started by its path with the environment's own interpreter. That
interpreter may be older than the tracker supports and may have nothing
installed, so this file uses no other file of the package and nothing newer
than Python 3.6. It prints one line: a fixed word, then JSON.
"""

import json
import os
import sys

PREFIX = "tt-env-probe "


def _same_directory(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


# Started by path, Python puts this file's directory first on the search path.
# The files beside this one are not meant to be importable by their bare names.
if __name__ == "__main__" and sys.path and _same_directory(sys.path[0], os.path.dirname(__file__)):
    del sys.path[0]


def _describe(exc):
    return f"{type(exc).__name__}: {exc}"


def _fail(report, message):
    """Keep the first problem: it is the one to fix first."""
    if report["error"] is None:
        report["error"] = message


def _look_at_torch(report):
    """Fill in torch's version and the backend it can reach."""
    try:
        import torch
    except ImportError as exc:
        # No torch at all is not a problem: the environment may be meant to have none.
        if getattr(exc, "name", None) != "torch":
            _fail(report, "torch could not be imported: " + _describe(exc))
        return
    except Exception as exc:  # noqa: BLE001 - a broken install can raise anything
        _fail(report, "torch could not be imported: " + _describe(exc))
        return
    report["torch"] = str(torch.__version__)
    report["backend"], report["device"] = "cpu", "cpu"
    try:
        if torch.cuda.is_available():
            # A ROCm build presents itself as CUDA; torch.version.hip tells the two apart.
            report["backend"] = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            report["device"] = str(torch.cuda.get_device_name(0))
            return
        import torch_directml

        if torch_directml.is_available():
            report["backend"] = "directml"
            # The adapter name comes back with a trailing NUL character.
            report["device"] = torch_directml.device_name(0).replace("\x00", "").strip()
    except ImportError:
        pass  # no torch-directml: the CPU is what torch has
    except Exception as exc:  # noqa: BLE001 - asking a driver can fail in many ways
        _fail(report, "torch could not look for a GPU: " + _describe(exc))


def main():
    report = {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "torch": None,
        "backend": None,
        "device": None,
        "tracker_importable": False,
        "error": None,
    }
    try:
        import training_tracker  # noqa: F401 - only whether it imports

        report["tracker_importable"] = True
    except Exception as exc:  # noqa: BLE001 - a SyntaxError on an old Python, for one
        _fail(report, "training_tracker could not be imported: " + _describe(exc))
    _look_at_torch(report)
    print(PREFIX + json.dumps(report))


if __name__ == "__main__":
    main()
