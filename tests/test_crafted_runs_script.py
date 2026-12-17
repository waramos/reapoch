"""scripts/crafted_runs.py: it builds its store, tries a few cases, and knows a crash.

Every case together takes minutes, so the script is run here on one file and one or two
values. Whether a crash is noticed is tested with stand-ins for a command, the index and
an endpoint, and with crashes planted in the real CLI and index, so that the tests do not
rest on a crash being left in the code.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from crafted_support import GOOD, lines

from training_tracker._util import atomic_write_json
from training_tracker.launcher import cli
from training_tracker.launcher.read_cli import ReadError, Refusal
from training_tracker.paths import runs_dir
from training_tracker.server.indexer import Indexer
from training_tracker.store.reader import RunNotFound, RunReader

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "crafted_runs.py"

# scripts/ is not a package, so the script is loaded by its path.
_spec = importlib.util.spec_from_file_location("crafted_runs", SCRIPT)
crafted_runs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crafted_runs)


def _script(*args: str, **variables: str | None) -> subprocess.CompletedProcess[str]:
    """The script run as a program, with these environment variables set (None: unset)."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **variables}
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        env={name: value for name, value in env.items() if value is not None},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )


def _targets(base: Path) -> list:
    return json.loads((base / "targets.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("crafted") / "base"
    result = _script("build", str(base))
    assert result.returncode == 0, result.stderr
    return base


def test_the_places_are_the_same_in_any_shell(built, tmp_path):
    """A variable the SDK records, or an interpreter outside pixi, adds or takes away none."""
    base = tmp_path / "base"
    shell = {"CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    shell.update(PIXI_ENVIRONMENT_NAME=None, PIXI_PROJECT_MANIFEST=None)
    result = _script("build", str(base), **shell)
    assert result.returncode == 0, result.stderr
    assert _targets(base) == _targets(built)


def test_a_few_cases_are_tried_and_summed_up(built, tmp_path):
    targets = _targets(built)
    # Each file that values are written into is in the imported run, with places in it.
    assert {t["file"] for t in targets} == {*crafted_runs.JSON_FILES, *crafted_runs.JSONL_FILES}
    out = tmp_path / "out.jsonl"
    # The values are tried in the order of VALUES, however they are given.
    ran = _script(
        "run", str(built), str(out), "--files", "config.json", "--values", "absent,str",
        "--stride", "3", "--workers", "1",
    )  # fmt: skip
    assert ran.returncode == 0, ran.stderr
    tried, *crashes = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    places = sum(t["file"] == "config.json" for t in targets)
    cases = len(range(0, places * 2, 3))
    assert tried == {
        "run": {
            "cases": cases,
            "targets": places,
            "files": ["config.json"],
            "values": ["str", "absent"],
            "stride": 3,
            "endpoints": crafted_runs.server_extra(),
        }
    }
    assert all(line["file"] in ("config.json", "-") for line in crashes)
    shown = _script("summary", str(out))
    assert shown.returncode == 0, shown.stderr
    sites = {(line.get("exc", line["kind"]), line.get("site")) for line in crashes}
    assert shown.stdout.splitlines()[:4] == [
        f"{len(crashes)} crash lines at {len(sites)} sites, in {cases} cases",
        "only the files config.json",
        "only the values str, absent",
        "only one case in every 3",
    ]


def test_without_fastapi_two_workers_try_the_commands_alone_and_say_so(built, tmp_path):
    hidden = tmp_path / "hidden"
    (hidden / "fastapi").mkdir(parents=True)
    (hidden / "fastapi" / "__init__.py").write_text(
        'raise ImportError("hidden by the test")\n', encoding="utf-8"
    )
    path = os.pathsep.join(filter(None, [str(hidden), os.environ.get("PYTHONPATH")]))
    out = tmp_path / "out.jsonl"
    ran = _script(
        "run", str(built), str(out), "--files", "config.json", "--values", "null",
        "--stride", "3", "--workers", "2", PYTHONPATH=path,
    )  # fmt: skip
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.splitlines()[0] == crafted_runs.NO_SERVER
    assert "workers: 2" in ran.stdout.splitlines()[1]
    tried, *crashes = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert tried["run"]["endpoints"] is False
    assert not [line for line in crashes if line["op"].startswith("GET ")]
    shown = _script("summary", str(out))
    assert crafted_runs.NO_SERVER in shown.stdout.splitlines()


def test_a_name_the_script_does_not_know_is_refused(built, tmp_path):
    out = tmp_path / "out.jsonl"
    # A value given as a file, and a file given as a value.
    ran = _script("run", str(built), str(out), "--files", "str", "--values", "config.json")
    assert ran.returncode == 2
    assert "not a file or a value this script knows: str, config.json" in ran.stderr
    assert not out.exists()


def test_the_places_are_keys_to_three_levels_and_one_record_of_each_kind(tmp_path):
    (tmp_path / "run.json").write_text(
        json.dumps({"a": {"b": {"c": {"d": 1}}}, "tags": [1, 2, 3]}), encoding="utf-8"
    )
    (tmp_path / "provenance.json").write_text(
        json.dumps({"a": {"b": {"c": {"d": {"e": 1}}}}}), encoding="utf-8"
    )
    (tmp_path / "events.jsonl").write_text(
        lines({"type": "x", "t": 1}, {"type": "x"}, {"type": "y", "r": {"s": {"t": {}}}}),
        encoding="utf-8",
    )
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "scalars.jsonl").write_text(
        lines({"s": 1}, {"s": 2}, {"s": 3}), encoding="utf-8"
    )
    places = [(t["file"], t["line"], t["path"]) for t in crafted_runs.list_targets(tmp_path)]
    assert places == [
        ("run.json", None, []),
        ("run.json", None, ["a"]),
        ("run.json", None, ["a", "b"]),
        ("run.json", None, ["a", "b", "c"]),
        ("run.json", None, ["tags"]),
        ("run.json", None, ["tags", 0]),
        ("run.json", None, ["tags", 2]),
        ("provenance.json", None, []),
        ("provenance.json", None, ["a"]),
        ("provenance.json", None, ["a", "b"]),
        ("provenance.json", None, ["a", "b", "c"]),
        ("provenance.json", None, ["a", "b", "c", "d"]),
        ("events.jsonl", 0, []),
        ("events.jsonl", 0, ["type"]),
        ("events.jsonl", 0, ["t"]),
        ("events.jsonl", 2, []),
        ("events.jsonl", 2, ["type"]),
        ("events.jsonl", 2, ["r"]),
        ("events.jsonl", 2, ["r", "s"]),
        ("events.jsonl", 2, ["r", "s", "t"]),
        ("metrics/scalars.jsonl", 0, []),
        ("metrics/scalars.jsonl", 0, ["s"]),
        ("metrics/scalars.jsonl", 2, []),
        ("metrics/scalars.jsonl", 2, ["s"]),
    ]


@pytest.mark.parametrize(
    ("original", "line", "path", "raw", "expected"),
    [
        ('{"a": {"b": 1}}\n', None, ["a", "b"], "1e309", '{"a": {"b": 1e309}}\n'),
        ('{"a": [1, 2]}\n', None, ["a", 1], None, '{"a": [1]}\n'),
        ('{"a": 1}\n', None, [], "[1]", "[1]\n"),
        ('{"a": 1}\n', None, [], None, None),
        ('{"t": 1}\n{"t": 2}\n', 1, ["t"], '"x"', '{"t": 1}\n{"t": "x"}\n'),
        ('{"t": 1}\n{"t": 2}\n', 0, [], None, '{"t": 2}\n'),
    ],
)
def test_one_value_is_written_in_or_taken_away(original, line, path, raw, expected):
    target = {"file": "f", "line": line, "path": path}
    assert crafted_runs.crafted_text(original, target, raw) == expected


def _command(behaviour: str, caught: list, home: Path):
    """A stand-in for `tt`'s main that behaves in one way."""

    def main(argv):
        if behaviour == "raises":
            raise TypeError("planted")
        if behaviour == "handled":
            caught.append(TypeError("planted"))  # as `watch` notes what the handlers are given
        if behaviour == "unexpected":
            print(f"tt {argv[0]}: unexpected error: TypeError: planted", file=sys.stderr)
        if behaviour == "traceback":
            print("Traceback (most recent call last):", file=sys.stderr)
        if behaviour == "crash log":
            (home / "crashes").mkdir()
        if behaviour == "left out":
            print("tt ls: left out x, which cannot be read (TypeError: planted)", file=sys.stderr)
            return 0
        return 1

    return main


@pytest.mark.parametrize(
    ("behaviour", "argv", "kinds"),
    [
        ("raises", ["show", "A"], ["uncaught"]),
        ("handled", ["show", "A"], ["exception"]),
        ("unexpected", ["show", "A"], ["stderr"]),
        ("traceback", ["show", "A"], ["stderr"]),
        ("crash log", ["show", "A"], ["crash-log"]),
        ("left out", ["ls"], ["left-out"]),
        # An exit status of 1 alone is an answer, as `tt validate` gives one.
        ("quiet", ["show", "A"], []),
    ],
)
def test_each_way_a_command_crashes_is_one_crash_line(tmp_path, behaviour, argv, kinds):
    caught: list[BaseException] = []
    main = _command(behaviour, caught, tmp_path)
    found = crafted_runs.command_crashes(main, argv, tmp_path, caught)
    assert [line["kind"] for line in found] == kinds
    assert all(line["exc"] == "TypeError" for line in found if "exc" in line)
    assert not (tmp_path / "crashes").exists()


@pytest.mark.parametrize(
    ("error", "kinds"),
    [
        (ReadError("no metric named x"), []),
        (Refusal("refused", "refused", 3), []),
        (RunNotFound("no run named x"), []),
        # A LookupError that is not one of the documented ones.
        (KeyError("x"), ["exception"]),
    ],
    ids=["read error", "refusal", "run not found", "key error"],
)
def test_a_documented_error_counts_only_on_the_untouched_runs(tmp_path, error, kinds):
    caught: list[BaseException] = []

    def main(argv):
        caught.append(error)
        print(error, file=sys.stderr)
        return 2

    found = crafted_runs.command_crashes(main, ["show", "A"], tmp_path, caught)
    assert [line["kind"] for line in found] == kinds
    found = crafted_runs.command_crashes(main, ["show", "A"], tmp_path, caught, baseline=True)
    assert [line["kind"] for line in found] == ["exception", "baseline"]


def test_on_the_untouched_runs_a_command_exits_with_0_and_says_nothing(tmp_path):
    def kinds(code: int, argv: list[str], err: str = "") -> list[str]:
        def main(words):
            print(err, end="", file=sys.stderr)
            return code

        found = crafted_runs.command_crashes(main, argv, tmp_path, [], baseline=True)
        return [line["kind"] for line in found]

    assert kinds(0, ["show", "A"]) == []
    assert kinds(1, ["show", "A"]) == ["baseline"]
    assert kinds(0, ["show", "A"], "a warning\n") == ["baseline"]
    # tt repro answers 1 when a run would differ from the original, as the crafted one does.
    assert kinds(1, ["repro", "A"]) == []
    assert kinds(2, ["repro", "A"]) == ["baseline"]


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_what_the_cli_and_the_index_catch_is_seen(store, monkeypatch, error):
    """A TypeError reaches the CLI's unexpected-error handler, a ValueError its covered one."""

    def planted(*args):
        raise error("planted")

    monkeypatch.setattr(cli, "cmd_ls", planted)
    monkeypatch.setattr(RunReader, "state", planted)
    atomic_write_json(runs_dir(store) / GOOD / "run.json", {"id": GOOD, "created": 1.0})
    watched = (cli._handle_unexpected_error, cli._handle_covered_error, Indexer._ingest)
    caught: list[BaseException] = []
    index_errors: list[BaseException] = []
    with contextlib.ExitStack() as stack:
        crafted_runs.watch(stack, caught, index_errors)
        (command,) = crafted_runs.command_crashes(cli.main, ["ls"], store, caught)
        indexer = Indexer(store)
        stack.callback(indexer.close)
        (index,) = crafted_runs.index_crashes(indexer, index_errors)
    assert (command["kind"], command["exc"], command["message"]) == (
        "exception",
        error.__name__,
        "planted",
    )
    assert (index["kind"], index["exc"]) == ("index-error", error.__name__)
    assert (cli._handle_unexpected_error, cli._handle_covered_error, Indexer._ingest) == watched


def test_what_left_a_run_out_of_tt_ls_is_found(store, monkeypatch):
    root = runs_dir(store) / GOOD
    atomic_write_json(root / "run.json", {"id": GOOD, "created": 1.0})
    assert crafted_runs.why_left_out(root, as_json=False) == {}

    def planted(reader):
        raise TypeError("planted")

    monkeypatch.setattr(cli, "summarize", planted)
    found = crafted_runs.why_left_out(root, as_json=True)
    assert (found["exc"], found["message"]) == ("TypeError", "planted")


def test_an_exception_that_escapes_the_index_is_one_crash():
    index_errors: list[BaseException] = []

    class Noted:
        """The index's reading of a run raised, and `watch` noted it on its way out."""

        def rebuild(self):
            index_errors.append(ZeroDivisionError("planted"))
            raise index_errors[-1]

    class Unnoted:
        def rebuild(self):
            raise sqlite3.OperationalError("planted")

    for indexer in (Noted(), Unnoted()):
        found = crafted_runs.index_crashes(indexer, index_errors)
        assert [line["kind"] for line in found] == ["index-error"]


class _Answer:
    def __init__(self, status: int):
        self.status_code = status
        self.text = "an answer"


@pytest.mark.parametrize(
    ("status", "baseline", "kinds"),
    [
        (200, False, []),
        (404, False, []),
        (500, False, ["http-500"]),
        (200, True, []),
        (404, True, ["http-404"]),
    ],
)
def test_an_endpoint_crashes_by_answering_500_or_more(status, baseline, kinds):
    found = crafted_runs.endpoint_crashes(lambda url: _Answer(status), "/api/runs", baseline)
    assert [line["kind"] for line in found] == kinds


def test_an_exception_the_server_raises_is_a_crash():
    def get(url):
        raise TypeError("planted")

    (found,) = crafted_runs.endpoint_crashes(get, "/api/runs")
    assert (found["kind"], found["exc"]) == ("http-exception", "TypeError")


def test_the_summary_groups_by_site_and_ends_with_a_count_by_read_path(tmp_path, capsys):
    def crash(op: str, site: str, value: str) -> dict:
        return {
            "case": 0,
            "file": "run.json",
            "line": None,
            "path": ["name"],
            "value": value,
            "op": op,
            "kind": "exception",
            "exc": "TypeError",
            "message": "planted",
            "site": site,
            "source": "name.strip()",
        }

    tried = {"cases": 20, "targets": 2, "files": ["run.json"], "values": [], "stride": 1}
    out = tmp_path / "out.jsonl"
    out.write_text(
        lines(
            {"run": {**tried, "endpoints": False}},
            crash("tt show A", "launcher/cli.py:1 cmd_show", "int"),
            crash("tt ls", "launcher/cli.py:1 cmd_show", "list"),
            crash("tt show A", "store/reader.py:2 meta", "str"),
        ),
        encoding="utf-8",
    )
    crafted_runs.summary(out)
    shown = capsys.readouterr().out.splitlines()
    assert shown[:5] == [
        "3 crash lines at 2 sites, in 20 cases",
        "only the files run.json",
        crafted_runs.NO_SERVER,
        "",
        "    2  TypeError at launcher/cli.py:1 cmd_show",
    ]
    assert shown[-3:] == ["by read path:", "    2  tt show A", "    1  tt ls"]
