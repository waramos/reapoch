"""What the tracker created: the registry, the marker, listing, and the guarded delete."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest
from envs_support import host_platform, link

from training_tracker import settings
from training_tracker.envs import (
    Refused,
    delete_directory,
    find,
    list_environments,
    registry,
    remove,
)
from training_tracker.launcher import envspec


@pytest.fixture(autouse=True)
def fresh_warnings():
    registry._WARNED.clear()
    yield
    registry._WARNED.clear()


@pytest.fixture
def base(tmp_path) -> Path:
    """A directory for environments, written the way the registry records paths."""
    return Path(os.path.realpath(tmp_path))


def record_for(directory: Path, tool: str = "uv") -> dict:
    return {
        "tool": tool,
        "path": str(directory),
        "python": "3.12",
        "torch": "cpu",
        "created": 1731580000.0,
        "entry": registry.entry_for(tool, str(directory), host_platform()),
    }


def make_env(directory: Path, name: str = "demo", tool: str = "uv", marker: bool = True) -> Path:
    """An environment on disk as the tracker leaves it: files, the marker, the registry entry."""
    directory.mkdir(parents=True)
    interpreter = Path(registry.interpreter_in(tool, str(directory), host_platform()))
    if tool != "pixi":
        interpreter.parent.mkdir(parents=True, exist_ok=True)
        interpreter.write_bytes(b"")
        (directory / "lib").mkdir()
        (directory / "lib" / "module.py").write_text("x = 1\n", encoding="utf-8")
    if marker:
        (directory / ".tt-env.json").write_text(
            registry.marker_text(tool, name, 1731580000.0), encoding="utf-8"
        )
    registry.add(name, record_for(directory, tool))
    return directory


def use_for(backend: str, directory: Path, tool: str = "uv", file: Path | None = None) -> None:
    entry = registry.entry_for(tool, str(directory), host_platform())
    key = f"backends.environments.{backend}"
    settings.set_value(file or settings.global_config_path(), key, entry)


def configured() -> dict:
    return settings.load(refresh=True, quiet=True).get("backends.environments")


# --- the registry file ------------------------------------------------------------------


def test_the_registry_is_one_json_file_in_the_config_directory(base):
    path = registry.registry_path()
    assert path == settings.config_dir() / "envs.json"
    assert registry.read() == {} and not path.exists(), "reading creates nothing"

    registry.add("demo", record_for(base / "demo"))
    registry.add("other", record_for(base / "other", "conda"))
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "version": 1,
        "envs": {"demo": record_for(base / "demo"), "other": record_for(base / "other", "conda")},
    }
    assert set(json.loads(path.read_text(encoding="utf-8"))["envs"]["demo"]) == {
        "tool",
        "path",
        "python",
        "torch",
        "created",
        "entry",
    }
    assert registry.read() == {
        "demo": record_for(base / "demo"),
        "other": record_for(base / "other", "conda"),
    }
    assert registry.forget("demo") is True and registry.forget("demo") is False
    assert list(registry.read()) == ["other"]
    assert [entry.name for entry in path.parent.iterdir() if entry.name.endswith(".tmp")] == []


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "",
        "[]",
        "3",
        '{"version": 2, "envs": {}}',
        '{"envs": {}}',
        '{"version": 1}',
        '{"version": 1, "envs": []}',
        '{"version": 1, "envs": "demo"}',
        # Deeper than the JSON parser recurses on any Python: it raises RecursionError.
        pytest.param("[" * 1_000_000 + "]" * 1_000_000, id="nested-too-deeply"),
    ],
)
def test_a_file_of_the_wrong_shape_is_ignored_with_a_warning_and_never_written_over(
    text, base, capsys
):
    path = registry.registry_path()
    path.write_text(text, encoding="utf-8")
    assert registry.read() == {}
    assert registry.read() == {}
    assert capsys.readouterr().err.count("[tt] warning: envs.json") == 1, "said once, not each time"
    assert registry.unusable().startswith("the list of environments (envs.json) ")
    assert list_environments() == [] and find("demo") is None

    with pytest.raises(ValueError, match="move it away"):
        registry.add("demo", record_for(base / "demo"))
    assert registry.forget("demo") is False
    assert path.read_text(encoding="utf-8") == text


def test_a_record_of_the_wrong_shape_is_ignored_but_stays_in_the_file(base, capsys):
    good = record_for(base / "good")
    odd = {
        "no-path": {**good, "path": None},
        "relative": {**good, "path": "envs/x"},
        "tool": {**good, "tool": "docker"},
        "created": {**good, "created": "yesterday"},
        "truth": {**good, "created": True},
        # JSON NaN and Infinity read as floats; `tt env list` cannot make a date of either.
        "nan": {**good, "created": float("nan")},
        "infinite": {**good, "created": float("inf")},
        "entry": {**good, "entry": {"run": "calc.exe"}},
        "text": "demo",
        "../up": good,
    }
    path = registry.registry_path()
    path.write_text(json.dumps({"version": 1, "envs": {"good": good, **odd}}), encoding="utf-8")
    assert registry.read() == {"good": good}
    assert "not in the expected shape" in capsys.readouterr().err
    assert registry.unusable() is None

    # Writing keeps what this version does not understand: it may be a newer one's.
    registry.add("new", record_for(base / "new"))
    registry.forget("good")
    stored = json.loads(path.read_text(encoding="utf-8"))["envs"]
    assert set(stored) == {"new", *odd}
    with pytest.raises(ValueError, match="not in the expected shape"):
        registry.add("bad", {**good, "tool": "docker"})


# --- the marker -------------------------------------------------------------------------


def test_the_marker_says_who_created_the_directory(base):
    text = registry.marker_text("uv", "demo", 1731580000.0)
    assert json.loads(text) == {
        "created_by": "training-tracker",
        "tool": "uv",
        "name": "demo",
        "created": 1731580000.0,
    }
    (base / ".tt-env.json").write_text(text, encoding="utf-8")
    assert registry.read_marker(base) == json.loads(text)
    pixi = registry.marker_text("pixi", "demo", 1.0, ("pixi.toml", "pixi.lock"))
    assert json.loads(pixi)["created_files"] == ["pixi.toml", "pixi.lock"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        '{"tool": "uv", "name": "demo"}',
        '{"created_by": "someone else", "tool": "uv", "name": "demo"}',
        '{"created_by": "training-tracker", "padding": "' + "x" * 70000 + '"}',
    ],
)
def test_a_marker_the_tracker_did_not_write_is_no_marker(base, text):
    (base / ".tt-env.json").write_text(text, encoding="utf-8")
    assert registry.read_marker(base) is None
    assert registry.read_marker(base / "missing") is None


def test_a_marker_that_is_a_link_is_no_marker(base):
    real = base / "real"
    real.mkdir()
    (real / ".tt-env.json").write_text(registry.marker_text("uv", "demo", 1.0), encoding="utf-8")
    other = base / "other"
    other.mkdir()
    try:
        os.symlink(real / ".tt-env.json", other / ".tt-env.json")
    except OSError:
        pytest.skip("this account may not create symbolic links")
    assert registry.read_marker(real) is not None
    assert registry.read_marker(other) is None


# --- listing ----------------------------------------------------------------------------


def test_the_list_is_the_registry_and_the_settings_together(base):
    demo = make_env(base / "envs" / "demo")
    gone = base / "envs" / "gone"
    registry.add("gone", record_for(gone, "conda"))
    use_for("cpu", demo)
    use_for("directml", demo)
    by_hand = base / "by-hand"
    use_for("rocm", by_hand)
    use_for("cuda", by_hand)
    settings.set_value(
        settings.global_config_path(),
        "backends.environments.other",
        {"pixi": "torch", "manifest": str(base / "ws" / "pixi.toml")},
    )

    rows = list_environments()
    assert [row["name"] for row in rows] == ["demo", "gone", "rocm", "other"]
    assert rows[0] == {
        "name": "demo",
        "managed": True,
        "tool": "uv",
        "kind": "venv",
        "location": str(demo),
        "exists": True,
        "python": "3.12",
        "torch": "cpu",
        "created": 1731580000.0,
        "backends": ["cpu", "directml"],
    }
    assert rows[1]["exists"] is False and rows[1]["backends"] == []
    assert (rows[1]["tool"], rows[1]["kind"]) == ("conda", "python")
    # Set up by hand: listed under its backend, with nothing the tracker does not know.
    assert rows[2] == {
        "name": "rocm",
        "managed": False,
        "tool": None,
        "kind": "venv",
        "location": str(by_hand),
        "exists": False,
        "python": None,
        "torch": None,
        "created": None,
        "backends": ["rocm", "cuda"],
    }
    assert rows[3]["kind"] == "pixi" and rows[3]["location"] == str(base / "ws" / "pixi.toml")
    assert rows[3]["exists"] is False
    (base / "ws").mkdir()
    (base / "ws" / "pixi.toml").write_text("", encoding="utf-8")
    assert list_environments()[3]["exists"] is True
    assert all(isinstance(row["exists"], bool) for row in rows)


def test_each_kind_of_environment_exists_when_its_interpreter_or_manifest_does(base):
    for tool, kind in (("venv", "venv"), ("conda", "python"), ("pixi", "pixi")):
        directory = base / tool
        registry.add(tool, record_for(directory, tool))
        row = next(row for row in list_environments() if row["name"] == tool)
        assert row["kind"] == kind and row["exists"] is False and row["location"] == str(directory)
        target = (
            directory / "pixi.toml"
            if tool == "pixi"
            else Path(registry.interpreter_in(tool, str(directory), host_platform()))
        )
        target.parent.mkdir(parents=True)
        target.write_bytes(b"")
        assert next(row for row in list_environments() if row["name"] == tool)["exists"] is True


def test_a_python_version_that_was_not_recorded_is_listed_as_not_known(base):
    """A pixi manifest that was there before decides the Python, so none is written down."""
    registry.add("mine", {**record_for(base / "mine", "pixi"), "python": ""})
    (row,) = list_environments()
    assert row["managed"] is True and row["tool"] == "pixi" and row["python"] is None


def test_a_name_is_looked_up_in_the_registry_first_then_among_the_backends(base):
    demo = make_env(base / "demo")
    use_for("cpu", demo)
    use_for("rocm", base / "by-hand")
    use_for("demo", base / "another")  # a backend that happens to be called like an environment

    found = find("demo")
    assert (found.name, found.managed) == ("demo", True) and found.record["path"] == str(demo)
    # A backend is another name for the environment it uses.
    assert (find("cpu").name, find("cpu").managed) == ("demo", True)
    by_hand = find("rocm")
    assert (by_hand.name, by_hand.managed, by_hand.record) == ("rocm", False, None)
    assert by_hand.entry == {"venv": str(base / "by-hand")}
    assert find("nothing") is None


# --- forgetting -------------------------------------------------------------------------


def test_remove_forgets_the_environment_and_every_setting_that_points_at_it(
    base, tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    demo = make_env(base / "demo")
    other = make_env(base / "other", "other")
    use_for("cpu", demo)
    use_for("cuda", other)
    use_for("rocm", demo, file=project / "tt.local.toml")
    settings.set_value(project / "tt.local.toml", "datasets.mnist", str(base / "mnist"))
    settings.trust_project(project)
    assert set(configured()) == {"cpu", "cuda", "rocm"}

    removal = remove("demo")
    assert (removal.name, removal.managed, removal.forgotten) == ("demo", True, True)
    assert removal.unset == [
        "backends.environments.cpu (global)",
        "backends.environments.rocm (local)",
    ]
    assert removal.deleted == [] and removal.left == []
    assert demo.is_dir(), "without --delete nothing on disk is touched"
    assert list(registry.read()) == ["other"]
    assert configured() == {"cuda": {"venv": str(other)}}
    assert settings.load(refresh=True, quiet=True).get("datasets.mnist") == str(base / "mnist")
    with pytest.raises(LookupError, match="no environment or backend is called demo"):
        remove("demo")


def test_removing_by_backend_removes_the_environment_behind_it(base):
    demo = make_env(base / "demo")
    use_for("cpu", demo)
    use_for("cuda", demo)
    removal = remove("cuda")
    assert removal.name == "demo" and removal.forgotten
    assert configured() == {} and registry.read() == {}


def test_an_environment_set_up_by_hand_is_taken_out_of_the_settings_and_never_deleted(base):
    by_hand = base / "by-hand"
    by_hand.mkdir()
    (by_hand / "precious.txt").write_text("mine", encoding="utf-8")
    (by_hand / ".tt-env.json").write_text(registry.marker_text("uv", "rocm", 1.0), encoding="utf-8")
    use_for("rocm", by_hand)

    with pytest.raises(Refused, match="set up by hand"):
        remove("rocm", delete=True)
    assert configured() == {"rocm": {"venv": str(by_hand)}}, "a refusal changes nothing"

    removal = remove("rocm")
    assert (removal.managed, removal.forgotten) == (False, False)
    assert removal.unset == ["backends.environments.rocm (global)"]
    assert configured() == {} and (by_hand / "precious.txt").is_file()


# --- deleting ---------------------------------------------------------------------------


def test_delete_removes_the_directory_the_tracker_created(base):
    demo = make_env(base / "envs" / "demo")
    use_for("cpu", demo)
    neighbour = base / "envs" / "neighbour"
    neighbour.mkdir()
    removal = remove("demo", delete=True)
    assert removal.deleted == [str(demo)] and removal.left == [] and removal.forgotten
    assert not demo.exists() and neighbour.is_dir()
    assert registry.read() == {} and configured() == {}


def unchanged_after_refusal(name: str, directory: Path, message: str) -> None:
    """`remove --delete` is refused, and neither the disk nor any record has changed."""
    before = sorted(str(path) for path in directory.rglob("*"))
    records = registry.read()
    settings_before = configured()
    with pytest.raises(Refused, match=message):
        remove(name, delete=True)
    assert sorted(str(path) for path in directory.rglob("*")) == before
    assert registry.read() == records and configured() == settings_before


def test_a_directory_without_the_marker_is_not_deleted(base):
    demo = make_env(base / "demo", marker=False)
    use_for("cpu", demo)
    unchanged_after_refusal("demo", demo, "has no .tt-env.json written by the tracker")
    # Not even when something in it claims to be a marker.
    (demo / ".tt-env.json").write_text('{"tool": "uv", "name": "demo"}', encoding="utf-8")
    unchanged_after_refusal("demo", demo, "has no .tt-env.json written by the tracker")


@pytest.mark.parametrize("tool, name", [("uv", "another"), ("venv", "demo"), ("pixi", "demo")])
def test_a_marker_for_another_environment_or_tool_does_not_count(base, tool, name):
    demo = make_env(base / "demo", marker=False)
    (demo / ".tt-env.json").write_text(registry.marker_text(tool, name, 1.0), encoding="utf-8")
    unchanged_after_refusal("demo", demo, "names another environment or tool")


def test_a_link_is_not_deleted_and_neither_is_what_it_points_at(base):
    """A junction on Windows, a symbolic link elsewhere."""
    precious = base / "precious"
    precious.mkdir()
    (precious / "data.bin").write_bytes(b"x" * 10)
    # What the link points at even carries a marker that fits.
    (precious / ".tt-env.json").write_text(
        registry.marker_text("uv", "demo", 1.0), encoding="utf-8"
    )
    spot = base / "envs" / "demo"
    spot.parent.mkdir()
    link(precious, spot)
    registry.add("demo", record_for(spot))

    unchanged_after_refusal("demo", precious, "is a link or a junction, not a directory")
    assert os.path.lexists(spot) and (precious / "data.bin").is_file()


def test_a_directory_reached_through_a_link_is_not_deleted(base):
    """The recorded path had no link in it. If it has one now, it leads somewhere else."""
    elsewhere = base / "elsewhere"
    (elsewhere / "demo").mkdir(parents=True)
    (elsewhere / "demo" / "data.bin").write_bytes(b"x")
    (elsewhere / "demo" / ".tt-env.json").write_text(
        registry.marker_text("uv", "demo", 1.0), encoding="utf-8"
    )
    link(elsewhere, base / "envs")  # the parent the environment was created in is now a link
    registry.add("demo", record_for(base / "envs" / "demo"))

    unchanged_after_refusal("demo", elsewhere, "is now reached through a link or a junction")


def test_only_the_recorded_path_is_deleted(base):
    demo = make_env(base / "demo")
    twin = base / "twin"
    twin.mkdir()
    (twin / "data.bin").write_bytes(b"x")
    (twin / ".tt-env.json").write_text(registry.marker_text("uv", "demo", 1.0), encoding="utf-8")

    for path in (twin, base, demo.parent, demo / "lib", Path(str(demo) + "x")):
        with pytest.raises(Refused, match="is not the path recorded for demo"):
            delete_directory("demo", path)
    with pytest.raises(Refused, match="no environment named nothing is recorded"):
        delete_directory("nothing", demo)
    assert (twin / "data.bin").is_file() and (demo / "lib" / "module.py").is_file()

    assert delete_directory("demo", demo).deleted == [str(demo)]
    assert not demo.exists() and twin.is_dir()


def test_links_inside_the_directory_are_removed_and_never_followed(base):
    precious = base / "precious"
    precious.mkdir()
    (precious / "data.bin").write_bytes(b"x" * 10)
    demo = make_env(base / "demo")
    link(precious, demo / "shortcut")
    link(precious, demo / "lib" / "deeper")
    assert remove("demo", delete=True).deleted == [str(demo)]
    assert not demo.exists()
    assert [entry.name for entry in precious.iterdir()] == ["data.bin"]


def test_read_only_files_do_not_stop_the_delete(base):
    demo = make_env(base / "demo")
    for path in (demo / "lib" / "module.py", demo / "pyvenv.cfg"):
        path.write_text("x", encoding="utf-8")
        path.chmod(stat.S_IREAD)
    assert remove("demo", delete=True).deleted == [str(demo)]
    assert not demo.exists()


def test_a_delete_that_stops_half_way_can_be_run_again(base, monkeypatch):
    demo = make_env(base / "demo")
    use_for("cpu", demo)
    real = registry._remove_tree

    def in_use(path):
        if Path(path).name == "lib":
            raise PermissionError(13, "The process cannot access the file", str(path))
        real(path)

    monkeypatch.setattr(registry, "_remove_tree", in_use)
    with pytest.raises(PermissionError):
        remove("demo", delete=True)
    # The marker goes last, so the directory is still known to be the tracker's.
    assert registry.read_marker(demo) is not None and (demo / "lib").is_dir()
    assert list(registry.read()) == ["demo"] and set(configured()) == {"cpu"}

    monkeypatch.setattr(registry, "_remove_tree", real)
    assert remove("demo", delete=True).deleted == [str(demo)]
    assert not demo.exists() and registry.read() == {}


def test_a_directory_that_is_gone_already_is_simply_forgotten(base):
    registry.add("demo", record_for(base / "demo"))
    removal = remove("demo", delete=True)
    assert removal.missing and removal.forgotten and removal.deleted == []
    assert registry.read() == {}


# --- deleting a pixi environment --------------------------------------------------------


def make_pixi(directory: Path, created_files: tuple[str, ...] = ("pixi.toml", "pixi.lock")) -> Path:
    make_env(directory, tool="pixi", marker=False)
    (directory / ".tt-env.json").write_text(
        registry.marker_text("pixi", "demo", 1.0, created_files), encoding="utf-8"
    )
    (directory / ".pixi" / "envs" / "default").mkdir(parents=True)
    (directory / ".pixi" / "envs" / "default" / "python").write_bytes(b"")
    for name in ("pixi.toml", "pixi.lock", ".gitignore", ".gitattributes"):
        (directory / name).write_text("", encoding="utf-8")
    return directory


def test_pixi_only_the_environment_and_the_files_the_tracker_created_go(base):
    demo = make_pixi(base / "demo")
    removal = remove("demo", delete=True)
    assert removal.deleted == [
        str(demo / ".pixi"),
        str(demo / "pixi.toml"),
        str(demo / "pixi.lock"),
        str(demo / ".tt-env.json"),
    ]
    assert removal.left == []
    assert sorted(entry.name for entry in demo.iterdir()) == [".gitattributes", ".gitignore"]
    assert registry.read() == {}


def test_pixi_in_a_directory_with_other_files_keeps_the_manifest_and_says_so(base):
    demo = make_pixi(base / "demo")
    (demo / "train.py").write_text("print('mine')\n", encoding="utf-8")
    (demo / "data").mkdir()
    removal = remove("demo", delete=True)
    assert removal.deleted == [str(demo / ".pixi"), str(demo / ".tt-env.json")]
    assert removal.left == [
        f"{demo / 'pixi.toml'}: the directory also holds data, train.py",
        f"{demo / 'pixi.lock'}: the directory also holds data, train.py",
    ]
    assert sorted(entry.name for entry in demo.iterdir()) == [
        ".gitattributes",
        ".gitignore",
        "data",
        "pixi.lock",
        "pixi.toml",
        "train.py",
    ]


def test_pixi_a_manifest_that_was_there_before_is_never_deleted(base):
    demo = make_pixi(base / "demo", created_files=())
    removal = remove("demo", delete=True)
    assert removal.deleted == [str(demo / ".pixi"), str(demo / ".tt-env.json")]
    assert removal.left == [
        f"{demo / 'pixi.toml'}: it was there before the environment was created",
        f"{demo / 'pixi.lock'}: it was there before the environment was created",
    ]
    assert (demo / "pixi.toml").is_file() and (demo / "pixi.lock").is_file()


def test_pixi_an_environment_directory_that_is_a_link_is_left(base):
    precious = base / "precious"
    precious.mkdir()
    (precious / "data.bin").write_bytes(b"x")
    demo = make_pixi(base / "demo")
    (demo / ".pixi" / "envs" / "default" / "python").unlink()
    for path in (demo / ".pixi" / "envs" / "default", demo / ".pixi" / "envs", demo / ".pixi"):
        path.rmdir()
    link(precious, demo / ".pixi")
    removal = remove("demo", delete=True)
    assert removal.left == [f"{demo / '.pixi'}: it is a link, not a directory"]
    assert (precious / "data.bin").is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows thing")
def test_a_junction_counts_as_a_link_everywhere(base):
    target = base / "target"
    target.mkdir()
    link(target, base / "junction")
    assert registry.is_real_directory(target) and not registry.is_real_directory(base / "junction")
    info = os.lstat(base / "junction")
    assert stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)


def test_the_launcher_accepts_what_the_registry_records(base):
    for tool, kind in (("uv", "venv"), ("venv", "venv"), ("conda", "python"), ("pixi", "pixi")):
        entry = registry.entry_for(tool, str(base / "demo"), host_platform())
        assert envspec.from_config(entry, base).kind == kind
