"""The model registry: promote, list, get, remove, and the `tt promote/models` commands."""

from __future__ import annotations

import argparse
import getpass
import json
import shutil
import socket
import sys

import pytest

import training_tracker as tt
from training_tracker.launcher import registry_cli
from training_tracker.paths import models_dir
from training_tracker.store import RunReader, registry

# --- helpers -----------------------------------------------------------------


def make_run(steps=(1, 2, 3), losses=None, config=None, project="proj", keep_last=10):
    """Finish a run that saved one checkpoint per step. Returns its reader."""
    run = tt.init(project=project, config=config or {"lr": 0.1, "layers": [1, 2]}, argv=[])
    run.checkpoints.configure(keep_last=keep_last)
    losses = losses or [1.0 / s for s in steps]
    for step, loss in zip(steps, losses, strict=True):
        run.checkpoints.save({"step": step, "blob": "x" * (10 * step)}, step=step,
                             metrics={"loss": loss, "acc": step / 10})  # fmt: skip
    run.finish()
    return RunReader(run.dir)


def make_empty_run():
    run = tt.init(project="proj", argv=[])
    run.finish()
    return RunReader(run.dir)


def keys_at_any_depth(value):
    found = set()
    if isinstance(value, dict):
        for key, child in value.items():
            found.add(key)
            found |= keys_at_any_depth(child)
    elif isinstance(value, list):
        for child in value:
            found |= keys_at_any_depth(child)
    return found


def string_values(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from string_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from string_values(child)
    elif isinstance(value, str):
        yield value


# --- valid_name --------------------------------------------------------------


@pytest.mark.parametrize("name", ["mnist-vae", "a", "m1.v_2", "0abc", "a" * 64])
def test_valid_names(name):
    assert registry.valid_name(name)


@pytest.mark.parametrize(
    "name", ["", "Upper", "../x", "a/b", "-lead", "a" * 65, "a\\b", "a b", ".hidden", "a..b", "x\n"]
)
def test_invalid_names(name):
    assert not registry.valid_name(name)


# --- select_checkpoint -------------------------------------------------------


def test_select_latest(store):
    reader = make_run()
    entry, selected_by = registry.select_checkpoint(reader)
    assert entry["step"] == 3
    assert selected_by == "latest"


def test_select_by_step(store):
    reader = make_run()
    entry, selected_by = registry.select_checkpoint(reader, "2")
    assert entry["step"] == 2
    assert selected_by == "step"


def test_select_by_file_name(store):
    reader = make_run()
    name = reader.checkpoints()[0]["file"]
    entry, selected_by = registry.select_checkpoint(reader, name)
    assert entry["file"] == name
    assert selected_by == "file"


def test_select_best_by_metric_min_and_max(store):
    reader = make_run(steps=(1, 2, 3, 4), losses=[0.9, 0.2, 0.5, 0.7])
    entry, selected_by = registry.select_checkpoint(reader, metric="loss", mode="min")
    assert (entry["step"], selected_by) == (2, "best:loss:min")
    entry, selected_by = registry.select_checkpoint(reader, metric="loss", mode="max")
    assert (entry["step"], selected_by) == (1, "best:loss:max")
    entry, _ = registry.select_checkpoint(reader, metric="acc", mode="max")
    assert entry["step"] == 4


def test_metric_wins_over_checkpoint_argument(store):
    reader = make_run(losses=[0.9, 0.2, 0.5])
    entry, selected_by = registry.select_checkpoint(reader, "1", metric="loss")
    assert entry["step"] == 2
    assert selected_by == "best:loss:min"


def test_select_ignores_checkpoints_without_the_metric(store):
    run = tt.init(project="proj", argv=[])
    run.checkpoints.configure(keep_last=10)
    run.checkpoints.save({"a": 1}, step=1, metrics={"loss": 5.0})
    run.checkpoints.save({"a": 2}, step=2, metrics={})
    run.checkpoints.save({"a": 3}, step=3, metrics={"other": 0.0})
    run.finish()
    entry, _ = registry.select_checkpoint(RunReader(run.dir), metric="loss")
    assert entry["step"] == 1


def test_select_errors(store):
    reader = make_run()
    with pytest.raises(LookupError, match="step 99"):
        registry.select_checkpoint(reader, "99")
    with pytest.raises(LookupError, match="nope.pt"):
        registry.select_checkpoint(reader, "nope.pt")
    with pytest.raises(LookupError, match="nope"):
        registry.select_checkpoint(reader, metric="nope")
    with pytest.raises(ValueError):
        registry.select_checkpoint(reader, metric="loss", mode="avg")
    with pytest.raises(LookupError, match="no checkpoints"):
        registry.select_checkpoint(make_empty_run())


def test_select_reports_a_file_missing_on_disk(store):
    reader = make_run()
    (reader.paths.checkpoints_dir / reader.checkpoints()[-1]["file"]).unlink()
    with pytest.raises(LookupError, match="missing on disk"):
        registry.select_checkpoint(reader)


# --- promote -----------------------------------------------------------------


def test_promote_copies_the_file_and_writes_model_json(store):
    reader = make_run(config={"lr": 0.25, "opt": {"name": "adam"}})
    record = registry.promote(reader, "mnist-vae", note="first try")

    vdir = models_dir() / "mnist-vae" / "v1"
    entry = reader.checkpoints()[-1]
    source = reader.paths.checkpoints_dir / entry["file"]
    copy = vdir / entry["file"]
    assert copy.read_bytes() == source.read_bytes()
    assert sorted(p.name for p in vdir.iterdir()) == sorted([entry["file"], "model.json"])
    assert [p.name for p in (models_dir() / "mnist-vae").iterdir()] == ["v1"]

    on_disk = json.loads((vdir / "model.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(record))
    assert on_disk["name"] == "mnist-vae"
    assert on_disk["version"] == 1
    assert on_disk["note"] == "first try"
    assert on_disk["file"] == entry["file"]
    assert on_disk["size"] == source.stat().st_size
    assert on_disk["sha256"] == entry["sha256"]
    assert on_disk["run_id"] == reader.id
    assert on_disk["run_name"] == reader.meta()["name"]
    assert on_disk["project"] == "proj"
    assert on_disk["step"] == 3
    assert on_disk["metrics"] == entry["metrics"]
    assert on_disk["selected_by"] == "latest"
    assert isinstance(on_disk["created"], float)

    lineage = on_disk["lineage"]
    assert lineage["config"] == reader.config()
    assert lineage["config"]["lr"] == 0.25
    provenance = reader.provenance()
    assert lineage["commit"] == (provenance.get("code") or {}).get("commit")
    assert lineage["dirty"] == (provenance.get("code") or {}).get("dirty")
    assert set(lineage["environment"]) == {"kind", "name", "python", "fingerprint"}
    assert lineage["environment"]["python"] == provenance["environment"]["python"]
    assert lineage["hardware_fingerprint"] == (provenance.get("hardware") or {}).get("fingerprint")
    assert lineage["datasets"] == (provenance.get("datasets") or {})
    assert set(lineage) == {
        "commit", "dirty", "environment", "backend", "framework",
        "hardware_fingerprint", "gpu", "datasets", "config",
    }  # fmt: skip


def test_promote_selection_modes_are_recorded(store):
    reader = make_run(losses=[0.9, 0.2, 0.5])
    assert registry.promote(reader, "m", metric="loss")["step"] == 2
    assert registry.promote(reader, "m", checkpoint="1")["selected_by"] == "step"
    file_name = reader.checkpoints()[0]["file"]
    assert registry.promote(reader, "m", checkpoint=file_name)["selected_by"] == "file"
    assert registry.promote(reader, "m", metric="acc", mode="max")["selected_by"] == (
        "best:acc:max"
    )


def test_promote_appends_a_promoted_event(store):
    reader = make_run()
    before = reader.events()
    record = registry.promote(reader, "mnist-vae")
    registry.promote(reader, "mnist-vae")
    events = reader.events()
    assert events[: len(before)] == before
    promoted = [e for e in events if e["type"] == "promoted"]
    assert len(promoted) == 2
    assert promoted[0]["model"] == "mnist-vae"
    assert promoted[0]["version"] == 1 and promoted[1]["version"] == 2
    assert promoted[0]["file"] == record["file"]
    assert isinstance(promoted[0]["t"], float)
    raw = reader.paths.events.read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw


def test_second_promote_is_v2_and_gaps_are_respected(store):
    reader = make_run()
    assert registry.promote(reader, "m")["version"] == 1
    assert registry.promote(reader, "m")["version"] == 2
    (models_dir() / "m" / "notes").mkdir()  # not a version directory
    (models_dir() / "m" / "v7").mkdir()
    assert registry.promote(reader, "m")["version"] == 8
    assert registry.promote(reader, "other")["version"] == 1


def test_registered_model_survives_deleting_the_run(store):
    reader = make_run()
    registry.promote(reader, "m")
    shutil.rmtree(reader.paths.root)
    model = registry.get_model("m")
    assert (models_dir() / "m" / "v1" / "model.json").is_file()
    from pathlib import Path

    assert Path(model["path"]).is_file()


def test_registry_never_contains_local_provenance(store):
    reader = make_run()
    local = reader.provenance()["local"]
    assert local, "the test needs a provenance['local'] block to be meaningful"
    registry.promote(reader, "m", note="n")
    text = (models_dir() / "m" / "v1" / "model.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert not keys_at_any_depth(data) & {"local", "user", "host", "cwd", "interpreter"}
    # Whole-string comparison: a short user or host name may be a substring of other text.
    forbidden = {str(v) for v in local.values() if isinstance(v, str)}
    forbidden |= {getpass.getuser(), socket.gethostname(), str(reader.paths.root), sys.executable}
    assert not forbidden & set(string_values(data))
    assert str(reader.paths.root) not in text
    assert json.dumps(str(reader.paths.root))[1:-1] not in text


def test_corrupt_source_is_rejected_and_leaves_nothing(store):
    reader = make_run()
    entry = reader.checkpoints()[-1]
    (reader.paths.checkpoints_dir / entry["file"]).write_bytes(b"tampered")
    events_before = reader.paths.events.read_bytes()
    with pytest.raises(ValueError, match="corrupt"):
        registry.promote(reader, "m")
    assert not (models_dir() / "m").exists()
    assert reader.paths.events.read_bytes() == events_before


def test_corrupt_source_leaves_existing_versions_untouched(store):
    reader = make_run()
    registry.promote(reader, "m", checkpoint="1")
    (reader.paths.checkpoints_dir / reader.checkpoints()[-1]["file"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="corrupt"):
        registry.promote(reader, "m")
    assert [p.name for p in (models_dir() / "m").iterdir()] == ["v1"]


def test_promote_validates_name_and_mode(store):
    reader = make_run()
    for bad in ("", "Upper", "../x", "a/b", "-lead", "a" * 65):
        with pytest.raises(ValueError):
            registry.promote(reader, bad)
    with pytest.raises(ValueError):
        registry.promote(reader, "m", mode="median")
    assert not models_dir().exists() or not any(models_dir().iterdir())


def test_promote_lookup_errors_leave_nothing(store):
    reader = make_run()
    with pytest.raises(LookupError):
        registry.promote(reader, "m", checkpoint="99")
    with pytest.raises(LookupError):
        registry.promote(make_empty_run(), "m")
    assert not (models_dir() / "m").exists()


def test_promote_without_a_manifest_hash_still_copies(store):
    reader = make_run()
    manifest = reader.paths.checkpoint_manifest
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        line.pop("sha256", None)
    manifest.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    record = registry.promote(reader, "m")
    source = reader.paths.checkpoints_dir / record["file"]
    assert record["sha256"] and (models_dir() / "m" / "v1" / record["file"]).read_bytes() == (
        source.read_bytes()
    )


# --- list / get / remove -------------------------------------------------------


def test_list_models(store):
    assert registry.list_models() == []
    reader = make_run()
    registry.promote(reader, "zeta")
    registry.promote(reader, "alpha")
    registry.promote(reader, "alpha", checkpoint="1")
    (models_dir() / "Bad Name").mkdir()
    (models_dir() / "empty").mkdir()
    (models_dir() / "stray.txt").write_text("x", encoding="utf-8")
    broken = models_dir() / "alpha" / "v3"
    broken.mkdir()
    (broken / "model.json").write_text("{not json", encoding="utf-8")

    listing = registry.list_models()
    assert [m["name"] for m in listing] == ["alpha", "zeta"]
    assert listing[0]["versions"] == [1, 2]
    assert listing[0]["latest"]["version"] == 2
    assert listing[0]["latest"]["step"] == 1
    assert listing[1]["versions"] == [1]


def test_get_model_latest_and_explicit(store):
    reader = make_run()
    registry.promote(reader, "m", checkpoint="1")
    registry.promote(reader, "m", checkpoint="3")
    latest = registry.get_model("m")
    assert latest["version"] == 2 and latest["step"] == 3
    first = registry.get_model("m", 1)
    assert first["version"] == 1 and first["step"] == 1
    from pathlib import Path

    for model in (latest, first):
        path = Path(model["path"])
        assert path.is_absolute() and path.is_file() and path.name == model["file"]
    assert Path(first["path"]).parent.name == "v1"


def test_get_model_unknown_name_or_version(store):
    reader = make_run()
    registry.promote(reader, "m")
    with pytest.raises(LookupError):
        registry.get_model("nope")
    with pytest.raises(LookupError):
        registry.get_model("m", 5)
    with pytest.raises(LookupError):
        registry.get_model("../m")


def test_remove_one_version_then_all(store):
    reader = make_run()
    for _ in range(3):
        registry.promote(reader, "m")
    assert registry.remove_model("m", 2) == 1
    assert registry.list_models()[0]["versions"] == [1, 3]
    assert not (models_dir() / "m" / "v2").exists()
    with pytest.raises(LookupError):
        registry.remove_model("m", 2)
    assert registry.remove_model("m") == 2
    assert not (models_dir() / "m").exists()
    with pytest.raises(LookupError):
        registry.remove_model("m")


def test_removing_the_last_version_removes_the_directory(store):
    reader = make_run()
    registry.promote(reader, "m")
    registry.promote(reader, "keep")
    assert registry.remove_model("m", 1) == 1
    assert not (models_dir() / "m").exists()
    assert (models_dir() / "keep" / "v1").is_dir()


def test_removing_a_model_does_not_touch_the_run(store):
    reader = make_run()
    registry.promote(reader, "m")
    registry.remove_model("m")
    assert reader.checkpoints()
    assert (reader.paths.checkpoints_dir / reader.checkpoints()[-1]["file"]).is_file()


# --- command line --------------------------------------------------------------


def run_cli(argv):
    parser = argparse.ArgumentParser(prog="tt")
    sub = parser.add_subparsers(dest="cmd", required=True)
    registry_cli.register(sub)
    args = parser.parse_args(argv)
    return args.func(args)


def test_cli_promote_prints_name_version_run_step_and_path(store, capsys):
    reader = make_run()
    assert run_cli(["promote", reader.id, "--as", "mnist-vae"]) == 0
    first, second, *rest = capsys.readouterr().out.splitlines()
    assert rest == []
    assert first == f"registered mnist-vae v1 from run {reader.id} step 3"
    assert second == registry.get_model("mnist-vae")["path"]
    assert run_cli(["promote", "latest", "--as", "mnist-vae", "--checkpoint", "2",
                    "--note", "step two"]) == 0  # fmt: skip
    assert capsys.readouterr().out.splitlines()[0].startswith("registered mnist-vae v2 ")
    assert registry.get_model("mnist-vae", 2)["note"] == "step two"


def test_cli_promote_by_metric(store, capsys):
    reader = make_run(losses=[0.9, 0.2, 0.5])
    assert run_cli(["promote", reader.id, "--as", "m", "--metric", "loss"]) == 0
    assert "step 2" in capsys.readouterr().out.splitlines()[0]
    assert run_cli(["promote", reader.id, "--as", "m", "--metric", "loss", "--mode", "max"]) == 0
    assert "step 1" in capsys.readouterr().out.splitlines()[0]
    assert registry.get_model("m")["selected_by"] == "best:loss:max"


def test_cli_models_table_and_per_name_view(store, capsys):
    assert run_cli(["models"]) == 0
    assert capsys.readouterr().out.strip() == "no models registered"

    reader = make_run(losses=[0.9, 0.2, 0.5])
    run_cli(["promote", reader.id, "--as", "mnist-vae", "--checkpoint", "1", "--note", "baseline"])
    run_cli(["promote", reader.id, "--as", "mnist-vae"])
    run_cli(["promote", reader.id, "--as", "other"])
    capsys.readouterr()

    assert run_cli(["models"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["NAME", "VERSIONS", "LATEST", "STEP", "RUN", "BACKEND", "CREATED"]
    rows = {line.split()[0]: line.split() for line in lines[2:]}
    assert set(rows) == {"mnist-vae", "other"}
    assert rows["mnist-vae"][1:5] == ["2", "v2", "3", reader.id[-9:]]
    assert rows["other"][1:3] == ["1", "v1"]

    assert run_cli(["models", "mnist-vae"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].split()[:7] == [
        "VERSION", "STEP", "RUN", "BACKEND", "FRAMEWORK", "COMMIT", "CREATED",
    ]  # fmt: skip
    assert lines[2].split()[:2] == ["v1", "1"]
    assert lines[3].split()[:2] == ["v2", "3"]
    assert "loss=0.9" in lines[2] and "acc=0.1" in lines[2]
    assert "loss=0.5" in lines[3]
    assert "baseline" in lines[-1]
    assert sum("note" in line for line in lines) == 1  # only versions with a note


def test_cli_models_commit_column_marks_dirty(store, capsys):
    reader = make_run()
    run_cli(["promote", reader.id, "--as", "m"])
    path = models_dir() / "m" / "v1" / "model.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["lineage"].update(commit="0123456789abcdef", dirty=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    run_cli(["models", "m"])
    assert "0123456789+" in capsys.readouterr().out


def test_cli_models_json(store, capsys):
    reader = make_run()
    run_cli(["promote", reader.id, "--as", "m"])
    run_cli(["promote", reader.id, "--as", "m", "--checkpoint", "1"])
    capsys.readouterr()

    run_cli(["models", "--json"])
    listing = json.loads(capsys.readouterr().out)
    assert [m["name"] for m in listing] == ["m"]
    assert listing[0]["versions"] == [1, 2]
    assert listing[0]["latest"]["version"] == 2

    run_cli(["models", "m", "--json"])
    versions = json.loads(capsys.readouterr().out)
    assert [v["version"] for v in versions] == [1, 2]
    assert all("path" in v and "lineage" in v for v in versions)


def test_cli_models_unknown_name_is_a_clean_exit(store):
    with pytest.raises(SystemExit) as info:
        run_cli(["models", "nope"])
    assert str(info.value.code).startswith("tt models: ")


def test_cli_models_rm_requires_yes(store, capsys):
    reader = make_run()
    run_cli(["promote", reader.id, "--as", "m"])
    capsys.readouterr()
    assert run_cli(["models-rm", "m"]) == 1
    assert "--yes" in capsys.readouterr().err
    assert run_cli(["models-rm", "m", "--version", "1"]) == 1
    assert registry.get_model("m")["version"] == 1


def test_cli_models_rm_with_yes(store, capsys):
    reader = make_run()
    for _ in range(3):
        run_cli(["promote", reader.id, "--as", "m"])
    capsys.readouterr()
    assert run_cli(["models-rm", "m", "--version", "2", "--yes"]) == 0
    assert registry.list_models()[0]["versions"] == [1, 3]
    assert run_cli(["models-rm", "m", "--yes"]) == 0
    assert "removed 2 version(s)" in capsys.readouterr().out
    assert registry.list_models() == []


def test_cli_models_rm_unknown_is_a_clean_exit(store):
    with pytest.raises(SystemExit) as info:
        run_cli(["models-rm", "nope", "--yes"])
    assert str(info.value.code).startswith("tt models-rm: ")
    reader = make_run()
    run_cli(["promote", reader.id, "--as", "m"])
    with pytest.raises(SystemExit) as info:
        run_cli(["models-rm", "m", "--version", "9", "--yes"])
    assert str(info.value.code).startswith("tt models-rm: ")
    assert registry.get_model("m")["version"] == 1


def test_cli_promote_errors_are_clean_exits(store):
    reader = make_run()
    with pytest.raises(SystemExit) as info:
        run_cli(["promote", "no-such-run", "--as", "m"])
    assert isinstance(info.value.code, str) and "no-such-run" in info.value.code

    with pytest.raises(SystemExit) as info:
        run_cli(["promote", reader.id, "--as", "m", "--checkpoint", "99"])
    assert str(info.value.code).startswith("tt promote: ")

    with pytest.raises(SystemExit) as info:
        run_cli(["promote", reader.id, "--as", "m", "--checkpoint", "nope.pt"])
    assert str(info.value.code).startswith("tt promote: ")

    with pytest.raises(SystemExit) as info:
        run_cli(["promote", reader.id, "--as", "m", "--metric", "nope"])
    assert str(info.value.code).startswith("tt promote: ")

    with pytest.raises(SystemExit) as info:
        run_cli(["promote", reader.id, "--as", "Bad/Name"])
    assert str(info.value.code).startswith("tt promote: ")
    assert registry.list_models() == []


def test_cli_promote_with_no_checkpoints_is_a_clean_exit(store):
    reader = make_empty_run()
    with pytest.raises(SystemExit) as info:
        run_cli(["promote", reader.id, "--as", "m"])
    assert "no checkpoints" in str(info.value.code)
