"""Traceability: lineage, hash lookup, verification, reproduction checks."""

from __future__ import annotations

import argparse
import json
import shutil
import types
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker._util import atomic_write_json
from training_tracker.launcher import trace_cli
from training_tracker.settings import global_config_path
from training_tracker.store import RunReader, lineage, registry
from training_tracker.store.analysis import list_results, load_result, save_result


def _run(name, steps=(1, 2), **kwargs):
    run = tt.init(project="p", name=name, config={"lr": 0.1}, argv=[], **kwargs)
    for step in steps:
        run.checkpoints.save({"w": [step, name]}, step=step, metrics={"val/loss": 1.0 / step})
    return run


def _checkpoint(reader, step):
    """Use the actual saved extension, which depends on whether torch is loaded."""
    return next(reader.paths.checkpoints_dir.glob(f"step-{step:09d}.*"))


def _chain():
    """pretrain -> registered model -> finetune -> distil (which also names a teacher)."""
    pretrain = _run("pretrain")
    pretrain.finish()
    registry.promote(RunReader(pretrain.dir), "base")

    finetune = _run("finetune")
    model_path = finetune.use_model("base")
    assert model_path.is_file()
    finetune.finish()

    distil = _run("distil")
    distil.use_checkpoint(_checkpoint(RunReader(finetune.dir), 2))
    distil.use_run("pretrain", role="teacher")
    distil.finish()
    return RunReader(pretrain.dir), RunReader(finetune.dir), RunReader(distil.dir)


def test_declared_inputs_are_recorded_with_hashes(store):
    pretrain, finetune, distil = _chain()
    (model_input,) = lineage.declared_inputs(finetune)
    assert model_input["type"] == "model" and model_input["name"] == "base"
    assert model_input["version"] == 1 and model_input["source_run"] == pretrain.id
    checkpoint_input, run_input = lineage.declared_inputs(distil)
    assert checkpoint_input["type"] == "checkpoint"
    assert checkpoint_input["source_run"] == finetune.id, "the path is inside that run"
    assert len(checkpoint_input["sha256"]) == 64
    assert run_input == {**run_input, "type": "run", "run_id": pretrain.id, "role": "teacher"}


def test_parents_children_and_ancestry(store):
    pretrain, finetune, distil = _chain()
    (parent,) = lineage.parents(finetune)
    assert (parent["type"], parent["name"], parent["version"]) == ("model", "base", 1)
    assert parent["run_id"] == pretrain.id, "a model leads back to the run that produced it"

    distil_parents = {(p["type"], p.get("id"), p["via"]) for p in lineage.parents(distil)}
    assert distil_parents == {
        ("run", finetune.id, "used checkpoint"),
        ("run", pretrain.id, "teacher"),
    }
    assert {c["id"] for c in lineage.children(pretrain)} == {finetune.id, distil.id}
    assert [c["id"] for c in lineage.children(finetune)] == [distil.id]
    assert lineage.children(distil) == []

    tree = lineage.ancestry(distil)
    via_finetune = next(p for p in tree["parents"] if p.get("id") == finetune.id)
    model = via_finetune["parents"][0]
    assert model["type"] == "model" and model["from_run"]["id"] == pretrain.id
    assert json.dumps(tree).count(distil.id) == 1


def test_outputs_include_models_and_analyses(store):
    pretrain, _, _ = _chain()
    save_result(pretrain.paths.root, "sharpness", "sharpness-step2", {"loss": 1.0})
    out = lineage.outputs(pretrain)
    assert [c["step"] for c in out["checkpoints"]] == [1, 2]
    assert [(m["name"], m["version"]) for m in out["models"]] == [("base", 1)]
    assert [a["name"] for a in out["analyses"]] == ["sharpness-step2"]


def test_a_deleted_parent_is_reported_as_missing_not_an_error(store):
    pretrain, finetune, distil = _chain()
    shutil.rmtree(finetune.paths.root)
    missing = next(p for p in lineage.parents(distil) if p.get("id") == finetune.id)
    assert missing["missing"] is True
    lineage.ancestry(distil)  # must not raise
    # The registered model keeps its own copy, so finetune's parent is still traceable
    # even after the pretraining run is gone.
    shutil.rmtree(pretrain.paths.root)
    assert registry.get_model("base")["run_id"] == pretrain.id


def test_find_a_file_by_hash_or_path(store, tmp_path):
    pretrain, finetune, _ = _chain()
    checkpoint = _checkpoint(pretrain, 2)
    digest = lineage.source_of_file(checkpoint)["sha256"]
    hits = lineage.find_hash(digest)
    assert {h["where"] for h in hits} == {"checkpoint", "model"}, "the run and the registry copy"

    copy = tmp_path / "renamed-somewhere-else.bin"
    shutil.copy(checkpoint, copy)
    described = lineage.source_of_file(copy)
    assert described["source_run"] == pretrain.id, "found by content, not by name or location"
    assert lineage.resolve(str(copy))["hits"] == hits
    assert lineage.resolve(digest)["kind"] == "file"
    assert lineage.resolve("0" * 64)["hits"] == []
    assert lineage.resolve("model:base")["model"]["version"] == 1
    assert lineage.resolve("model:base:v1")["kind"] == "model"
    assert lineage.resolve("finetune")["reader"].id == finetune.id
    with pytest.raises(LookupError):
        lineage.resolve("model:nope")


def test_verify_detects_tampering_and_missing_files(store):
    pretrain, _, _ = _chain()
    assert lineage.verify(pretrain) == {
        "run_id": pretrain.id,
        "files_checked": 3,
        "problems": [],
        "ok": True,
    }  # fmt: skip  (two checkpoints and the registry copy)

    checkpoint = _checkpoint(pretrain, 1)
    checkpoint.write_bytes(b"tampered")
    _checkpoint(pretrain, 2).unlink()
    model_file = Path(registry.get_model("base", 1)["path"])
    model_file.write_bytes(b"also tampered")
    result = lineage.verify(pretrain)
    assert not result["ok"]
    text = "\n".join(result["problems"])
    assert f"{checkpoint.name}: size is 8 bytes, recorded as" in text
    assert "model base v1: registry copy differs" in text


def test_verify_reports_a_checkpoint_removed_behind_the_manifests_back(store):
    run = _run("solo")
    run.finish()
    reader = RunReader(run.dir)
    # `checkpoints()` only lists files that exist, so a deleted file simply
    # disappears from the listing. Artifacts are listed from the manifest.
    artifact = reader.paths.artifacts_dir / "note.txt"
    artifact.write_text("x", encoding="utf-8")
    run2 = tt.init(project="p", name="with-artifact", argv=[])
    logged = run2.log_artifact(artifact)
    run2.finish()
    logged.unlink()
    result = lineage.verify(RunReader(run2.dir))
    assert result["problems"] == ["artifact note.txt: recorded but missing"]


def test_reproduce_reports_same_differs_and_unknown(store, tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.bin").write_bytes(b"12345")
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text(f'[datasets]\ntoy = "{data.as_posix()}"\n', encoding="utf-8")

    base = _run("base-run")
    base.finish()
    registry.promote(RunReader(base.dir), "m")
    run = _run("child")
    run.dataset("toy")
    run.use_model("m")
    tt.seed_everything(3)
    run.finish()
    reader = RunReader(run.dir)

    result = lineage.reproduce(reader, cwd=tmp_path)
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["dataset toy"]["status"] == "same"
    assert checks["hardware fingerprint"]["status"] == "same"
    assert checks["model m v1"]["status"] == "same"
    assert checks["environment"]["status"] == "unknown", "the environment is not started"
    assert result["seed"] == 3 and result["command"][:2] == ["tt", "run"]

    (data / "b.bin").write_bytes(b"new file")  # the dataset changed
    registry.promote(RunReader(base.dir), "m", checkpoint="1")  # and a newer model exists
    result = lineage.reproduce(reader, cwd=tmp_path)
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["dataset toy"]["status"] == "differs"
    assert checks["model m v1"]["status"] == "same", "the version that was used is unchanged"
    newer = checks["latest version of m"]
    assert newer["status"] == "differs" and (newer["recorded"], newer["current"]) == (1, 2)
    assert "model:m:v1" in newer["note"]
    assert result["reproducible"] is False


def test_reproducing_names_the_patch_only_where_the_run_holds_it(store, tmp_path):
    def dirty_run(suffix, **code):
        root = tmp_path / f"20260101-000000-{suffix}"
        atomic_write_json(root / "run.json", {"name": suffix, "project": "p"})
        atomic_write_json(root / "status.json", {"state": "finished"})
        code = {"available": True, "commit": "a" * 40, "dirty": True, **code}
        atomic_write_json(root / "provenance.json", {"code": code})
        return RunReader(root)

    def note(reader):
        checks = lineage.reproduce(reader, cwd=tmp_path)["checks"]
        return next(check["note"] for check in checks if check["name"] == "uncommitted changes")

    saved = dirty_run("aaaa")
    saved.paths.artifacts_dir.mkdir()
    (saved.paths.artifacts_dir / "dirty.patch").write_text("diff\n", encoding="utf-8")
    # Untracked files only, a patch over 5 MB, capture.git_patch off or an import without
    # --include-patch: dirty, and no patch.
    unsaved = dirty_run("bbbb", patch_omitted="larger than 5 MB")
    reported = dirty_run("cccc", source="launcher")
    assert note(saved) == "the run had uncommitted changes; they are saved as artifacts/dirty.patch"
    assert note(unsaved) == "the run had uncommitted changes; no patch of them was saved"
    assert note(reported) == (
        "the launching machine reported uncommitted changes; no patch of them was saved"
    )
    assert [lineage.patch_saved(r) for r in (saved, unsaved, reported)] == [True, False, False]


@pytest.mark.parametrize(
    ("launch", "provenance"),
    [
        ({"cwd": 7}, {}),
        ({"environment": "x"}, {"environment": {"kind": "pixi"}}),
        ({}, {"local": "x"}),
        ({}, {"environment": {"kind": "pixi", "launched_as": {"manifest": 7}}}),
    ],
    ids=["cwd_number", "launched_as_text", "local_text", "manifest_number"],
)
def test_reproducing_reads_a_directory_and_environment_of_other_types(
    store, tmp_path, monkeypatch, launch, provenance
):
    """A run of this machine's own is reproduced where it recorded, if that can be read."""
    root = tmp_path / "20260101-000000-aaaa"
    atomic_write_json(root / "run.json", {"name": "local", "project": "p"})
    atomic_write_json(root / "status.json", {"state": "finished"})
    atomic_write_json(root / "launch.json", launch)
    atomic_write_json(root / "provenance.json", provenance)
    monkeypatch.chdir(tmp_path)  # where git is asked when no directory can be read
    checks = {check["name"]: check for check in lineage.reproduce(RunReader(root))["checks"]}
    assert checks["environment"]["status"] == "unknown"


@pytest.mark.parametrize(
    ("launch", "backend"),
    [({"cwd": 7}, None), ({}, "x"), ({}, {"backend": 7})],
    ids=["cwd_number", "backend_text", "backend_name_number"],
)
def test_analyzing_reads_a_directory_and_backend_of_other_types(
    store, tmp_path, monkeypatch, launch, backend
):
    """A spec is looked for where the run recorded, and the run's backend used, if readable."""
    run = _run("local")
    run.finish()
    reader = RunReader(run.dir)
    atomic_write_json(reader.paths.launch_json, launch)
    if backend is not None:
        atomic_write_json(reader.paths.provenance_json, {**reader.provenance(), "backend": backend})
    monkeypatch.chdir(tmp_path)
    started = []
    monkeypatch.setattr(
        trace_cli.subprocess,
        "run",
        lambda argv, **kwargs: started.append(kwargs) or types.SimpleNamespace(returncode=0),
    )
    with pytest.raises(SystemExit, match="no spec file"):
        _cli("analyze", reader.id, "--spec", "spec.py", "--yes")
    Path("spec.py").write_text("def build(request):\n    return None\n", encoding="utf-8")
    assert _cli("analyze", reader.id, "--spec", "spec.py", "--yes") == 0
    assert started[-1]["env"].get("TT_BACKEND") is None


# --- analysis result storage (stdlib part) -----------------------------------


def test_analysis_results_round_trip_and_never_overwrite(store, tmp_path):
    run_dir = tmp_path / "run"
    first = save_result(run_dir, "sharpness", "sharp", {"v": float("nan"), "t": (1, 2)}, step=3)
    second = save_result(run_dir, "sharpness", "sharp", {"v": 2.0})
    assert (first["name"], second["name"]) == ("sharp", "sharp-2")
    assert first["data"] == {"v": None, "t": [1, 2]}, "JSON-safe: NaN becomes null"
    assert [r["name"] for r in list_results(run_dir)] == ["sharp", "sharp-2"]
    assert load_result(run_dir, "sharp")["step"] == 3
    assert load_result(run_dir, "../escape") is None
    with pytest.raises(ValueError):
        save_result(run_dir, "x", "bad/name", {})

    (run_dir / "analysis" / "sharp.json").unlink()
    assert [r["name"] for r in list_results(run_dir)] == ["sharp-2"], "deleted results drop out"


def test_tt_analyses_prints_the_numbers_of_the_results_it_is_given(store, capsys):
    from training_tracker.launcher.cli import main

    run = tt.init(project="p", argv=[])
    run.finish()
    save_result(run.dir, "sharpness", "sharpness-step2", {"loss": float("inf"), "trace": 2.5})
    report = {
        "summary": "Removing 1 unit changed the metric.",
        "blocks": [
            {"type": "tiles", "items": [{"label": "Original metric", "value": 0.5}]},
            {"type": "table", "columns": ["Removed", "Change"], "rows": [["unit 4", -0.25]]},
        ],
    }
    save_result(run.dir, "report", "ablation-enc1-step2", report)

    assert main(["analyses", run.id]) == 0
    assert "Original metric" not in capsys.readouterr().out, "with no name it is the list"
    assert main(["analyses", run.id, "ablation", "sharpness-step2"]) == 0
    text = capsys.readouterr().out
    assert "Removing 1 unit changed the metric." in text and "Original metric = 0.5" in text
    assert "unit 4" in text and "-0.25" in text and "trace = 2.5" in text

    assert main(["analyses", run.id, "ablation", "--json"]) == 0
    (record,) = json.loads(capsys.readouterr().out)
    assert record["name"] == "ablation-enc1-step2" and record["data"] == report
    with pytest.raises(SystemExit, match="has no analysis named landscape"):
        main(["analyses", run.id, "landscape"])

    # The names `tt analyze --what` takes find their results, and so does a kind.
    save_result(run.dir, "report", "dead-units-enc1-step2", {"summary": "None is dead."})
    save_result(run.dir, "attribution", "attr-saliency-step2", {"method": "saliency"})
    assert main(["analyses", run.id, "dead_units", "attribution", "--json"]) == 0
    found = [record["name"] for record in json.loads(capsys.readouterr().out)]
    assert found == ["dead-units-enc1-step2", "attr-saliency-step2"]
    # An attribution result is named after its method, which for SHAP is the `--what` name.
    save_result(run.dir, "attribution", "attr-kernel-shap-step2", {"method": "kernel_shap"})
    save_result(run.dir, "embedding_2d", "m-phate-time-step2", {"method": "m_phate"})
    assert main(["analyses", run.id, "kernel_shap", "m_phate", "--json"]) == 0
    found = [record["name"] for record in json.loads(capsys.readouterr().out)]
    assert found == ["attr-kernel-shap-step2", "m-phate-time-step2"]


def test_analysis_images_are_written_as_png(store, tmp_path):
    from training_tracker.store.analysis import encode_png

    png = encode_png(2, 2, bytes([0, 64, 128, 255]))
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError):
        encode_png(2, 2, b"\x00" * 5)
    record = save_result(tmp_path / "run", "attribution", "attr", {}, images={"overlay-0": png})
    assert record["images"] == ["analysis/attr/overlay-0.png"]
    assert (
        tmp_path / "run" / "artifacts" / "analysis" / "attr" / "overlay-0.png"
    ).read_bytes() == png


# --- command line ------------------------------------------------------------


def _cli(*argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    trace_cli.register(sub)
    args = parser.parse_args(list(argv))
    return args.func(args)


def test_cli_trace_verify_repro(store, capsys):
    pretrain, finetune, distil = _chain()
    assert _cli("trace", "distil") == 0
    out = capsys.readouterr().out
    assert "built from" in out and "finetune" in out and "model base v1" in out
    assert "teacher" in out and "produced" in out

    assert _cli("trace", "pretrain") == 0
    out = capsys.readouterr().out
    assert "used by" in out and "finetune" in out and "model base v1" in out

    assert _cli("trace", "model:base") == 0
    assert "pretrain" in capsys.readouterr().out

    digest = lineage.source_of_file(_checkpoint(pretrain, 2))["sha256"]
    assert _cli("trace", digest) == 0
    assert "model base v1" in capsys.readouterr().out
    assert _cli("trace", "f" * 64) == 1, "an unknown hash is a non-zero exit"
    capsys.readouterr()

    assert _cli("verify", "pretrain") == 0
    assert "ok" in capsys.readouterr().out
    _checkpoint(pretrain, 1).write_bytes(b"x")
    assert _cli("verify", "pretrain") == 1
    assert "size is 1 bytes, recorded as" in capsys.readouterr().out

    _cli("repro", "finetune", "--json")
    payload = json.loads(capsys.readouterr().out)
    assert {c["name"] for c in payload["checks"]} >= {"hardware fingerprint", "model base v1"}

    with pytest.raises(SystemExit, match="tt trace"):
        _cli("trace", "no-such-run")


def test_lineage_with_torch_already_loaded(store):
    pytest.importorskip("torch")
    pretrain, finetune, distil = _chain()
    assert _checkpoint(pretrain, 2).suffix == ".pt"
    assert lineage.verify(pretrain)["ok"]
    assert lineage.declared_inputs(distil)[0]["source_run"] == finetune.id


def test_verify_does_not_call_a_checkpoint_missing_when_a_pull_left_it_behind(store, capsys):
    """`tt pull` copies checkpoints only when asked, so their absence is not damage."""
    import json

    from training_tracker.launcher.cli import main

    run = _run("pulled")
    run.finish()
    reader = RunReader(run.dir)
    assert reader.checkpoints(), "the fixture run saves a checkpoint"
    for entry in reader.checkpoints():
        (reader.paths.checkpoints_dir / entry["file"]).unlink()
    assert not lineage.verify(RunReader(run.dir))["ok"]  # a local run: this is damage

    # The mark `tt pull` leaves on a run it copied (a run made by the SDK alone has no file).
    reader.paths.launch_json.write_text(
        json.dumps({"imported": True, "pulled_from": "lab"}), encoding="utf-8"
    )
    result = lineage.verify(RunReader(run.dir))
    assert result["ok"] and result["problems"] == []
    assert result["pulled_from"] == "lab" and len(result["not_pulled"]) >= 1
    assert main(["verify", reader.id]) == 0
    text = capsys.readouterr().out
    assert "not copied by the pull" in text and "tt pull --checkpoints" in text
