"""Eight CPU records test which training failures the read tools make observable."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

from training_tracker import settings
from training_tracker.launcher import cli
from training_tracker.launcher.read_cli import json_document
from training_tracker.sdk.run import active_run
from training_tracker.store import RunReader
from training_tracker.store.diagnose import diagnose

torch = pytest.importorskip("torch")

SCRIPT = Path(__file__).parent / "fixtures" / "flawed_runs" / "train.py"


@pytest.fixture(scope="module")
def flawed_runs(tmp_path_factory):
    home = tmp_path_factory.mktemp("flawed-runs")
    spec = importlib.util.spec_from_file_location("flawed_train", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = {
        "a": {},
        "b": {"lr": 8.0},
        "c": {"train_size": 96, "hidden": 512, "epochs": 80, "label_noise": 0.35, "lr": 0.1},
        "d": {"lr": 0.000001},
        "e": {"data_delay_ms": 25, "epochs": 6},
        "f": {"break_at_epoch": 4},
        "g": {"task": "regression", "target_scale": 2000, "lr": 0.01},
        "h": {"task": "regression", "target_scale": 1.0, "lr": 0.01},
    }
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = time.perf_counter()
    readers = {}
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("TT_HOME", str(home))
            patch.setenv("TT_CONFIG_DIR", str(home / "config"))
            patch.setenv("TT_PROJECT_DIR", "")
            for key in (
                "TT_RUN_DIR",
                "TT_RESUME",
                "TT_RESUME_FROM",
                "TT_SUPERVISED",
                "TT_STRICT_DEVICE",
                "TT_EPOCH_BUDGET",
            ):
                patch.delenv(key, raising=False)
            patch.setenv("TT_BACKEND", "cpu")
            patch.chdir(home)
            (home / "config").mkdir()
            (home / "config" / "config.toml").write_text(
                "[capture]\ntelemetry = false\nhost_details = false\n",
                encoding="utf-8",
                newline="\n",
            )
            settings._forget()
            patch.setattr(
                "training_tracker.probes.provenance.capture",
                lambda **kw: (
                    {"command": {"entry": "train.py"}, "hardware": {}, "settings": {}},
                    None,
                ),
            )
            patch.setattr("training_tracker.torch.system_info", lambda: {"cpu": "Test CPU"})
            patch.setattr(sys, "excepthook", lambda *args: None)
            for name, overrides in cases.items():
                directory = home / "runs" / f"20260101-00000{len(readers)}-{name * 4}"
                directory.mkdir(parents=True)
                (directory / "launch.json").write_text(
                    json.dumps({"command": ["python", "train.py"]}), encoding="utf-8", newline="\n"
                )
                patch.setenv("TT_RUN_DIR", str(directory))
                config = {"train_size": 1024, "val_size": 512, "dim": 16, **overrides}
                patch.setattr(sys, "argv", ["train.py", *[f"{k}={v}" for k, v in config.items()]])
                try:
                    module.main()
                except RuntimeError:
                    if name != "f":
                        raise
                    # Match an unhandled script failure without letting it escape pytest.
                    sys.excepthook(*sys.exc_info())
                    active_run().finish()
                readers[name] = RunReader(directory)
            documents = {name: diagnose(reader) for name, reader in readers.items()}
            elapsed = time.perf_counter() - started
            print(f"Eight flawed runs generated in {elapsed:.2f}s")
            yield readers, documents
    finally:
        run = active_run()
        if run is not None:
            run.finish()
        torch.set_num_threads(previous_threads)
        settings._forget()


def metric(flawed_runs, name, key):
    return flawed_runs[1][name]["declared"]["metrics"][key]


def test_a_healthy_classifier(flawed_runs):
    doc = flawed_runs[1]["a"]
    assert doc["completion"]["state"] == "finished"
    assert doc["numbers"]["nonfinite"] == []
    accuracy = metric(flawed_runs, "a", doc["declared"]["primary"])
    assert 0.6 < accuracy["last"]["value"] < 0.95
    assert accuracy["last"]["value"] > accuracy["first"]["value"] + 0.2
    assert abs(accuracy["last_minus_best"]) < 0.1


def test_b_high_learning_rate(flawed_runs):
    doc = flawed_runs[1]["b"]
    assert doc["completion"]["state"] == "finished"
    assert doc["numbers"]["nonfinite"] == []
    accuracy = metric(flawed_runs, "b", "val/accuracy")
    assert 0.03 < accuracy["first"]["value"] < 0.2
    assert 0.03 < accuracy["last"]["value"] < 0.2
    assert accuracy["best"]["value"] < 0.22
    assert metric(flawed_runs, "b", "val/loss")["last"]["value"] > 2


def test_c_overfit(flawed_runs):
    loss = metric(flawed_runs, "c", "val/loss")
    assert loss["best"]["step"] < loss["last"]["step"] / 3
    assert loss["last_minus_best"] > 0.5
    assert metric(flawed_runs, "c", "train/accuracy")["last"]["value"] > 0.98


def test_d_flat_loss(flawed_runs):
    loss = metric(flawed_runs, "d", "val/loss")
    assert abs(loss["last"]["value"] - loss["first"]["value"]) < 0.01


def test_e_slow_data(flawed_runs):
    section = flawed_runs[1]["e"]["step_time"]
    assert section["recorded"]
    fact = next(f for f in section["facts"] if f["id"] == "step_time")
    assert fact["profiled_steps"] > 0
    assert fact["shares"]["data"] > 0.85


def test_f_crash(flawed_runs, capsys):
    reader = flawed_runs[0]["f"]
    doc = flawed_runs[1]["f"]
    assert doc["completion"]["state"] == "failed"
    assert doc["completion"]["failure"]["type"] == "RuntimeError"
    assert "shapes cannot be multiplied" in doc["completion"]["failure"]["message"]
    location = next(f for f in doc["completion"]["facts"] if f["id"] == "failure_location")
    assert Path(location["frame"]["file"]).name == "train.py"
    assert location["frame"]["function"] == "main"
    assert cli.main(["logs", reader.id, "--traceback", "--json"]) == 0
    logged = json.loads(capsys.readouterr().out)
    assert "RuntimeError" in logged["traceback"]
    assert "shapes cannot be multiplied" in logged["traceback"]
    assert Path(logged["frame"]["file"]).name == "train.py"
    assert logged["frame"]["function"] == "main"


def test_g_nonfinite(flawed_runs):
    found = flawed_runs[1]["g"]["numbers"]["nonfinite"]
    loss = next(f for f in found if f["metric"] == "train/loss")
    assert 0 < loss["first_step"] < 16
    assert loss["count"] > 0


def test_h_healthy_regression(flawed_runs):
    doc = flawed_runs[1]["h"]
    assert doc["completion"]["state"] == "finished"
    assert doc["numbers"]["nonfinite"] == []
    mae = metric(flawed_runs, "h", doc["declared"]["primary"])
    assert mae["last"]["value"] < mae["first"]["value"] * 0.7


def test_documents_are_strict_json_and_give_no_verdict(flawed_runs):
    def check(value):
        if isinstance(value, dict):
            assert not (
                {"cause", "advice", "verdict", "diagnosis", "recommendation"} & value.keys()
            )
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)

    def reject_constant(value):
        raise AssertionError(f"Not strict JSON: {value}")

    for doc in flawed_runs[1].values():
        parsed = json.loads(json_document(doc), parse_constant=reject_constant)
        json.dumps(parsed, allow_nan=False)
        check(parsed)
