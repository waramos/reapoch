"""Drive library hooks with fakes and a real, isolated SDK store."""

import importlib
import json
import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

import training_tracker as tt
from training_tracker import settings
from training_tracker._util import read_json, read_jsonl
from training_tracker.sdk import run as sdk


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_HOME", str(tmp_path / "store"))
    for key in ("TT_RUN_DIR", "TT_SUPERVISED", "TT_RESUME", "TT_RESUME_FROM", "TT_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(sdk.prov, "capture", lambda **kw: ({"settings": {}}, None))
    monkeypatch.setattr(sdk.Run, "_start_sampler", lambda *a, **kw: None)
    monkeypatch.setattr(settings, "register_project", lambda *a: None)
    yield
    if tt.active_run():
        tt.active_run().finish()
    for key in ("transformers", "lightning"):
        sys.modules.pop(f"training_tracker.integrations.{key}", None)


@pytest.fixture
def libraries(monkeypatch):
    transformer = ModuleType("transformers")

    class TrainerCallback:
        def on_train_begin(self, args, state, control, **kwargs):
            pass

        def on_log(self, args, state, control, logs=None, **kwargs):
            pass

        def on_step_begin(self, args, state, control, **kwargs):
            pass

        def on_step_end(self, args, state, control, **kwargs):
            pass

        def on_save(self, args, state, control, **kwargs):
            pass

        def on_train_end(self, args, state, control, **kwargs):
            pass

    transformer.TrainerCallback = TrainerCallback
    monkeypatch.setitem(sys.modules, "transformers", transformer)
    for name in ("lightning", "lightning.pytorch", "pytorch_lightning"):
        module = ModuleType(name)
        module.Callback = type("Callback", (), {})
        monkeypatch.setitem(sys.modules, name, module)
    torch_helper = ModuleType("training_tracker.torch")
    calls = []

    def select(run, **kwargs):
        calls.append(kwargs)
        run.register_backend({"backend": kwargs["backend"], "framework": "fake"})

    torch_helper.select_device = select
    monkeypatch.setitem(sys.modules, "training_tracker.torch", torch_helper)
    return calls


def model():
    return NS(
        parameters=lambda: iter(
            [
                NS(device=NS(type="cpu", index=None), numel=lambda: 8, requires_grad=True),
                NS(device=NS(type="cpu", index=None), numel=lambda: 2, requires_grad=False),
            ]
        ),
        config=NS(to_dict=lambda: {"layers": 2, "long": "x" * 4000}),
        peft_config={"default": NS(to_dict=lambda: {"rank": 4})},
        hparams={"lr": 0.1},
    )


def hf(tmp_path):
    callback = importlib.import_module(
        "training_tracker.integrations.transformers"
    ).TrackerCallback("demo")
    args = NS(output_dir=str(tmp_path), to_sanitized_dict=lambda: {"epochs": 3})
    state = NS(is_world_process_zero=True, global_step=0, num_input_tokens_seen=0)
    control = NS(should_training_stop=False)
    callback.on_train_begin(args, state, control, model=model())
    return callback, args, state, control


def lightning():
    callback = importlib.import_module("training_tracker.integrations.lightning").TrackerCallback(
        "demo"
    )
    trainer = NS(is_global_zero=True, global_step=0, callback_metrics={}, should_stop=False)
    module = model()
    callback.on_fit_start(trainer, module)
    return callback, trainer, module


def scalars(callback):
    callback.run.flush()
    return read_jsonl(callback.run.dir / "metrics/scalars.jsonl")


def test_transformers_metrics_config_checkpoint_timing(libraries, tmp_path, monkeypatch):
    callback, args, state, control = hf(tmp_path)
    config = read_json(callback.run.dir / "config.json")
    assert config["training_args"] == {"epochs": 3}
    assert config["parameters"] == 10 and config["trainable_parameters"] == 8
    assert len(config["model"]["long"]) == 2048
    assert config["peft"]["default"] == {"rank": 4}
    assert libraries == [{"backend": "cpu", "index": 0, "strict": True, "probe": False}]
    assert read_json(callback.run.dir / "provenance.json")["backend"]["backend"] == "cpu"
    import training_tracker.integrations as common

    clock = iter([10.0, 12.0])
    monkeypatch.setattr(common.time, "perf_counter", lambda: next(clock))
    callback.on_step_begin(args, state, control)
    state.global_step = 7
    state.num_input_tokens_seen = 100
    callback.on_step_end(args, state, control)
    callback.on_log(
        args,
        state,
        control,
        logs={
            "loss": 2,
            "learning_rate": 0.1,
            "grad_norm": 3,
            "epoch": 1,
            "eval_loss": 4,
            "test_score": 5,
            "train_accuracy": 6,
            "already/named": 9,
            "text": "skip",
            "flag": True,
            # What the Trainer adds when it counts tokens, and its closing summary.
            "num_input_tokens_seen": 100,
            "train_tokens_per_second": 50.0,
            "train_loss": 2.5,
            "total_flos": 8.0,
        },
    )
    callback.on_save(args, state, control)
    rows = scalars(callback)
    assert all(row["step"] == 7 for row in rows)
    assert rows[0]["m"] == {"train/step_wall_seconds": 2.0}
    # The summary's mean loss must not land on the last step's own loss.
    assert rows[1]["m"] == {
        "train/loss": 2,
        "train/lr": 0.1,
        "train/grad_norm": 3,
        "train/epoch": 1,
        "eval/loss": 4,
        "test/score": 5,
        "train/accuracy": 6,
        "already/named": 9,
        "train/input_tokens_seen": 100,
        "train/tokens_per_second": 50.0,
        "train/loss_mean": 2.5,
        "train/total_flos": 8.0,
    }
    assert len(rows) == 2
    events = read_jsonl(callback.run.dir / "events.jsonl")
    saved = next(e for e in events if e["type"] == "external_checkpoint")
    assert saved["path"] == str(tmp_path / "checkpoint-7") and saved["step"] == 7
    state.best_model_checkpoint, state.best_metric = str(tmp_path / "checkpoint-7"), 4
    callback.on_train_end(args, state, control)
    best = next(
        e for e in read_jsonl(callback.run.dir / "events.jsonl") if e["type"] == "best_checkpoint"
    )
    assert best["path"] == str(tmp_path / "checkpoint-7") and best["metric"] == 4
    assert read_json(callback.run.dir / "status.json")["state"] == "finished"


@pytest.mark.parametrize("kind", ["transformers", "lightning"])
def test_stop_and_warning_once(kind, libraries, tmp_path, monkeypatch):
    if kind == "transformers":
        callback, args, state, control = hf(tmp_path)

        def end():
            return callback.on_step_end(args, state, control)

        def finish():
            return callback.on_train_end(args, state, control)

        def stopped():
            return control.should_training_stop
    else:
        callback, trainer, module = lightning()

        def end():
            return callback.on_train_batch_end(trainer, module, None, None, 0)

        def finish():
            return callback.on_fit_end(trainer, module)

        def stopped():
            return trainer.should_stop

    def broken(*args):
        raise ValueError("fake callback failure")

    monkeypatch.setattr(callback, "_end", broken)
    monkeypatch.setattr(sdk.time, "monotonic", lambda: 100.0)
    end()
    monkeypatch.setattr(sdk.time, "monotonic", lambda: 101.0)
    (callback.run.dir / "control/stop").write_text('{"kind":"step"}\n', encoding="utf-8")
    end()
    assert stopped()
    warnings = [e for e in read_jsonl(callback.run.dir / "events.jsonl") if e["type"] == "warning"]
    assert len(warnings) == 1
    finish()
    assert read_json(callback.run.dir / "status.json")["state"] == "stopped"


def test_lightning_metrics_and_exception(libraries):
    callback, trainer, module = lightning()

    def validate(step, metrics, sanity=False):
        trainer.global_step, trainer.sanity_checking = step, sanity
        callback.on_validation_start(trainer, module)
        trainer.callback_metrics = {**trainer.callback_metrics, **metrics}
        callback.on_validation_end(trainer, module)

    def train(step, metrics):
        trainer.global_step = step
        trainer.callback_metrics = {**trainer.callback_metrics, **metrics}
        callback.on_train_batch_start(trainer, module, None, 0)
        callback.on_train_batch_end(trainer, module, None, None, 0)

    # Lightning validates two batches before training; that is not a result.
    validate(0, {"val_loss": 9, "val_acc": 1.0}, sanity=True)
    trainer.callback_metrics = {}
    assert scalars(callback) == []

    train(1, {"train_loss": 3, "custom/name": 4, "other": 5, "text": "skip"})
    train(2, {"train_loss": 2})
    validate(2, {"val_loss": 7, "val_acc": 1.0})
    # `callback_metrics` still holds the validation values during the next steps.
    train(3, {"train_loss": 1})
    train(4, {"train_loss": 1})
    validate(4, {"val_loss": 6, "val_acc": 1.0})
    callback.on_train_epoch_end(trainer, module)

    written = [
        (r["step"], {k: v for k, v in r["m"].items() if "wall" not in k}) for r in scalars(callback)
    ]
    written = [row for row in written if row[1]]
    assert written == [
        (1, {"train/loss": 3, "custom/name": 4, "other": 5}),
        (2, {"train/loss": 2}),
        (2, {"val/loss": 7, "val/acc": 1.0}),
        (3, {"train/loss": 1}),
        # An accuracy that stays at 1.0 is still written at every validation.
        (4, {"val/loss": 6, "val/acc": 1.0}),
    ]
    try:
        raise RuntimeError("fake training failure")
    except RuntimeError as exc:
        callback.on_exception(trainer, module, exc)
    event = next(
        e for e in read_jsonl(callback.run.dir / "events.jsonl") if e["type"] == "exception"
    )
    assert "Traceback" in event["traceback"] and "fake training failure" in event["traceback"]
    assert read_json(callback.run.dir / "status.json")["state"] == "failed"


@pytest.mark.parametrize("kind", ["transformers", "lightning"])
def test_non_main_process(kind, libraries):
    cls = importlib.import_module(f"training_tracker.integrations.{kind}").TrackerCallback
    callback = cls()
    if kind == "transformers":
        args, state, control = NS(), NS(is_world_process_zero=False), NS()
        for hook in (
            "on_train_begin",
            "on_step_begin",
            "on_step_end",
            "on_log",
            "on_save",
            "on_train_end",
        ):
            getattr(callback, hook)(args, state, control)
    else:
        trainer = NS(is_global_zero=False)
        callback.on_fit_start(trainer, None)
        callback.on_train_batch_start(trainer, None, None, 0)
        callback.on_train_batch_end(trainer, None, None, None, 0)
        callback.on_validation_start(trainer, None)
        callback.on_validation_end(trainer, None)
        callback.on_train_epoch_end(trainer, None)
        callback.on_exception(trainer, None, ValueError())
        callback.on_fit_end(trainer, None)
    assert tt.active_run() is None and libraries == []


@pytest.mark.parametrize("kind", ["transformers", "lightning"])
def test_supervised_and_active_ownership(kind, libraries, tmp_path, monkeypatch):
    root = tmp_path / "supervised"
    root.mkdir()
    (root / "launch.json").write_text(
        json.dumps({"project": "supervised-project"}), encoding="utf-8"
    )
    monkeypatch.setenv("TT_RUN_DIR", str(root))
    monkeypatch.setenv("TT_SUPERVISED", "1")
    first = hf(tmp_path)[0] if kind == "transformers" else lightning()[0]
    assert first.run.dir == root
    assert read_json(root / "run.json")["project"] == "supervised-project"
    second = hf(tmp_path)[0] if kind == "transformers" else lightning()[0]
    second._finish()
    assert tt.active_run() is first.run
    first._finish()
    assert tt.active_run() is None


@pytest.mark.parametrize(
    "kind,package", [("transformers", "transformers"), ("lightning", "lightning")]
)
def test_missing_library(kind, package, monkeypatch):
    for name in ("transformers", "lightning", "lightning.pytorch", "pytorch_lightning"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=package):
        importlib.import_module(f"training_tracker.integrations.{kind}")
    assert tt.init is not None


def test_legacy_lightning(libraries, monkeypatch):
    monkeypatch.setitem(sys.modules, "lightning.pytorch", None)
    cls = importlib.import_module("training_tracker.integrations.lightning").TrackerCallback
    assert issubclass(cls, sys.modules["pytorch_lightning"].Callback)


def test_bounded_cycles_and_scalars():
    from training_tracker.integrations import _bounded, _number

    recursive = {}
    recursive["self"] = recursive
    assert "truncated" in str(_bounded(recursive))
    assert len(_bounded(dict.fromkeys(range(1000), 1))) == 128
    assert _number(NS(numel=lambda: 2, item=lambda: 3)) is None
    assert _number(NS(numel=lambda: 1, item=lambda: 3)) == 3


@pytest.mark.parametrize("kind", ["transformers", "lightning"])
def test_start_error_is_safe(kind, libraries, tmp_path, monkeypatch):
    def broken(**kwargs):
        raise OSError("fake unavailable store")

    monkeypatch.setattr(tt, "init", broken)
    with pytest.warns(RuntimeWarning, match="fake unavailable store"):
        callback = hf(tmp_path)[0] if kind == "transformers" else lightning()[0]
    assert callback.run is None


def test_lightning_finish_and_backend_failure(libraries, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("fake unavailable backend")

    monkeypatch.setattr(sys.modules["training_tracker.torch"], "select_device", broken)
    callback, trainer, module = lightning()
    assert read_json(callback.run.dir / "config.json")["hparams"] == {"lr": 0.1}
    trainer.callback_metrics = {"train_loss": 1}
    callback.on_train_batch_end(trainer, module, None, None, 0)
    assert scalars(callback)[0]["m"] == {"train/loss": 1}
    callback.on_fit_end(trainer, module)
    assert read_json(callback.run.dir / "status.json")["state"] == "finished"


def test_late_lightning_metrics(libraries):
    callback, trainer, module = lightning()
    # A validation whose start hook never ran still writes what it produced.
    trainer.callback_metrics = {"val_loss": 2}
    callback.on_validation_end(trainer, module)
    trainer.callback_metrics = {"val_loss": 2, "train_loss": 1}
    callback.on_fit_end(trainer, module)
    assert [r["m"] for r in scalars(callback)] == [{"val/loss": 2}, {"train/loss": 1}]


@pytest.mark.parametrize(
    "devices,hip,expected",
    [
        (["cuda:2"], True, "rocm"),
        (["cuda:2"], False, "cuda"),
        (["cpu", "cuda:2"], False, None),
        ([], False, None),
    ],
)
def test_observed_devices(libraries, monkeypatch, devices, hip, expected):
    from training_tracker.integrations import _Tracker

    class Device:
        def __init__(self, text):
            self.text = text
            self.type = text.split(":")[0]
            self.index = 2 if ":" in text else None

        def __str__(self):
            return self.text

    monkeypatch.setitem(sys.modules, "torch", NS(version=NS(hip="fake" if hip else None)))
    callback = _Tracker()
    callback._start(
        NS(
            parameters=lambda: iter(
                [NS(device=Device(d), numel=lambda: 1, requires_grad=True) for d in devices]
            )
        ),
        {},
    )
    assert read_json(callback.run.dir / "config.json")["devices"] == sorted(devices)
    if expected:
        assert libraries == [{"backend": expected, "index": 2, "strict": True, "probe": False}]
    else:
        assert libraries == []


@pytest.mark.parametrize(
    ("metric", "greater", "primary", "direction"),
    [
        ("loss", False, "eval/loss", "min"),
        ("eval_accuracy", True, "eval/accuracy", "max"),
        ("f1", True, "eval/f1", "max"),
        (None, None, None, None),
        ("rouge", None, None, None),
    ],
)
def test_transformers_declares_losses_and_the_best_model_metric(
    libraries, tmp_path, monkeypatch, metric, greater, primary, direction
):
    from training_tracker.store import RunReader

    callback = importlib.import_module(
        "training_tracker.integrations.transformers"
    ).TrackerCallback("demo")
    args = NS(
        output_dir=str(tmp_path),
        to_sanitized_dict=lambda: {},
        metric_for_best_model=metric,
        greater_is_better=greater,
    )
    state = NS(is_world_process_zero=True, global_step=0, num_input_tokens_seen=0)
    control = NS(should_training_stop=False)
    callback.on_train_begin(args, state, control, model=model())

    assert not callback.run.paths.declarations_json.exists()
    assert RunReader(callback.run.dir).declarations()["metrics"] == {}

    declared_calls = []
    real_declare = callback.run.declare_metric

    def spy_declare(name, *a, **kw):
        declared_calls.append(name)
        return real_declare(name, *a, **kw)

    monkeypatch.setattr(callback.run, "declare_metric", spy_declare)

    state.global_step = 1
    callback.on_log(args, state, control, logs={"loss": 1.5})
    callback.on_log(args, state, control, logs={"loss": 1.2})
    declared = RunReader(callback.run.dir).declarations()
    assert list(declared["metrics"]) == ["train/loss"]
    assert declared["metrics"]["train/loss"]["direction"] == "min"
    assert declared["metrics"]["train/loss"]["split"] == "train"
    assert declared["primary"] is None

    eval_logs = {"eval_loss": 0.9, "eval_accuracy": 0.8, "eval_f1": 0.7, "eval_rouge": 0.6}
    callback.on_log(args, state, control, logs=eval_logs)
    callback.on_log(args, state, control, logs=eval_logs)
    declared = RunReader(callback.run.dir).declarations()
    assert declared["metrics"]["eval/loss"]["direction"] == "min"
    assert declared["metrics"]["eval/loss"]["split"] == "val"
    assert declared["primary"] == primary
    if primary:
        assert declared["metrics"][primary]["direction"] == direction
        assert declared["metrics"][primary]["split"] == "val"
    else:
        assert set(declared["metrics"]) == {"train/loss", "eval/loss"}
    assert len(declared_calls) == len(set(declared_calls))


def test_transformers_training_without_eval_declares_no_eval_loss(libraries, tmp_path):
    from training_tracker.store import RunReader

    callback = importlib.import_module(
        "training_tracker.integrations.transformers"
    ).TrackerCallback("demo")
    args = NS(
        output_dir=str(tmp_path),
        to_sanitized_dict=lambda: {},
        metric_for_best_model="f1",
        greater_is_better=True,
    )
    state = NS(is_world_process_zero=True, global_step=0, num_input_tokens_seen=0)
    control = NS(should_training_stop=False)
    callback.on_train_begin(args, state, control, model=model())
    run_dir = callback.run.dir
    state.global_step = 1
    callback.on_log(args, state, control, logs={"loss": 2.0})
    state.global_step = 2
    callback.on_log(args, state, control, logs={"loss": 1.0})
    callback.on_log(args, state, control, logs={"train_loss": 1.5})
    callback.on_train_end(args, state, control)

    declared = RunReader(run_dir).declarations()
    assert list(declared["metrics"]) == ["train/loss"]
    assert "eval/loss" not in declared["metrics"]
    assert declared["primary"] is None


def test_transformers_failure_before_first_log_declares_nothing(libraries, tmp_path):
    from training_tracker.store import RunReader

    callback = importlib.import_module(
        "training_tracker.integrations.transformers"
    ).TrackerCallback("demo")
    args = NS(
        output_dir=str(tmp_path),
        to_sanitized_dict=lambda: {},
        metric_for_best_model="loss",
        greater_is_better=False,
    )
    state = NS(is_world_process_zero=True, global_step=0, num_input_tokens_seen=0)
    control = NS(should_training_stop=False)
    callback.on_train_begin(args, state, control, model=model())
    failed_run = callback.run
    callback.on_step_begin(args, state, control)
    callback.on_log(args, state, control, logs={"note": "skip"})

    assert not failed_run.paths.declarations_json.exists()
    assert failed_run.declarations["metrics"] == {}
    assert failed_run.declarations["primary"] is None

    # A subsequent training closes the failed run without adding declarations to it.
    callback.on_train_begin(args, state, control, model=model())
    assert not failed_run.paths.declarations_json.exists()
    assert RunReader(failed_run.dir).declarations()["metrics"] == {}


def test_transformers_respects_script_declarations_and_primary(libraries, tmp_path):
    from training_tracker.store import RunReader

    run = tt.init(project="demo", argv=[])
    run.declare_metric("val/score", "max", split="val", primary=True)
    run.declare_metric("eval/loss", "max", split="val")

    snapshot = run.declarations
    snapshot["primary"] = "other"
    snapshot["metrics"]["eval/loss"]["direction"] = "min"
    assert run.declarations["primary"] == "val/score"
    assert run.declarations["metrics"]["eval/loss"]["direction"] == "max"

    callback = importlib.import_module(
        "training_tracker.integrations.transformers"
    ).TrackerCallback("demo")
    args = NS(
        output_dir=str(tmp_path),
        to_sanitized_dict=lambda: {},
        metric_for_best_model="f1",
        greater_is_better=True,
    )
    state = NS(is_world_process_zero=True, global_step=1, num_input_tokens_seen=0)
    control = NS(should_training_stop=False)
    callback.on_train_begin(args, state, control, model=model())
    callback.on_log(args, state, control, logs={"loss": 1.0})
    callback.on_log(args, state, control, logs={"eval_loss": 0.5, "eval_f1": 0.8})

    declared = RunReader(run.dir).declarations()
    assert declared["primary"] == "val/score"
    assert declared["metrics"]["eval/loss"]["direction"] == "max"
    assert declared["metrics"]["train/loss"]["direction"] == "min"
    assert declared["metrics"]["eval/f1"]["direction"] == "max"
    events = read_jsonl(run.dir / "events.jsonl")
    assert not [e for e in events if e["type"] == "metric_redeclared"]
    run.finish()


def test_lightning_declares_nothing(libraries):
    callback, trainer, module = lightning()
    assert not callback.run.paths.declarations_json.exists()


def test_a_value_that_cannot_be_read_does_not_cost_the_step(libraries, tmp_path):
    def broken():
        raise ValueError("an array of several numbers")

    callback, args, state, control = hf(tmp_path)
    state.global_step = 1
    callback.on_log(args, state, control, logs={"loss": 0.4, "arr": NS(item=broken)})
    assert scalars(callback)[0]["m"] == {"train/loss": 0.4}
    assert not [e for e in read_jsonl(callback.run.dir / "events.jsonl") if e["type"] == "warning"]


def test_a_model_on_the_meta_device_starts_without_a_warning(libraries):
    from training_tracker.integrations import _Tracker

    callback = _Tracker()
    callback._start(
        NS(
            parameters=lambda: iter(
                [NS(device=NS(type="meta", index=None), numel=lambda: 1, requires_grad=True)]
            )
        ),
        {},
    )
    assert libraries == []
    assert not [e for e in read_jsonl(callback.run.dir / "events.jsonl") if e["type"] == "warning"]


def test_the_next_training_closes_the_run_of_one_that_raised(libraries, tmp_path):
    callback, args, state, control = hf(tmp_path)
    first = callback.run
    assert callback._owns_run
    # The Trainer never calls on_train_end for a training that raised.
    callback.on_train_begin(args, state, control, model=model())
    assert callback.run is not first and callback.run is tt.active_run()
    assert read_json(first.dir / "status.json")["state"] == "failed"
    events = read_jsonl(first.dir / "events.jsonl")
    assert any(e["type"] == "incomplete_training" for e in events)
    callback.on_train_end(args, state, control)
    assert read_json(callback.run.dir / "status.json")["state"] == "finished"


def test_lightning_interrupt_stops_the_run(libraries):
    callback, trainer, module = lightning()
    callback.on_exception(trainer, module, KeyboardInterrupt())
    assert read_json(callback.run.dir / "status.json")["state"] == "stopped"


def test_a_name_logged_by_training_and_validation_is_still_written_by_training(libraries):
    callback, trainer, module = lightning()

    def update(step, metrics):
        trainer.global_step = step
        trainer.callback_metrics = {**trainer.callback_metrics, **metrics}

    update(1, {"loss": 5.0})
    callback.on_train_batch_end(trainer, module, None, None, 0)
    trainer.sanity_checking = False
    callback.on_validation_start(trainer, module)
    update(1, {"loss": 4.0})
    callback.on_validation_end(trainer, module)
    update(2, {"loss": 3.0})
    callback.on_train_batch_end(trainer, module, None, None, 0)
    update(3, {"loss": 2.0})
    callback.on_train_batch_end(trainer, module, None, None, 0)
    written = [(r["step"], r["m"]["loss"]) for r in scalars(callback) if "loss" in r["m"]]
    assert written == [(1, 5.0), (1, 4.0), (2, 3.0), (3, 2.0)]


def test_transformers_resume_from_checkpoint_starts_new_run_at_global_step(libraries, tmp_path):
    from training_tracker.store import list_runs

    first, args, state, control = hf(tmp_path)
    first_id = first.run.id
    state.global_step = 5
    first.on_log(args, state, control, logs={"loss": 1.0})
    first.on_train_end(args, state, control)

    # Continuing with `resume_from_checkpoint` starts a new run whose steps pick up from 5.
    second = importlib.import_module("training_tracker.integrations.transformers").TrackerCallback(
        "demo"
    )
    state = NS(is_world_process_zero=True, global_step=5, num_input_tokens_seen=0)
    control = NS(should_training_stop=False)
    second.on_train_begin(args, state, control, model=model())
    assert second.run.id != first_id
    second.on_step_begin(args, state, control)
    state.global_step = 6
    second.on_step_end(args, state, control)
    second.on_log(args, state, control, logs={"loss": 0.4})
    second.on_save(args, state, control)
    rows = scalars(second)
    assert [r["step"] for r in rows] == [6, 6]
    assert rows[1]["m"] == {"train/loss": 0.4}
    saved = next(
        e for e in read_jsonl(second.run.dir / "events.jsonl") if e["type"] == "external_checkpoint"
    )
    assert saved["step"] == 6
    second.on_train_end(args, state, control)
    assert len(list_runs()) == 2


def test_lightning_ckpt_path_starts_new_run_at_global_step(libraries):
    from training_tracker.store import list_runs

    first, trainer, module = lightning()
    first_id = first.run.id
    trainer.global_step = 5
    trainer.callback_metrics = {"train_loss": 1.0}
    first.on_train_batch_end(trainer, module, None, None, 0)
    first.on_fit_end(trainer, module)

    # Continuing with `ckpt_path` starts a new run whose steps continue from global_step=5.
    second = importlib.import_module("training_tracker.integrations.lightning").TrackerCallback(
        "demo"
    )
    trainer = NS(is_global_zero=True, global_step=5, callback_metrics={}, should_stop=False)
    second.on_fit_start(trainer, module)
    assert second.run.id != first_id
    trainer.sanity_checking = True
    second.on_validation_start(trainer, module)
    trainer.callback_metrics = {"val_loss": 9.0}
    second.on_validation_end(trainer, module)
    trainer.sanity_checking = False
    trainer.callback_metrics = {}

    trainer.global_step = 6
    trainer.callback_metrics = {"train_loss": 0.6}
    second.on_train_batch_start(trainer, module, None, 0)
    second.on_train_batch_end(trainer, module, None, None, 0)
    second.on_validation_start(trainer, module)
    trainer.callback_metrics = {"train_loss": 0.6, "val_loss": 0.5}
    second.on_validation_end(trainer, module)

    trainer.global_step = 7
    trainer.callback_metrics = {"train_loss": 0.4, "val_loss": 0.5}
    second.on_train_batch_start(trainer, module, None, 0)
    second.on_train_batch_end(trainer, module, None, None, 0)
    second.on_fit_end(trainer, module)

    written = [
        (r["step"], {k: v for k, v in r["m"].items() if "wall" not in k}) for r in scalars(second)
    ]
    written = [row for row in written if row[1]]
    assert written == [
        (6, {"train/loss": 0.6}),
        (6, {"val/loss": 0.5}),
        (7, {"train/loss": 0.4}),
    ]
    assert len(list_runs()) == 2


def test_a_backend_the_script_registered_is_not_registered_again(libraries, tmp_path):
    # The script chose its device and had it checked before the training began.
    run = tt.init(project="demo", argv=[])
    run.register_backend({"backend": "cpu", "framework": "fake", "status": "verified"})
    callback = importlib.import_module(
        "training_tracker.integrations.transformers"
    ).TrackerCallback("demo")
    args = NS(output_dir=str(tmp_path), to_sanitized_dict=lambda: {})
    state = NS(is_world_process_zero=True, global_step=0)
    callback.on_train_begin(args, state, NS(should_training_stop=False), model=model())
    assert libraries == []
    assert read_json(run.dir / "provenance.json")["backend"]["status"] == "verified"
    run.finish()


def test_a_worker_stand_in_run_has_real_declarations():
    """The callback reads `run.declarations`; in a worker that must be a value, not a no-op."""
    from training_tracker.sdk.run import NullRun

    declared = NullRun().declarations
    assert declared["metrics"] == {}
    assert declared["primary"] is None
