"""`tt analyze`: the runner that rebuilds a model from a spec and runs analyses.

Needs PyTorch. Run with `pixi run -e torch test-torch`.
"""

from __future__ import annotations

import textwrap

import pytest

torch = pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker.analysis import runner  # noqa: E402
from training_tracker.store import RunReader  # noqa: E402
from training_tracker.store.analysis import list_results, load_result  # noqa: E402
from training_tracker.torch import save_checkpoint  # noqa: E402

SPEC = """
    import torch
    from training_tracker.analysis import Context

    def make_model():
        torch.manual_seed(0)
        return torch.nn.Sequential(
            torch.nn.Linear(6, 12), torch.nn.ReLU(), torch.nn.Linear(12, 3)
        )

    def build(request):
        model = make_model()
        model.load_state_dict(request.state["model"])
        model.to(request.device)
        generator = torch.Generator().manual_seed(1)
        x = torch.randn(96, 6, generator=generator)
        y = x[:, :3].argmax(dim=1)
        batches = [(x[i:i + 32], y[i:i + 32]) for i in range(0, 96, 32)]
        return Context(
            model=model,
            device=request.device,
            loss_fn=lambda m, b: torch.nn.functional.cross_entropy(m(b[0]), b[1]),
            loader=batches,
            layers=["0", "2"],
            labelled_loader=batches,
            extra={"seen_step": request.step, "lr": request.config.lr},
        )

    def minimal(request):
        return Context(model=make_model(), device=request.device)

    def wrong(request):
        return {"not": "a context"}

    def on_cpu(request):
        import dataclasses
        return build(dataclasses.replace(request, device="cpu"))

    def elsewhere(request):
        return Context(model=make_model(), device="cuda:1")

    def by_index(request):
        return Context(model=make_model(), device=0)

    def negative(request):
        return Context(model=make_model(), device=-1)

    def unmoved(request):
        return Context(model=make_model(), device=request.device)
"""


@pytest.fixture
def trained(store, tmp_path, monkeypatch):
    """A finished run with three checkpoints of a small classifier, and its spec file."""
    monkeypatch.setenv("TT_BACKEND", "cpu")
    spec = tmp_path / "analysis_spec.py"
    spec.write_text(textwrap.dedent(SPEC), encoding="utf-8")
    namespace: dict = {}
    exec(textwrap.dedent(SPEC), namespace)  # noqa: S102 - the test's own source
    model = namespace["make_model"]()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(96, 6, generator=generator)
    y = x[:, :3].argmax(dim=1)

    run = tt.init(project="p", config={"lr": 0.2}, argv=[])
    run.checkpoints.configure(keep_last=10)
    for step in range(1, 31):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            save_checkpoint(run, step, model, metrics={"val/loss": loss.item()})
    run.finish()
    return RunReader(run.dir), spec


def _analyze(reader, spec, *extra):
    return runner.main(["--run-dir", str(reader.paths.root), "--spec", str(spec), *extra])


def test_runner_runs_what_applies_and_skips_the_rest(trained, capsys):
    reader, spec = trained
    assert _analyze(reader, spec, "--option", "points=7", "--option", "max_batches=2") == 0
    output = capsys.readouterr().out
    kinds = {r["kind"] for r in list_results(reader.paths.root)}
    assert kinds >= {"sharpness", "landscape_1d", "landscape_2d", "representation", "cka", "probe"}
    assert "skipped  attribution: needs forward, inputs" in output
    assert "skipped  latent" in output and "0 failed" in output

    surface = load_result(reader.paths.root, "landscape-2d-step30")
    assert surface["step"] == 30 and surface["checkpoint"] == "step-000000030.pt"
    assert surface["backend"] == "cpu"
    assert len(surface["data"]["x"]) == 7, "options reach the analyses"
    # The runner supplies the trajectory from the run's own checkpoints.
    trajectory = load_result(reader.paths.root, "trajectory-step30")["data"]["trajectory"]
    assert [point["step"] for point in trajectory] == [10, 20, 30]
    assert "analysis" in [e["type"] for e in reader.events()]


def test_runner_selects_analyses_and_checkpoints(trained):
    reader, spec = trained
    assert _analyze(reader, spec, "--what", "sharpness", "--checkpoint", "10") == 0
    (only,) = list_results(reader.paths.root)
    assert only["name"] == "sharpness-step10" and only["step"] == 10

    assert _analyze(reader, spec, "--what", "sharpness", "--checkpoint", "best") == 0
    names = [r["name"] for r in list_results(reader.paths.root)]
    assert "sharpness-step30" in names, "the lowest val/loss is the last checkpoint here"


def test_runner_with_a_minimal_context_skips_everything_cleanly(trained, capsys):
    reader, spec = trained
    assert _analyze(reader, f"{spec}:minimal") == 0
    assert list_results(reader.paths.root) == []
    assert "0 result(s) recorded, 0 failed" in capsys.readouterr().out


def test_runner_rejects_bad_input(trained):
    reader, spec = trained
    with pytest.raises(SystemExit, match="unknown analysis: nonsense"):
        _analyze(reader, spec, "--what", "nonsense")
    with pytest.raises(SystemExit, match="must return"):
        _analyze(reader, f"{spec}:wrong")
    with pytest.raises(SystemExit, match="no function"):
        _analyze(reader, f"{spec}:missing")


def test_one_failing_analysis_does_not_stop_the_others(trained, capsys, monkeypatch):
    reader, spec = trained

    def explode(ctx, sink, options):
        raise RuntimeError("deliberate")

    monkeypatch.setitem(runner.ANALYSES, "landscape_1d", explode)
    assert _analyze(reader, spec, "--what", "landscape_1d,sharpness") == 1
    output = capsys.readouterr().out
    assert "FAILED   landscape_1d: RuntimeError: deliberate" in output
    assert [r["kind"] for r in list_results(reader.paths.root)] == ["sharpness"]


def test_new_analyses_are_registered_and_timeline_loads_checkpoints(trained, capsys):
    reader, spec = trained
    wanted = ["top_examples", "ablation", "dead_units", "timeline", "sparse_autoencoder"]
    assert (
        _analyze(
            reader,
            spec,
            "--what",
            ",".join(wanted),
            "--option",
            "steps=3",
            "--option",
            "max_layers=1",
            "--option",
            "max_units=1",
        )
        == 0
    )
    records = list_results(reader.paths.root)
    assert all(record["kind"] == "report" for record in records)
    assert len(records) == len(wanted)
    timeline = load_result(reader.paths.root, "timeline-step30")
    curves = next(block for block in timeline["data"]["blocks"] if block["type"] == "curves")
    assert curves["series"][0]["x"] == [10, 20, 30]
    assert "0 failed" in capsys.readouterr().out


def test_analysis_settings_defaults_and_explicit_options(trained, monkeypatch):
    from training_tracker import settings

    reader, spec = trained
    settings.global_config_path().write_text(
        '[analysis]\nmax_batches = 2\npoints = 7\ncolormap = "magma"\n', encoding="utf-8"
    )
    observed = []
    monkeypatch.setitem(
        runner.ANALYSES, "top_examples", lambda ctx, sink, options: observed.append(dict(options))
    )
    assert _analyze(reader, spec, "--what", "top_examples") == 0
    assert _analyze(reader, spec, "--what", "top_examples", "--option", "max_batches=1") == 0
    assert observed == [
        {"max_batches": 2, "points": 7, "colormap": "magma"},
        {"max_batches": 1, "points": 7, "colormap": "magma"},
    ]


def test_scoped_options_separate_analysis_modes_and_limits(trained):
    reader, spec = trained
    assert (
        _analyze(
            reader,
            spec,
            "--what",
            "ablation,sparse_autoencoder,top_examples",
            "--option",
            "ablation.mode=mean",
            "--option",
            "sparse_autoencoder.mode=topk",
            "--option",
            "sparse_autoencoder.steps=2",
            "--option",
            "top_examples.top_k=20",
            "--option",
            "sparse_autoencoder.top_k=1",
            "--option",
            "max_layers=1",
        )
        == 0
    )
    records = [load_result(reader.paths.root, r["name"]) for r in list_results(reader.paths.root)]
    by_name = {r["name"].split("-", 1)[0]: r for r in records}
    assert by_name["ablation"]["params"]["mode"] == "mean"
    assert by_name["sparse"]["params"]["mode"] == "topk"
    assert by_name["top"]["params"]["top_k"] == 20


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_mode_does_not_become_ablation_mode(trained, legacy):
    reader, spec = trained
    prefix = "" if legacy else "checkpoint_"
    assert (
        _analyze(
            reader,
            spec,
            "--what",
            "ablation",
            "--checkpoint",
            "best",
            "--option",
            prefix + "metric=val/loss",
            "--option",
            prefix + "mode=max",
            "--option",
            "max_layers=1",
        )
        == 0
    )
    records = list_results(reader.paths.root)
    assert len(records) == 1 and records[0]["step"] == 10
    assert load_result(reader.paths.root, records[0]["name"])["params"]["mode"] == "zero"


def test_scoped_limits_override_shared_values_without_leaking():
    options = {
        "steps": 3,
        "max_units": 8,
        "feature_visualization.max_units": 1,
        "unit_attribution.steps": 32,
        "checkpoint_mode": "max",
    }
    assert runner._analysis_options(options, "unit_attribution") == {"steps": 32, "max_units": 8}
    assert runner._analysis_options(options, "feature_visualization") == {
        "steps": 3,
        "max_units": 1,
    }


def test_runner_dead_units_counts_beyond_default_display_limit(trained, monkeypatch):
    from training_tracker.analysis import Context

    reader, spec = trained
    inputs = torch.zeros(3, 300)
    inputs[:, :8] = 1
    ctx = Context(
        model=torch.nn.Sequential(torch.nn.Identity()), device="cpu", loader=[inputs], layers=["0"]
    )
    monkeypatch.setattr(runner, "_load_spec", lambda spec: lambda request: ctx)
    assert _analyze(reader, spec, "--what", "dead_units") == 0
    (record,) = list_results(reader.paths.root)
    data = load_result(reader.paths.root, record["name"])["data"]
    assert "292 of 300 units" in data["summary"]
    assert not any(b["type"] == "bars" for b in data["blocks"])
    assert "8–299" in next(b for b in data["blocks"] if b["type"] == "text")["text"]


@pytest.mark.parametrize("token_ids", [False, True])
def test_runner_skips_unsupported_unit_inputs(trained, monkeypatch, capsys, token_ids):
    from training_tracker.analysis import Context

    reader, spec = trained
    inputs = torch.ones(3, 6, dtype=torch.long if token_ids else torch.float32)
    ctx = Context(
        model=torch.nn.Sequential(torch.nn.Identity()), device="cpu", inputs=inputs, layers=["0"]
    )
    monkeypatch.setattr(runner, "_load_spec", lambda spec: lambda request: ctx)
    assert _analyze(reader, spec, "--what", "unit_attribution,feature_visualization") == 0
    output = capsys.readouterr().out
    assert "skipped  feature_visualization" in output and "0 failed" in output
    assert ("skipped  unit_attribution" in output) == token_ids


def test_colormap_setting_reaches_saved_attribution(trained, monkeypatch):
    from training_tracker import settings
    from training_tracker.analysis import Context

    reader, spec = trained
    inputs = torch.arange(16).reshape(1, 1, 4, 4).float()
    ctx = Context(
        model=torch.nn.Identity(),
        device="cpu",
        inputs=inputs,
        forward=lambda x: (x * inputs).sum(dim=(1, 2, 3)),
    )
    monkeypatch.setattr(runner, "_load_spec", lambda spec: lambda request: ctx)
    settings.global_config_path().write_text('[analysis]\ncolormap = "magma"\n', encoding="utf-8")
    assert _analyze(reader, spec, "--what", "attribution", "--option", 'methods=["saliency"]') == 0
    record = load_result(reader.paths.root, "attr-saliency-step30")
    assert record["params"]["colormap"] == "magma"


def test_mnist_example_exercises_interventions_and_sae(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from training_tracker.analysis import Sink
    from training_tracker.sdk.config import Config

    path = Path(__file__).parents[1] / "examples" / "mnist_vae" / "analysis_spec.py"
    build = runner._load_spec(str(path))
    generator = torch.Generator().manual_seed(9)
    images = torch.rand(16, 1, 28, 28, generator=generator)
    labels = torch.arange(16) % 2
    monkeypatch.setitem(build.__globals__, "resolve_alias", lambda alias: tmp_path)
    monkeypatch.setitem(build.__globals__, "read_idx_images", lambda path: images)
    monkeypatch.setitem(build.__globals__, "read_idx_labels", lambda path: labels)
    ctx = build(
        SimpleNamespace(
            config=Config({"latent_dim": 2, "hidden": 4, "data": "toy", "beta": 0.1}),
            device="cpu",
            state=None,
        )
    )
    first = ctx.model(ctx.inputs)
    second = ctx.model(ctx.inputs)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert ctx.render(first).shape == (8, 28, 28)
    sink = Sink(tmp_path / "run", step=5)
    for name in (
        "top_examples",
        "ablation",
        "activation_patching",
        "steering",
        "sparse_autoencoder",
    ):
        runner.ANALYSES[name](
            ctx,
            sink,
            {
                "max_layers": 1,
                "max_units": 1,
                "max_samples": 4,
                "top_features": 1,
                "top_k": 1,
                "steps": 3,
            },
        )
    assert len(list_results(sink.run_dir)) == 5
    assert all(load_result(sink.run_dir, name)["kind"] == "report" for name in sink.recorded)


def test_results_say_where_the_context_ran_not_what_was_selected(trained, monkeypatch, capsys):
    import dataclasses

    reader, spec = trained
    real = runner.select_device

    def selected(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), name="directml", device="privateuseone:0")

    monkeypatch.setattr(runner, "select_device", selected)
    assert _analyze(reader, f"{spec}:on_cpu", "--what", "sharpness") == 0
    (only,) = list_results(reader.paths.root)
    assert load_result(reader.paths.root, only["name"])["backend"] == "cpu"
    assert "the context runs on cpu, not on directml" in capsys.readouterr().out
    # A context on some third device is refused: nothing says which of the two is right.
    with pytest.raises(SystemExit, match="context is on a cuda device"):
        _analyze(reader, f"{spec}:elsewhere", "--what", "sharpness")
    # A bare index is the device PyTorch takes it for, which need not be the one selected.
    monkeypatch.setattr(runner, "_index_kind", lambda index, fallback: "cuda")
    with pytest.raises(SystemExit, match="context is on a cuda device"):
        _analyze(reader, f"{spec}:by_index")
    monkeypatch.setattr(runner, "_index_kind", lambda index, fallback: "privateuseone")
    # No index is below nought, whatever PyTorch would make of it.
    with pytest.raises(SystemExit, match="names device -1"):
        _analyze(reader, f"{spec}:negative")
    # The model was left on the CPU: its passes would run there under the other's name.
    with pytest.raises(SystemExit, match="model is on a cpu device, but its context says"):
        _analyze(reader, f"{spec}:unmoved")
    with pytest.raises(SystemExit, match="model is on a cpu device"):
        _analyze(reader, f"{spec}:by_index")
    # A model on two kinds of device moves its own tensors: nothing here says it is wrong.
    monkeypatch.setattr(runner, "_model_kinds", lambda model: {"cpu", "privateuseone"})
    assert _analyze(reader, f"{spec}:by_index") == 0
    monkeypatch.setattr(runner, "_model_kinds", lambda model: {"privateuseone"})
    assert _analyze(reader, f"{spec}:by_index") == 0
    assert runner._device_kind(True) == "true"


def test_a_bare_index_is_resolved_by_pytorch_and_falls_back_to_the_selection(monkeypatch):
    asked, real = [], torch.device

    def resolves(index):
        asked.append(index)
        return real("cuda", index)

    def refuses(index):
        raise RuntimeError("no accelerator is available")

    monkeypatch.setattr(runner.torch, "device", resolves)
    assert runner._device_kind(1, "xpu") == "cuda" and asked == [1]
    monkeypatch.setattr(runner.torch, "device", refuses)
    assert runner._device_kind(0, "xpu") == "xpu"


def test_results_are_not_written_into_a_run_that_took_the_place_of_the_analysed_one(
    trained, monkeypatch
):
    import os

    from training_tracker.analysis import RunMoved, Sink

    reader, spec = trained
    root = reader.paths.root
    sink = Sink(root, step=1)
    sink.record("note", "before", {"x": 1})
    # Removed, and another run put where it was, as `tt import --force` does.
    os.rename(root, root.with_name(root.name + "-moved"))
    root.mkdir()
    with pytest.raises(RunMoved, match="removed or replaced"):
        sink.record("note", "after", {"x": 2})
    assert list(root.iterdir()) == []
    # Removed and nothing in its place: the directory is not made again.
    root.rmdir()
    with pytest.raises(RunMoved):
        sink.record("note", "after", {"x": 2})
    assert not root.exists()
    os.rename(root.with_name(root.name + "-moved"), root)
    assert [r["name"] for r in list_results(root)] == ["before"]

    # `tt analyze` stops at the first analysis that finds the run gone.
    ran = []

    def moved(ctx, sink, options):
        ran.append("first")
        os.rename(root, root.with_name(root.name + "-moved"))
        sink.record("note", "late", {"x": 3})

    monkeypatch.setitem(runner.ANALYSES, "landscape_1d", moved)
    monkeypatch.setitem(runner.ANALYSES, "sharpness", lambda *a: ran.append("second"))
    with pytest.raises(SystemExit, match="removed or replaced"):
        _analyze(reader, spec, "--what", "landscape_1d,sharpness")
    assert ran == ["first"] and not root.exists()


def test_the_run_is_known_from_before_its_checkpoint_is_read(trained, monkeypatch):
    import os

    from training_tracker.analysis import StoreBusy, run_place

    reader, spec = trained
    root = reader.paths.root
    real = runner._load_spec

    def swapped(path):
        # While the spec builds its context, another run is put where this one was.
        os.rename(root, root.with_name(root.name + "-moved"))
        root.mkdir()
        return real(path)

    monkeypatch.setattr(runner, "_load_spec", swapped)
    with pytest.raises(SystemExit, match="removed or replaced"):
        _analyze(reader, spec, "--what", "sharpness")
    assert list(root.iterdir()) == []
    root.rmdir()
    os.rename(root.with_name(root.name + "-moved"), root)
    monkeypatch.setattr(runner, "_load_spec", real)

    # A store whose lock cannot be had in time is not written to without it.
    from training_tracker import analysis
    from training_tracker.store import trash

    monkeypatch.setattr(analysis, "WRITE_WAIT_S", 0.1)
    with trash.store_lock(trash.run_store(root)), pytest.raises(SystemExit, match="moving runs"):
        _analyze(reader, spec, "--what", "sharpness")
    assert issubclass(StoreBusy, TimeoutError) and list_results(root) == []

    # A filesystem that numbers nothing: on Windows the time of making stands in.
    class Unnumbered:
        st_dev, st_ino, st_ctime_ns = 3, 0, 77

    monkeypatch.setattr(analysis.os, "stat", lambda path: Unnumbered)
    monkeypatch.setattr(analysis.sys, "platform", "win32")
    assert run_place(root) == (3, 0, 77)
    monkeypatch.setattr(analysis.sys, "platform", "linux")
    assert run_place(root) == (3,)


def test_the_checkpoint_is_read_with_the_run_held(trained, monkeypatch):
    from training_tracker.store import trash

    reader, spec = trained
    home = trash.run_store(reader.paths.root)
    held = []
    real = runner.load_checkpoint

    def watched(path):
        try:
            with trash.store_lock(home, 0):
                held.append(False)
        except trash.StoreBusy:
            held.append(True)
        return real(path)

    monkeypatch.setattr(runner, "load_checkpoint", watched)
    assert _analyze(reader, spec, "--what", "sharpness") == 0
    assert held == [True]


def test_a_run_that_is_training_or_closing_is_written_to_without_the_stores_lock(
    store, monkeypatch
):
    from training_tracker.analysis import Sink, StoreBusy
    from training_tracker.sdk.callbacks import Callback
    from training_tracker.store import trash

    recorded = []

    class AtTheEnd(Callback):
        def on_run_end(self, ctx):
            # The run is closing: its status still holds it, and no lock is asked for.
            recorded.append(Sink(ctx["run"], step=3).record("note", "last", {"x": 1})["name"])
            recorded.append(Sink(ctx["run"].dir, step=3).record("note", "by-dir", {"x": 1})["name"])

    run = tt.init(project="p", argv=[])
    run.callbacks.add(AtTheEnd())
    real = trash.os.open

    def refused(path, *args, **kwargs):
        if str(path).endswith(trash.LOCK_NAME):
            raise PermissionError("no lock file")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(trash.os, "open", refused)
    # By its directory, while it trains, as by the run itself.
    Sink(run.dir, step=1).record("note", "during", {"x": 1})
    kept = Sink(run, step=2)
    run.finish()
    assert recorded == ["last", "by-dir"]
    # Once it is closed, neither form writes without the lock.
    for sink in (kept, Sink(run.dir, step=2)):
        with pytest.raises(StoreBusy):
            sink.record("note", "after", {"x": 1})


def test_only_the_process_that_owns_a_run_writes_without_the_lock(store, monkeypatch):
    import os

    from training_tracker.analysis import Sink, StoreBusy
    from training_tracker.sdk import run as run_module
    from training_tracker.sdk.callbacks import Callback
    from training_tracker.store import trash

    run = tt.init(project="p", argv=[])
    real = trash.os.open

    def refused(path, *args, **kwargs):
        if str(path).endswith(trash.LOCK_NAME):
            raise PermissionError("no lock file")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(trash.os, "open", refused)
    # The same directory spelt relative to where the script runs is still the run's.
    monkeypatch.chdir(run.dir.parent)
    Sink(run.dir.name, step=1).record("note", "relative", {"x": 1})
    # A forked worker has a copy of the run and is not its owner.
    monkeypatch.setattr(run, "_owner_pid", os.getpid() + 1)
    for target in (run, run.dir):
        with pytest.raises(StoreBusy):
            Sink(target, step=1).record("note", "worker", {"x": 1})
    monkeypatch.setattr(run, "_owner_pid", os.getpid())

    class Interrupted(Callback):
        def on_run_end(self, ctx):
            raise KeyboardInterrupt

    run.callbacks.add(Interrupted())
    kept = Sink(run, step=2)
    with pytest.raises(KeyboardInterrupt):
        run.finish()
    # An ending that was interrupted still ends the exemption.
    assert run._closed is True and run_module._active is None
    with pytest.raises(StoreBusy):
        kept.record("note", "after", {"x": 1})
    if run._sampler is not None:
        run._sampler.stop()
    run._flush_stop.set()


def test_a_run_named_through_a_link_is_still_written_under_its_stores_lock(store, tmp_path):
    import os

    from training_tracker.analysis import Sink, StoreBusy
    from training_tracker.store import trash

    run = tt.init(project="p", argv=[])
    run.finish()
    alias = tmp_path / "alias"
    try:
        os.symlink(run.dir.parent, alias, target_is_directory=True)
    except OSError:
        _winapi = pytest.importorskip("_winapi")
        _winapi.CreateJunction(str(run.dir.parent), str(alias))
    home = trash.run_store(run.dir)
    assert trash.run_store(alias / run.dir.name) is None
    with trash.store_lock(home), pytest.MonkeyPatch.context() as patch:
        from training_tracker import analysis

        patch.setattr(analysis, "WRITE_WAIT_S", 0.1)
        with pytest.raises(StoreBusy):
            Sink(alias / run.dir.name, step=1).record("note", "linked", {"x": 1})


def test_a_store_whose_runs_directory_is_a_link_keeps_its_lock(tmp_path, monkeypatch):
    import os

    from training_tracker import analysis
    from training_tracker.analysis import Sink, StoreBusy
    from training_tracker.store import trash

    home = tmp_path / "home"
    (home / "trash").mkdir(parents=True)
    payload = tmp_path / "elsewhere"
    (payload / "r1").mkdir(parents=True)
    try:
        os.symlink(payload, home / "runs", target_is_directory=True)
    except OSError:
        _winapi = pytest.importorskip("_winapi")
        _winapi.CreateJunction(str(payload), str(home / "runs"))
    root = home / "runs" / "r1"
    assert trash.run_store(root) == home
    monkeypatch.setattr(analysis, "WRITE_WAIT_S", 0.1)
    with trash.store_lock(home), pytest.raises(StoreBusy):
        Sink(root, step=1).record("note", "linked", {"x": 1})


def test_two_stores_that_share_one_runs_directory_are_both_locked(tmp_path, monkeypatch):
    import os

    from training_tracker import analysis
    from training_tracker.analysis import Sink, StoreBusy
    from training_tracker.store import trash
    from training_tracker.store.analysis import list_results

    first, second = tmp_path / "a-store", tmp_path / "b-store"
    (first / "trash").mkdir(parents=True)
    (second / "trash").mkdir(parents=True)
    (second / "runs" / "r1").mkdir(parents=True)
    try:
        os.symlink(second / "runs", first / "runs", target_is_directory=True)
    except OSError:
        _winapi = pytest.importorskip("_winapi")
        _winapi.CreateJunction(str(second / "runs"), str(first / "runs"))
    linked, direct = first / "runs" / "r1", second / "runs" / "r1"
    assert trash.run_store(linked) == first and trash.run_store(direct) == second
    monkeypatch.setattr(analysis, "WRITE_WAIT_S", 0.1)
    # A command may move the run through either store the sink's own spelling leads to.
    # From the real directory nothing says that another store links to it.
    for home, spelt in ((first, linked), (second, linked), (second, direct)):
        with trash.store_lock(home), pytest.raises(StoreBusy):
            Sink(spelt, step=1).record("note", "shared", {"x": 1})
    assert list_results(direct) == []
    Sink(linked, step=1).record("note", "shared", {"x": 1})
    assert len(list_results(direct)) == 1
    # Two directories that a filesystem numbers alike, with no number, are still two.
    real_stat = os.stat

    class Numberless:
        def __init__(self, found):
            self.st_dev, self.st_ino, self.st_ctime_ns = 7, 0, found.st_ctime_ns

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "stat", lambda path, *a, **k: Numberless(real_stat(path, *a, **k)))
        assert analysis._same_directory(first / "trash", second / "trash") is False
        assert analysis._same_directory(direct, second / "runs" / "." / "r1") is True
    assert analysis._same_directory(direct, linked) is True
    # A store is one store however it is spelt, and two stores are two.
    assert analysis._store_identity(first) != analysis._store_identity(second)
    assert analysis._store_identity(first / "trash" / "..") == analysis._store_identity(first)
    shouted = tmp_path / "A-STORE"
    if shouted.exists():
        # A volume that ignores case, where the platform's own folding may not (macOS).
        monkeypatch.setattr(os.path, "normcase", lambda path: path)
        assert analysis._store_identity(shouted) == analysis._store_identity(first)


def test_the_kinds_of_device_a_model_is_on_are_all_counted():
    from types import SimpleNamespace

    class Spread(torch.nn.Module):
        def parameters(self, recurse=True):
            return iter([SimpleNamespace(device="cpu"), SimpleNamespace(device="cuda:0")])

        def buffers(self, recurse=True):
            return iter([SimpleNamespace(device="cuda:1")])

    # A frozen scalar left on the CPU beside weights on a GPU is two kinds, not the first.
    assert runner._model_kinds(Spread()) == {"cpu", "cuda"}
    assert runner._model_kinds(torch.nn.Linear(2, 2)) == {"cpu"}
    assert runner._model_kinds(torch.nn.ReLU()) == set()
