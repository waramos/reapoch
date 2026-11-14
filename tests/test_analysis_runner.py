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
