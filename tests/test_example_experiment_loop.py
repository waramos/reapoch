"""Tests for the energy-budgeted experiment loop example."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "experiment_loop"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


loop = _load_module("experiment_loop_module", EXAMPLE_DIR / "loop.py")


def _strict_json_loads(text: str) -> Any:
    def reject(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(text, parse_constant=reject)


# --- Pure decision functions ------------------------------------------------


def test_neighbours_steps_bounds_tried_and_prefer():
    base = {"lr": 0.0003, "width": 32, "weight_decay": 0.0, "dropout": 0.0}
    props = loop.neighbours(base, set(), None)
    changes = [(p.key, p.new_value, p.direction) for p in props]
    assert changes == [
        ("lr", 0.0009, "up"),
        ("lr", 0.0001, "down"),
        ("width", 64, "up"),
        ("width", 16, "down"),
        ("weight_decay", 0.0001, "up"),
        ("dropout", 0.1, "up"),
    ]
    for p in props:
        diffs = [k for k in base if p.settings[k] != base[k]]
        assert diffs == [p.key]

    # Preferring down puts the step down first; dropout at 0.5 cannot go higher.
    at_top = {"lr": 0.0003, "width": 32, "weight_decay": 0.0003, "dropout": 0.5}
    tried = [
        {"lr": 0.0001, "width": 32, "weight_decay": 0.0003, "dropout": 0.5},
    ]
    props_down = loop.neighbours(at_top, tried, "down")
    down_changes = [(p.key, p.new_value, p.direction) for p in props_down]
    assert down_changes == [
        ("lr", 0.0009, "up"),
        ("width", 16, "down"),
        ("width", 64, "up"),
        ("weight_decay", 0.0001, "down"),
        ("weight_decay", 0.0009, "up"),
        ("dropout", 0.4, "down"),
    ]

    # No fixed upper bound: after moving lr up to 0.0009, 0.0027 is proposed.
    stepped = {"lr": 0.0009, "width": 32, "weight_decay": 0.0, "dropout": 0.0}
    props_next = loop.neighbours(stepped, [base], "up")
    assert props_next[0].key == "lr"
    assert props_next[0].new_value == 0.0027
    assert all(loop.settings_key(p.settings) != loop.settings_key(base) for p in props_next)


def test_decide_clear_noisy_and_worse():
    clear = loop.decide([0.85, 0.86, 0.855], [0.75, 0.76, 0.755])
    assert clear.kept is True
    assert clear.candidate_mean == pytest.approx(0.855)
    assert clear.incumbent_mean == pytest.approx(0.755)
    assert clear.margin_found > clear.margin_needed

    noisy = loop.decide([0.79, 0.83, 0.81], [0.78, 0.82, 0.80])
    assert noisy.kept is False
    assert 0.0 < noisy.margin_found <= noisy.margin_needed

    worse = loop.decide([0.70, 0.72, 0.71], [0.78, 0.79, 0.80])
    assert worse.kept is False
    assert worse.margin_found < 0.0

    single = loop.decide([0.99], [0.50])
    assert single.kept is False


def test_screen_and_can_afford():
    assert loop.screen(0.77, [0.78, 0.80, 0.82]) is False
    assert loop.screen(0.78, [0.78, 0.80, 0.82]) is True
    assert loop.screen(0.85, [0.78, 0.80, 0.82]) is True

    assert loop.can_afford(10.0, 2.0, 4.0, 16.0) is True
    assert loop.can_afford(9.5, 2.0, 4.0, 16.0) is True
    assert loop.can_afford(10.1, 2.0, 4.0, 16.0) is False


# --- Fake Tool and run_loop -------------------------------------------------


class FakeTool:
    """In-memory stand-in for `Tool` driven by a deterministic metric function."""

    def __init__(
        self,
        *,
        measured: bool = True,
        used_gpu: bool | None = True,
        energy_kwh: float = 0.001,
        total_energy_kwh: float | None = None,
        cost: float | None = 0.00025,
        currency: str | None = "GBP",
        price_per_kwh: float | None = 0.25,
    ) -> None:
        self.measured = measured
        self.used_gpu = used_gpu
        self.energy_kwh = energy_kwh
        self.total_energy_kwh = total_energy_kwh
        self.cost = cost
        self.currency = currency
        self.price_per_kwh = price_per_kwh
        self.started: list[dict[str, Any]] = []
        self.runs: dict[str, dict[str, Any]] = {}
        self.logged: list[tuple[str, str, str]] = []
        self.failing: set[str] = set()
        self.daily_price: dict[str, Any] | None = None

    def _score(self, s: dict[str, Any]) -> float:
        lr = float(s["lr"])
        # Best at lr 0.00027; a lower rate and a narrower model are clearly worse than the start.
        lr_bonus = {0.00001: -0.08, 0.00003: 0.0, 0.00009: 0.08, 0.00027: 0.14}.get(lr, -0.05)
        width = int(s["width"])
        width_bonus = 0.0 if width == 16 else (-0.06 if width < 16 else 0.002)
        wd_bonus = 0.0 if float(s["weight_decay"]) == 0.0 else -0.01
        drop_bonus = 0.0 if float(s["dropout"]) == 0.0 else -0.06
        seed_noise = (int(s["seed"]) - 1) * 0.002
        base = 0.72 if s.get("final_test") else 0.74
        return base + lr_bonus + width_bonus + wd_bonus + drop_bonus + seed_noise

    def start(
        self,
        name: str,
        settings: dict[str, Any],
        question: str,
        prediction: str,
        baseline: str | None,
        group: str,
    ) -> str:
        rid = f"run-{len(self.started) + 1:03d}"
        rec = {
            "id": rid,
            "name": name,
            "settings": dict(settings),
            "question": question,
            "prediction": prediction,
            "baseline": baseline,
            "group": group,
        }
        self.started.append(rec)
        self.runs[rid] = rec
        return rid

    def wait(self, run_ids: list[str]) -> dict[str, str]:
        return {
            rid: "failed" if self.runs[rid]["name"] in self.failing else "finished"
            for rid in run_ids
        }

    def price(self) -> dict[str, Any] | None:
        return self.daily_price

    def best(self, run_ids: list[str], metric: str) -> list[float | None]:
        return [self._score(self.runs[rid]["settings"]) for rid in run_ids]

    def energy(self, run_ids: list[str]) -> list[Any]:
        return [
            loop.Account(
                measured=self.measured,
                used_gpu=self.used_gpu,
                gpu_energy_kwh=self.energy_kwh if self.measured else None,
                total_energy_kwh=self.total_energy_kwh,
                cost=self.cost,
                currency=self.currency,
                price_per_kwh=self.price_per_kwh,
                sensor="fake",
            )
            for _ in run_ids
        ]

    def log_entry(self, run_id: str, baseline: str, directory: str) -> str:
        self.logged.append((run_id, baseline, directory))
        return f"{directory}/{run_id}.md"


def _make_args(tmp_path: Path, **overrides: Any) -> Any:
    defaults = {
        "budget_wh": 20.0,
        "budget_cost": None,
        "other_watts": None,
        "seeds": 3,
        "max_rounds": 8,
        "epochs": 4,
        "group": "test-group",
        "report": str(tmp_path / "loop-report.json"),
        "log": None,
        "tt": None,
        "backend": None,
        "timeout_minutes": 5.0,
        "dry_run": False,
    }
    defaults.update(overrides)
    return loop.argparse.Namespace(**defaults)


def test_run_loop_search_screening_incumbent_and_budget(tmp_path):
    tool = FakeTool(energy_kwh=0.001)  # 1.0 Wh per run; reserve = 2.0 Wh
    log_dir = tmp_path / "log"
    # Budget 13.0 Wh: baseline=3 (3 Wh), r1 lr=9e-05 kept=3 (6 Wh), r2 lr=0.00027 kept=3 (9 Wh),
    # r3 lr=0.00081 screened out=1 (10 Wh), then r4 width=32 s0 allowed (10+1+2=13<=13 -> 11 Wh),
    # next run stopped before breaking budget (11+1+2=14>13), plus 2 final tests -> 13 Wh <= 13 Wh.
    args = _make_args(tmp_path, budget_wh=13.0, log=str(log_dir))
    report = loop.run_loop(tool, args)

    assert report["exit_code"] == 0
    assert len(report["baseline"]["run_ids"]) == 3
    assert report["final_settings"]["lr"] == 0.00027
    assert report["totals"]["energy_wh"] <= 13.0

    # The worse candidate, lr 0.00081, was screened out on one seed.
    screened = [r for r in report["rounds"] if r["reason"].startswith("screened out")]
    assert screened and screened[0]["decision"] == "discarded"
    assert len(screened[0]["run_ids"]) == 1
    assert report["totals"]["skipped_seeds"] >= 2

    # Both final tests ran inside the budget.
    assert report["final_test"]["baseline_run_id"] is not None
    assert report["final_test"]["incumbent_run_id"] is not None
    assert (
        report["final_test"]["incumbent_test_accuracy"]
        > (report["final_test"]["baseline_test_accuracy"])
    )

    # No (settings, seed, final_test) combination trained twice.
    keys = [
        (
            loop.settings_key(r["settings"]),
            r["settings"]["seed"],
            bool(r["settings"].get("final_test")),
        )
        for r in tool.started
    ]
    assert len(keys) == len(set(keys))

    # Every run has question and prediction; every non-baseline run has a baseline id.
    for rec in tool.started:
        assert rec["question"]
        assert rec["prediction"] in ("higher", "unsure")
        if not rec["name"].startswith("baseline-"):
            assert rec["baseline"] is not None

    # The budget stopped it, it says which round, and it never went over.
    assert report["rounds"][-1]["decision"] == "stopped"
    assert "budget" in report["stop_reason"] and "round 4" in report["stop_reason"]
    assert report["budget"]["spent"] <= 13.0
    assert report["totals"]["runs"] == len(tool.started) == 13

    # Each kept change had a log entry drafted against the incumbent it replaced.
    kept = [r for r in report["rounds"] if r["decision"] == "kept"]
    assert [entry[0] for entry in tool.logged] == [r["run_ids"][0] for r in kept]
    assert tool.logged[0][1] == report["baseline"]["run_ids"][0]
    assert tool.logged[1][1] == kept[0]["run_ids"][0]
    assert {entry[2] for entry in tool.logged} == {str(log_dir)}
    parsed = _strict_json_loads(Path(args.report).read_text(encoding="utf-8"))
    assert parsed["run_ids"] == report["run_ids"]


def test_run_loop_unmeasured_stops_with_other_watts_message(tmp_path, capsys):
    for fake in (
        FakeTool(measured=False, energy_kwh=0.0),
        FakeTool(measured=True, used_gpu=False, energy_kwh=0.001, total_energy_kwh=None),
    ):
        args = _make_args(tmp_path)
        report = loop.run_loop(fake, args)
        out = capsys.readouterr().out
        assert report["exit_code"] == 1
        assert "--other-watts" in report["stop_reason"]
        assert "--other-watts" in out
        assert len(fake.started) == 1


def test_run_loop_cost_budget_null_cost_stops_with_price_message(tmp_path, capsys):
    fake = FakeTool(cost=None, price_per_kwh=None, currency=None)
    args = _make_args(tmp_path, budget_wh=None, budget_cost=1.0)
    report = loop.run_loop(fake, args)
    out = capsys.readouterr().out
    assert report["exit_code"] == 1
    assert "energy.price_source" in report["stop_reason"]
    assert "energy.price_per_kwh" in report["stop_reason"]
    assert "energy.price_per_kwh" in out


def test_a_run_too_short_for_the_sensor_stops_the_loop(tmp_path):
    # The tool calls it measured, with no energy: the sensor was not read twice in the run.
    fake = FakeTool(measured=True, used_gpu=True, energy_kwh=0.0)
    report = loop.run_loop(fake, _make_args(tmp_path))
    assert report["exit_code"] == 1
    assert "--epochs" in report["stop_reason"]
    assert len(fake.started) == 1
    assert report["final_test"]["baseline_run_id"] is None


def test_a_candidate_whose_run_fails_is_discarded_and_the_loop_goes_on(tmp_path):
    fake = FakeTool(energy_kwh=0.001)
    fake.failing = {"r1-lr-up-s0"}
    report = loop.run_loop(fake, _make_args(tmp_path, budget_wh=40.0, max_rounds=2))
    first, second = report["rounds"]
    assert first["decision"] == "discarded" and "did not finish" in first["reason"]
    assert len(first["run_ids"]) == 1
    assert second["change"]["key"] == "lr" and second["change"]["direction"] == "down"
    assert report["exit_code"] == 0


def test_when_nothing_is_kept_one_test_run_answers_for_both(tmp_path):
    fake = FakeTool(energy_kwh=0.001)
    report = loop.run_loop(fake, _make_args(tmp_path, budget_wh=40.0, max_rounds=0))
    tests = [r for r in fake.started if r["settings"].get("final_test")]
    assert len(tests) == 1
    final = report["final_test"]
    assert final["baseline_run_id"] == final["incumbent_run_id"] == tests[0]["id"]
    assert final["baseline_test_accuracy"] == final["incumbent_test_accuracy"]
    assert report["stop_reason"] == "--max-rounds (0) reached"


def test_a_budget_in_money_is_kept_in_money_and_says_what_it_is_worth(tmp_path, capsys):
    # 1 Wh a run at 0.25 a kWh is 0.00025 a run; the reserve is two runs.
    fake = FakeTool(energy_kwh=0.001, cost=0.00025, currency="GBP", price_per_kwh=0.25)
    fake.daily_price = {
        "source": "octopus-agile:AGILE-24-10-01:A",
        "cost_price_per_kwh": 0.25,
        "currency": "GBP",
        "date": "2026-11-18",
        "kind": "retail tariff's unit rate",
    }
    args = _make_args(tmp_path, budget_wh=None, budget_cost=0.002)
    report = loop.run_loop(fake, args)
    out = capsys.readouterr().out
    assert "budget: 0.002 GBP, about 8.0 Wh at today's mean price" in out
    assert "price: octopus-agile:AGILE-24-10-01:A, 0.2500 GBP/kWh" in out
    assert report["budget"]["kind"] == "cost" and report["budget"]["currency"] == "GBP"
    assert report["budget"]["spent"] <= 0.002 + 1e-12
    assert report["totals"]["cost"] == pytest.approx(0.00025 * report["totals"]["runs"])
    assert report["totals"]["runs"] == 8


def test_cli_dry_run_and_usage_errors(capsys):
    assert loop.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "1. lr: 3e-05 -> 9e-05" in out

    with pytest.raises(SystemExit) as exc:
        loop.main(["--budget-wh", "10", "--seeds", "1"])
    assert exc.value.code == 2


# --- Tool subprocess argument lists and JSON handling -----------------------


def test_tool_builds_commands_and_handles_wait_and_nonjson(monkeypatch, tmp_path):
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        assert kwargs["encoding"] == "utf-8"
        assert "timeout" in kwargs
        if "run" in cmd:
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"id": "r1"}), "")
        if "wait" in cmd:
            doc = {"runs": [{"id": "r1", "state": "failed"}], "pending": [], "timed_out": False}
            return subprocess.CompletedProcess(cmd, 5, json.dumps(doc), "")
        if "show" in cmd:
            doc = {"declarations": {"metrics": {"val/accuracy": {"best": {"value": 0.81}}}}}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(doc), "")
        if "compare" in cmd:
            doc = {
                "declared": {
                    "metrics": {"val/accuracy": {"best": [{"value": 0.81}, {"value": 0.84}]}}
                }
            }
            return subprocess.CompletedProcess(cmd, 0, json.dumps(doc), "")
        if "energy" in cmd:
            doc = {
                "runs": [
                    {
                        "measured": True,
                        "used_gpu": False,
                        "gpu_energy_kwh": 0.001,
                        "total_energy_kwh": 0.005,
                        "cost": 0.001,
                        "currency": "GBP",
                        "price_per_kwh": 0.2,
                        "sensor": "none",
                    }
                ]
            }
            return subprocess.CompletedProcess(cmd, 0, json.dumps(doc), "")
        if "log-entry" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "notes/entry.md\n", "")
        if "price" in cmd:
            doc = {"source": "energinet:DK1", "cost_price_per_kwh": 0.16, "currency": "EUR"}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(doc), "")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(loop.subprocess, "run", fake_run)
    tool = loop.Tool(tt_path="tt", workdir=tmp_path, other_watts=65.0, backend="cpu")

    rid = tool.start(
        "n1",
        {"lr": 0.0009, "final_test": True},
        "Does lr help?",
        "higher",
        "r0",
        "grp1",
    )
    assert rid == "r1"
    start_cmd = calls[-1]
    assert start_cmd[:3] == ["tt", "run", "--detach"]
    assert "--predict" in start_cmd
    assert start_cmd[start_cmd.index("--predict") + 1] == "higher"
    assert start_cmd[start_cmd.index("--backend") + 1] == "cpu"
    sep = start_cmd.index("--")
    assert start_cmd[sep + 1 : sep + 3] == [sys.executable, "train.py"]
    assert start_cmd[sep + 3 :] == ["lr=0.0009", "final_test=true"]

    # Non-zero wait exit (5) still returns the parsed JSON state.
    assert tool.wait(["r1"]) == {"r1": "failed"}
    assert tool.best(["r1"], "val/accuracy") == [0.81]
    assert calls[-1] == ["tt", "show", "r1", "--json"]
    assert tool.best(["r1", "r2"], "val/accuracy") == [0.81, 0.84]
    assert calls[-1] == ["tt", "compare", "r1", "r2", "--json"]

    (acc,) = tool.energy(["r1"])
    assert "--other-watts" in calls[-1]
    assert acc.total_energy_kwh == 0.005
    assert tool.log_entry("r1", "r0", "notes") == "notes/entry.md"
    assert calls[-1] == ["tt", "log-entry", "r1", "--baseline", "r0", "-o", "notes"]
    assert tool.price()["source"] == "energinet:DK1"

    # Non-JSON stdout raises ToolError naming the command and stderr.
    monkeypatch.setattr(
        loop.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "not json", "bad store"),
    )
    with pytest.raises(loop.ToolError) as err:
        tool.wait(["r1"])
    assert "bad store" in str(err.value)
    assert "wait" in str(err.value)


# --- train.py integration with Reapoch --------------------------------------


def test_train_records_declared_primary_and_respects_final_test(store, monkeypatch):
    pytest.importorskip("torch")
    from training_tracker.store import list_runs

    train = _load_module("experiment_loop_train", EXAMPLE_DIR / "train.py")
    monkeypatch.setenv("TT_BACKEND", "cpu")

    small = ["train.py", "epochs=1", "width=8", "train_examples=640"]
    monkeypatch.setattr(sys, "argv", [*small, "seed=0"])
    train.main()
    monkeypatch.setattr(sys, "argv", [*small, "seed=1", "final_test=true"])
    train.main()

    runs = list_runs()
    assert len(runs) == 2
    first = next(r for r in runs if not r.config().get("final_test"))
    second = next(r for r in runs if r.config().get("final_test"))
    assert first.declarations()["primary"] == "val/accuracy"
    assert "val/accuracy" in first.summary()
    assert "test/accuracy" not in first.summary()

    assert second.declarations()["primary"] == "val/accuracy"
    assert second.declarations()["metrics"]["test/accuracy"]["split"] == "test"
    assert "test/accuracy" in second.summary()


def test_train_data_independent_of_training_seed():
    torch = pytest.importorskip("torch")
    import training_tracker as tt

    train = _load_module("experiment_loop_train", EXAMPLE_DIR / "train.py")
    tt.seed_everything(1)
    (tr1, y_tr1), (val1, y_val1), (te1, y_te1) = train.make_data(data_seed=0)
    tt.seed_everything(99)
    (tr2, y_tr2), (val2, y_val2), (te2, y_te2) = train.make_data(data_seed=0)

    assert len(tr1) == 48000 and len(val1) == 2000 and len(te1) == 2000
    assert torch.equal(y_tr1, y_tr2)
    assert torch.equal(y_val1, y_val2)
    assert torch.equal(y_te1, y_te2)
    assert torch.equal(val1, val2)
    assert int(y_tr1.max()) == train.CLASSES - 1

    # Making the data leaves the training seed's stream where it was.
    tt.seed_everything(7)
    expected = torch.rand(3)
    tt.seed_everything(7)
    train.make_data(data_seed=0, train_examples=640)
    assert torch.equal(torch.rand(3), expected)
