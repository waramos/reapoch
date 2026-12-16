"""The arithmetic of a search: seed noise, candidates, cuts, the forecast and the report."""

from __future__ import annotations

import math
import statistics
from types import SimpleNamespace

import pytest

from training_tracker.store import search


class FakeRun:
    """What `search` reads of a run: its series, status, seed and checkpoints."""

    def __init__(self, run_id, series, *, seed=None, started=0.0, checkpoints=()):
        self.id = run_id
        self._series = series
        self._seed = seed
        self._started = started
        self._checkpoints = list(checkpoints)

    def series(self, keys=None):
        return {k: v for k, v in self._series.items() if keys is None or k in keys}

    def provenance(self):
        return {"seed": {"value": self._seed}} if self._seed is not None else {}

    def status(self):
        return {"started_at": self._started}

    def meta(self):
        return {}

    def checkpoints(self):
        return self._checkpoints


def scored(run_id, values, seed=None, steps=None):
    steps = steps or [10 * (k + 1) for k in range(len(values))]
    points = [(step, float(step), value) for step, value in zip(steps, values, strict=True)]
    return FakeRun(run_id, {"val/score": points}, seed=seed)


# --- noise ------


def test_noise_is_the_spread_between_seeds_at_each_evaluation():
    runs = [
        scored("a", [0.2, 0.80, 0.90], seed=0),
        scored("b", [0.6, 0.82, 0.90], seed=1),
        scored("c", [0.1, 0.78, 0.91], seed=2),
    ]
    measured = search.noise(runs, "val/score")
    assert measured["runs"] == ["a", "b", "c"] and measured["seeds"] == [0, 1, 2]
    rows = measured["evaluations"]
    assert [row["evaluation"] for row in rows] == [1, 2, 3]
    assert [row["step"] for row in rows] == [10, 20, 30]
    assert rows[0]["mean"] == pytest.approx(0.3)
    assert rows[0]["spread"] == pytest.approx(statistics.stdev([0.2, 0.6, 0.1]))
    assert rows[1]["spread"] == pytest.approx(0.02)
    # Three runs say little about a spread, and the result says how little.
    assert any("between 0.52 and 6.3 times" in note for note in measured["notes"])


def test_noise_says_what_it_could_not_line_up():
    runs = [
        scored("a", [0.2, 0.8, 0.9], steps=[10, 20, 30]),
        scored("b", [0.3, 0.7], steps=[10, 25]),
    ]
    measured = search.noise(runs, "val/score")
    assert len(measured["evaluations"]) == 2
    notes = " ".join(measured["notes"])
    assert "a different number of times" in notes and "not evaluate at the same steps" in notes
    assert "recorded the same seed, or none" in notes
    with pytest.raises(ValueError, match="at least two runs"):
        search.noise(runs[:1], "val/score")
    with pytest.raises(ValueError, match=r"never logged 'val/dice' \(it logged: val/score\)"):
        search.noise(runs, "val/dice")


def test_a_difference_is_clear_only_from_where_the_spread_stays_small():
    spreads = [0.2, 0.001, 0.05, 0.002, 0.001]
    measured = {"evaluations": [{"evaluation": k + 1, "spread": s} for k, s in enumerate(spreads)]}
    # 0.01 clears 2.83 * 0.002 and 2.83 * 0.001, not 2.83 * 0.05: epoch 2 is quiet, epoch 3 not.
    assert search.earliest_clear(measured, 0.01) == 4
    assert search.earliest_clear(measured, -0.01) == 4
    assert search.earliest_clear(measured, 1.0) == 1
    assert search.earliest_clear(measured, 0.001) is None
    assert search.CLEAR == pytest.approx(2 * math.sqrt(2))


# --- candidates ------


def test_a_space_is_parsed_and_sampled_the_same_for_the_same_seed():
    space = dict(
        search.parse_space(text)
        for text in (
            "lr=log:1e-4:1e-2",
            "width=int:2:5",
            "drop=float:0:0.5",
            "act=choice:relu,gelu",
        )
    )
    assert space["lr"] == {"kind": "log", "low": 1e-4, "high": 1e-2}
    assert space["act"] == {"kind": "choice", "values": ["relu", "gelu"]}
    drawn = search.sample_space(space, 200, seed=3)
    assert drawn == search.sample_space(space, 200, seed=3)
    assert drawn != search.sample_space(space, 200, seed=4)
    rates = [float(candidate["lr"]) for candidate in drawn]
    assert all(1e-4 <= rate <= 1e-2 for rate in rates)
    # Uniform in the logarithm: about half the rates fall below the geometric middle.
    assert 70 < sum(rate < 1e-3 for rate in rates) < 130
    assert {candidate["width"] for candidate in drawn} == {"2", "3", "4", "5"}
    assert {candidate["act"] for candidate in drawn} == {"relu", "gelu"}
    assert all(0 <= float(candidate["drop"]) <= 0.5 for candidate in drawn)


@pytest.mark.parametrize(
    "text",
    ["lr", "lr=", "lr=log", "lr=log:1:2:3", "lr=log:0:1", "lr=float:2:1", "n=int:1.5:3",
     "act=choice:relu", "lr=cosine:1:2", "n=int:0:inf", "n=int:nan:1"],
)  # fmt: skip
def test_a_space_that_cannot_be_read_is_refused(text):
    with pytest.raises(ValueError):
        search.parse_space(text)


@pytest.mark.parametrize(
    "text",
    ["lr=float:0:inf", "lr=log:1e-4:inf", "lr=float:-inf:0", "lr=float:nan:1", "lr=log:nan:1",
     "lr=float:0:1e400"],
)  # fmt: skip
def test_an_end_that_is_not_a_finite_number_is_refused(text):
    # float() reads each of these. Drawn between such ends every value is inf or nan, and
    # every trial would train with it; nan was refused before only because it compares false.
    with pytest.raises(ValueError, match=r"^'lr=\S+': LOW and HIGH must be finite numbers$"):
        search.parse_space(text)


@pytest.mark.parametrize("text", ["lr=float:-1e308:1e308", "lr=float:-9e307:9e307"])
def test_ends_too_far_apart_to_draw_between_are_refused(text):
    # A value is drawn as LOW + (HIGH - LOW) * a fraction, and here HIGH - LOW is inf.
    with pytest.raises(ValueError, match=r"^'lr=\S+': HIGH - LOW must be a finite number$"):
        search.parse_space(text)
    space = dict([search.parse_space("lr=float:-8e307:8e307")])
    assert all(math.isfinite(float(c["lr"])) for c in search.sample_space(space, 50, seed=1))


# --- cuts ------


def test_each_cut_keeps_the_best_third_unless_told():
    assert search.keep_counts(9, [2, 5]) == [3, 1]
    assert search.keep_counts(10, [1, 2, 4]) == [4, 2, 1]
    assert search.keep_counts(9, [2, 5], [4]) == [4, 2]
    assert search.keep_counts(2, [2, 5], [5, 5]) == [2, 2]  # never more than reached the cut
    assert search.keep_counts(1, [2]) == [1]
    with pytest.raises(ValueError, match="at least one"):
        search.keep_counts(9, [2], [0])
    with pytest.raises(ValueError, match="2 keep counts were given for 1 cut"):
        search.keep_counts(9, [2], [3, 1])


def test_ranking_puts_the_best_first_and_a_missing_value_last():
    values = {1: 0.5, 2: None, 3: 0.9, 4: float("nan"), 5: 0.7}
    assert search.rank(values, "max") == [3, 5, 1, 2, 4]
    assert search.rank(values, "min") == [1, 5, 3, 2, 4]
    assert search.rank({1: 0.5, 2: 0.5}, "max") == [1, 2]


# --- the forecast ------


def test_the_stages_of_a_search_and_what_they_cost():
    keep = search.keep_counts(9, [2, 5])
    work = search.stages(9, [2, 5], keep, epochs=8, confirm_seeds=2, audit=1)
    assert [(s["name"], s["runs"], s["epochs"], s["resumed"]) for s in work] == [
        ("to epoch 2", 9, 2, False),
        ("to epoch 5", 3, 3, True),
        ("to the end (epoch 8)", 1, 3, True),
        ("audit: cut candidates trained on", 1, 6, True),
        ("the best again on new seeds", 2, 8, False),
    ]
    pace = {"start_seconds": 10.0, "epoch_seconds": 60.0, "checkpoint_bytes": 5_000_000}
    plan = search.forecast(work, pace, epochs=8)
    assert plan["epochs"] == 18 + 9 + 3 + 6 + 16
    assert plan["full_runs"] == pytest.approx(52 / 8)
    # Every stage of every run pays the start again.
    assert plan["seconds"] == pytest.approx(52 * 60 + (9 + 3 + 1 + 1 + 2) * 10)
    # Set against the nine trained to the end and the same two repeats.
    assert plan["grid_full_runs"] == 11 and plan["grid_seconds"] == pytest.approx(11 * 490)
    assert plan["runs"] == 11 and plan["disk_bytes"] == 11 * 3 * 5_000_000
    assert work[0]["seconds"] == pytest.approx(9 * (10 + 120))

    # Without the extras, three cuts of nine candidates are the work of 3.75 trainings.
    plain = search.forecast(search.stages(9, [2, 5], keep, 8), pace, 8)
    assert plain["full_runs"] == pytest.approx(30 / 8)
    assert search.fitting(plain["seconds"], pace, [2, 5], [], 8, 0, 0, most=9) == 9
    assert search.fitting(plain["seconds"] - 1, pace, [2, 5], [], 8, 0, 0, most=9) == 8
    assert search.fitting(60, pace, [2, 5], [], 8, 0, 0, most=9) == 0


def test_stages_refuse_cuts_that_are_not_in_order_or_not_before_the_end():
    with pytest.raises(ValueError, match="before the end of training"):
        search.stages(4, [2, 8], [2, 1], epochs=8)
    with pytest.raises(ValueError, match="each larger than the last"):
        search.stages(4, [5, 2], [2, 1], epochs=8)
    with pytest.raises(ValueError, match="each larger than the last"):
        search.stages(4, [0], [2], epochs=8)


def test_the_pace_of_a_run_is_read_from_its_evaluations():
    points = [(10, 130.0, 0.5), (20, 190.0, 0.6), (30, 250.0, 0.7), (40, 330.0, 0.8)]
    run = FakeRun(
        "r", {"val/score": points}, started=100.0, checkpoints=[{"size": 400}, {"size": 500}]
    )
    pace = search.timing(run, "val/score")
    assert pace["epochs"] == 4 and pace["epoch_seconds"] == 60.0
    assert pace["checkpoint_bytes"] == 500 and pace["checkpoints_kept"] == 2
    # The first evaluation took 30 s and an epoch takes 60 s: nothing is left for a start.
    assert pace["start_seconds"] == 0.0
    slow_start = FakeRun("s", {"val/score": [(10, 200.0, 0.5), (20, 260.0, 0.6)]}, started=100.0)
    assert search.timing(slow_start, "val/score")["start_seconds"] == pytest.approx(40.0)
    with pytest.raises(ValueError, match="never logged"):
        search.timing(run, "val/loss")


def test_the_learning_rate_at_a_cut_says_whether_it_was_still_rising():
    def rate(values, name="lr"):
        return search.learning_rate(
            FakeRun("r", {name: [(k, 0.0, v) for k, v in enumerate(values)]})
        )

    assert rate([0.1, 0.2, 0.3, 0.4])["rising"] is True
    assert rate([0.1, 0.4, 0.4, 0.4])["rising"] is False  # warmed up, then held
    falling = rate([0.1, 0.4, 0.3, 0.2], name="train/lr")
    assert falling == {"metric": "train/lr", "last": 0.2, "peak": 0.4, "rising": False}
    assert rate([0.3, 0.3, 0.3])["rising"] is False
    assert search.learning_rate(FakeRun("r", {"val/score": [(1, 0.0, 0.5)]})) is None


# --- the report ------


def candidate(number, cut_values, final=None, kept=(), ranks=(), **more):
    cuts = [
        {"value": value, "epochs": 2 * (i + 1), "kept": keep, "rank": place}
        for i, (value, keep, place) in enumerate(zip(cut_values, kept, ranks, strict=True))
    ]
    return {
        "id": number,
        "params": {"lr": str(number)},
        "run": f"run-{number}",
        "state": "finished" if final is not None else "cut",
        "cuts": cuts,
        "final": None if final is None else {"value": final},
        "audit": False,
        **more,
    }


def a_search(**changes):
    record = {
        "id": "sweep-test",
        "state": "done",
        "metric": "val/score",
        "mode": "max",
        "cuts": [2, 4],
        "candidates": [
            candidate(1, [0.80, 0.86], final=0.90, kept=(True, True), ranks=(2, 1)),
            candidate(2, [0.82, 0.85], kept=(True, False), ranks=(1, 2)),
            candidate(3, [0.79], kept=(False,), ranks=(3,)),
            candidate(4, [0.40], kept=(False,), ranks=(4,)),
        ],
        "confirm": [],
    }
    record.update(changes)
    return record


def test_the_report_sets_each_cuts_margin_against_the_seed_noise():
    noise = {"evaluations": [{"evaluation": 2, "spread": 0.02}, {"evaluation": 4, "spread": 0.001}]}
    summary = search.report(a_search(), noise)
    first, second = summary["cuts"]
    assert first["kept"] == [2, 1] and first["cut"] == [3, 4]
    assert first["margin"] == pytest.approx(0.01) and first["spread"] == 0.02
    assert first["clear"] is False
    assert second["margin"] == pytest.approx(0.01) and second["clear"] is True
    assert summary["winner"] == 1 and summary["order"] == [1]
    text = " ".join(summary["sentences"])
    assert "At epoch 2 the cut kept 2 of 4" in text
    assert "inside the noise, so which of the two was kept is partly luck" in text
    assert "against a seed spread of 0.001: clear of the noise" in text
    assert "on one seed. Without more seeds it cannot be told from a lucky run" in text

    # Without a noise measurement the margin is given and nothing is claimed about it.
    alone = search.report(a_search())
    assert alone["cuts"][0]["clear"] is None
    assert "seed spread" not in " ".join(alone["sentences"])


def test_a_candidate_whose_final_stage_failed_is_not_the_winner():
    record = a_search()
    record["candidates"][0]["final"]["failed"] = "the run failed"
    record["candidates"][1]["final"] = {"value": 0.88}
    assert search.report(record)["winner"] == record["candidates"][1]["id"]


def test_the_report_says_what_the_first_cut_would_have_cost_and_reads_an_audit():
    record = a_search()
    record["candidates"][1]["final"] = {"value": 0.88}  # the survivor that led at the first cut
    record["candidates"][2].update(final={"value": 0.93}, audit=True)  # cut, trained on anyway
    summary = search.report(record)
    assert summary["order"] == [3, 1, 2] and summary["winner"] == 3
    held = summary["held"]
    assert held["best_at_cut"] == 2 and held["best_at_end"] == 3 and held["same"] is False
    assert held["lost"] == pytest.approx(0.05)
    text = " ".join(summary["sentences"])
    assert "finished 0.05 behind the best at the end (candidate 3)" in text
    assert "Audit: candidate 3 was cut at epoch 2 and trained on anyway" in text
    assert "the cut dropped the candidate that ends best" in text


def test_the_report_gives_the_winners_mean_over_its_seeds_and_minds_the_direction():
    again = [
        {"candidate": 1, "seed": "1", "value": 0.88, "run": "x"},
        {"candidate": 1, "seed": "2", "value": 0.92, "run": "y"},
    ]
    record = a_search(confirm=again)
    record["candidates"][1]["final"] = {"value": 0.89}
    summary = search.report(record)
    assert summary["confirmed"]["mean"] == pytest.approx(0.90)
    assert summary["confirmed"]["spread"] == pytest.approx(0.02)
    text = " ".join(summary["sentences"])
    assert "with 2 more seed(s) its mean is 0.9 with a spread of 0.02" in text
    assert "The runner-up (candidate 2) scored 0.89 on one seed, 0.01 behind that mean" in text
    assert "the best at the first cut (candidate 2) finished 0.01 behind" in text

    # Smaller is better: the same numbers as losses turn the order round.
    losses = a_search(mode="min")
    losses["candidates"][1]["final"] = {"value": 0.89}
    summary = search.report(losses)
    assert summary["winner"] == 2 and summary["order"] == [2, 1]


def test_the_report_describes_each_batchs_cut_by_itself():
    record = a_search(cuts=[2])
    record["candidates"] = [
        candidate(1, [0.80], final=0.90, kept=(True,), ranks=(1,), batch=1),
        candidate(2, [0.70], kept=(False,), ranks=(2,), batch=1),
        # A later batch whose every candidate is weaker than the one the first batch cut.
        candidate(3, [0.60], final=0.65, kept=(True,), ranks=(1,), batch=2),
        candidate(4, [0.55], kept=(False,), ranks=(2,), batch=2),
    ]
    summary = search.report(record)
    first, second = summary["cuts"]
    assert (first["batch"], first["kept"], first["cut"]) == (1, [1], [2])
    assert (second["batch"], second["kept"], second["cut"]) == (2, [3], [4])
    assert first["margin"] == pytest.approx(0.10) and second["margin"] == pytest.approx(0.05)
    text = " ".join(summary["sentences"])
    assert "In batch 1, at epoch 2 the cut kept 1 of 2" in text
    assert "In batch 2, at epoch 2 the cut kept 1 of 2" in text
    assert summary["winner"] == 1


def test_the_report_names_a_cut_inside_the_warm_up_and_a_failed_candidate():
    record = a_search()
    for entry in (c["cuts"][0] for c in record["candidates"]):
        entry["lr"] = {"metric": "lr", "last": 0.1, "peak": 0.1, "rising": True}
    record["candidates"][3]["cuts"][0] = {"value": None, "failed": "the run failed", "kept": False}
    summary = search.report(record)
    assert summary["cuts"][0]["failed"] == [4] and summary["cuts"][0]["reached"] == 4
    assert summary["cuts"][0]["cut"] == [3]
    assert "The learning rate was still rising at epoch 2 for 3 of 3 candidates" in " ".join(
        summary["sentences"]
    )
    assert SimpleNamespace(**summary).state == "done"
