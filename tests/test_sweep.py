"""A search that trains its candidates in stages, run for real on a small script.

The script needs no PyTorch: it logs a score that depends on its settings, saves a
checkpoint each epoch, honours an epoch budget and resumes. Every launch is a real process
under the real supervisor.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import types
from pathlib import Path

import pytest

from training_tracker.launcher import queue as jobs
from training_tracker.launcher import queue_cli, sweep, sweep_cli, sweep_optuna
from training_tracker.launcher.supervisor import LaunchRequest
from training_tracker.paths import runs_dir, sweeps_dir
from training_tracker.store import RunReader, list_runs

# The score rises towards a ceiling that is highest at lr=0.3. A `late` candidate starts
# below every other and ends above them all.
TRAIN = """
    import pickle
    import sys
    import time

    import training_tracker as tt

    defaults = {"lr": 0.1, "seed": 0, "epochs": 6, "late": 0, "fail": 0, "nap": 0.0, "warm": 0}
    run = tt.init(project="search", config=defaults)
    cfg = run.config
    start = 0
    if run.resumed and run.checkpoints.latest() is not None:
        with open(run.checkpoints.latest(), "rb") as handle:
            start = pickle.load(handle)["epoch"]
    run.record_seed(int(cfg.seed), ["python"])
    total = int(cfg.epochs)
    for epoch in range(start, total):
        done = epoch + 1
        if int(cfg.fail) and done >= int(cfg.fail):
            sys.exit(3)
        time.sleep(float(cfg.nap))
        if int(cfg.late):
            score = 1.2 * (done / total) ** 3
        else:
            score = (1 - abs(float(cfg.lr) - 0.3)) * (1 - 0.5 ** done) + 0.001 * int(cfg.seed)
        rate = float(cfg.lr) * (done / total if int(cfg.warm) else 1.0)
        run.log({"val/score": score, "lr": rate}, step=done * 10)
        run.checkpoints.save({"epoch": done}, done * 10, metrics={"val/score": score})
        if run.should_stop(at="epoch"__EPOCH__):
            break
    run.finish()
"""


@pytest.fixture
def script(tmp_path, store, monkeypatch) -> list[str]:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "train.py"
    path.write_text(textwrap.dedent(TRAIN).replace("__EPOCH__", ", epoch=done"), encoding="utf-8")
    return [sys.executable, str(path)]


def make(command, candidates, cuts=(2, 4), **settings):
    request = LaunchRequest(command=list(command), echo=False, telemetry_interval=0.3)
    settings.setdefault("metric", "val/score")
    settings.setdefault("mode", "max")
    settings.setdefault("keep", [])
    return sweep.create(
        request,
        Path.cwd(),
        sweep_id=settings.pop("sweep_id", "sweep-test"),
        candidates=candidates,
        cuts=list(cuts),
        **settings,
    )


def go(ref="sweep-test", **options):
    said: list[str] = []
    options.setdefault("echo", False)
    return sweep.run(ref, say=said.append, **options), said


def reader(run_id: str) -> RunReader:
    return RunReader(runs_dir() / run_id)


def rates(*values):
    return [{"lr": str(value)} for value in values]


# --- the search itself ------


def test_a_search_cuts_resumes_the_best_and_trains_the_winner_again(script):
    # A window of one, so that the values below are those of the cut's own epoch: this test
    # is about cutting and resuming, and the window has tests of its own.
    make(script, rates(0.1, 0.2, 0.3, 0.4), confirm_seeds=2, cut_window=1)
    record, said = go()
    assert record["state"] == "done"
    one, two, three, four = record["candidates"]

    # Epoch 2: lr 0.3 leads, 0.2 and 0.4 tie and the earlier one is kept; 0.1 is cut.
    assert [c["cuts"][0]["rank"] for c in record["candidates"]] == [4, 2, 1, 3]
    assert [c["cuts"][0]["kept"] for c in record["candidates"]] == [False, True, True, False]
    assert one["state"] == "cut" and four["state"] == "cut" and len(one["cuts"]) == 1
    assert one["cuts"][0]["value"] == pytest.approx(0.8 * 0.75)
    # A cut candidate stopped at the end of epoch 2 and was not started again.
    cut = reader(one["run"])
    assert cut.status()["state"] == "stopped" and cut.status()["epochs"] == 2
    assert [e["budget"] for e in cut.events() if e["type"] == "budget_reached"] == [2]
    assert len(cut.series()["val/score"]) == 2

    # Epoch 4: of the two that went on, lr 0.3 is kept, in the same run it started in.
    assert two["state"] == "cut" and two["cuts"][1]["kept"] is False
    assert reader(two["run"]).status()["epochs"] == 4
    assert three["state"] == "finished" and three["cuts"][1]["kept"] is True
    winner = reader(three["run"])
    assert winner.status()["state"] == "finished" and winner.status()["epochs"] == 6
    assert winner.status()["resumes"] == 2
    # One series over the three launches: six evaluations, none of them twice.
    assert [step for step, _, _ in winner.series()["val/score"]] == [10, 20, 30, 40, 50, 60]
    assert three["final"]["value"] == pytest.approx(1 - 0.5**6)

    # The winner again from the start on two seeds it did not use.
    assert [(c["candidate"], c["seed"]) for c in record["confirm"]] == [(3, "1"), (3, "2")]
    for entry in record["confirm"]:
        again = reader(entry["run"])
        assert again.config()["seed"] == int(entry["seed"]) and again.config()["lr"] == 0.3
        assert again.status()["epochs"] == 6 and again.status().get("resumes", 0) == 0
        assert entry["value"] == pytest.approx(three["final"]["value"] + 0.001 * int(entry["seed"]))

    # Every run is an ordinary run of one group, and the work was 14 + 12 epochs, not 24 + 12.
    runs = [r for r in list_runs() if r.meta()["group"] == "sweep-test"]
    assert len(runs) == 6 and all("sweep" in r.meta()["tags"] for r in runs)
    assert sum(r.status()["epochs"] for r in runs) == 2 + 4 + 6 + 2 + 6 + 6
    assert said[0] == "candidate 1 (lr=0.1) to epoch 2"
    assert "candidate 3 again with seed=1" in said
    assert not (jobs.queue_dir() / "worker.lock").exists()


def test_a_finished_search_keeps_no_working_directory_and_cannot_run_again(script):
    make([*script, "token=hunter2"], rates(0.2, 0.3), cuts=(1,), confirm_seeds=0)
    stored = json.loads((sweeps_dir() / "sweep-test.json").read_text(encoding="utf-8"))
    assert stored["cwd"] and "token=hunter2" in stored["request"]["command"]
    assert "hunter2" not in json.dumps(sweep.shown(stored))
    go()
    stored = json.loads((sweeps_dir() / "sweep-test.json").read_text(encoding="utf-8"))
    assert stored["state"] == "done" and "cwd" not in stored
    assert "hunter2" not in json.dumps(stored)
    with pytest.raises(sweep.SweepError, match="is over"):
        go()
    with pytest.raises(ValueError, match="exists already"):
        make(script, rates(0.2))


def test_a_script_that_does_not_say_its_epoch_stops_the_search(script, tmp_path):
    path = tmp_path / "train.py"
    path.write_text(textwrap.dedent(TRAIN).replace("__EPOCH__", ""), encoding="utf-8")
    make(script, rates(0.2, 0.3), confirm_seeds=0)
    with pytest.raises(sweep.SweepError, match="does not honour an epoch budget"):
        go()
    record = sweep.load("sweep-test")
    assert record["state"] == "failed" and "run.should_stop" in record["failure"]
    # It stopped after the first candidate: the second was never started.
    assert record["candidates"][1]["run"] is None
    assert "cannot tell when it is reached" in reader(record["candidates"][0]["run"]).log_tail(
        "stderr"
    )


def test_a_metric_that_was_never_logged_is_named(script):
    make(script, rates(0.2, 0.3), metric="val/dice", confirm_seeds=0)
    with pytest.raises(sweep.SweepError, match=r"never logged 'val/dice'.*logged: lr, val/score"):
        go()


def test_a_candidate_that_fails_is_recorded_and_the_others_go_on(script):
    candidates = [{"lr": "0.3", "fail": "1"}, {"lr": "0.2"}, {"lr": "0.25"}]
    make(script, candidates, cuts=(2,), keep=[1], confirm_seeds=0)
    record, _ = go()
    assert record["state"] == "done"
    failed, _, best = record["candidates"]
    assert failed["state"] == "failed" and "exit code 3" in failed["cuts"][0]["failed"]
    assert failed["cuts"][0]["kept"] is False and "rank" not in failed["cuts"][0]
    assert best["state"] == "finished" and best["cuts"][0]["rank"] == 1


def test_an_audit_trains_a_cut_candidate_on_and_the_report_says_what_the_cut_cost(script):
    candidates = [{"lr": "0.3"}, {"lr": "0.2"}, {"late": "1"}]
    make(script, candidates, cuts=(2,), keep=[1], audit=2, confirm_seeds=0)
    record, _ = go()
    _, second, late = record["candidates"]
    assert late["cuts"][0]["kept"] is False and late["audit"] is True
    assert late["final"]["value"] == pytest.approx(1.2)
    assert second["audit"] is True and second["final"]["value"] == pytest.approx(0.9 * (1 - 0.5**6))
    assert reader(late["run"]).status()["epochs"] == 6
    from training_tracker.store import search

    summary = search.report(record)
    assert summary["winner"] == 3
    assert "the cut dropped the candidate that ends best" in " ".join(summary["sentences"])


def test_a_cut_inside_the_warm_up_is_said_while_the_search_runs(script):
    make(script, [{"lr": "0.3", "warm": "1"}, {"lr": "0.2", "warm": "1"}], confirm_seeds=0)
    record, said = go()
    assert record["candidates"][0]["cuts"][0]["lr"]["rising"] is True
    notes = [note["text"] for note in record["notes"]]
    assert len(notes) == 1 and "still rising at the first cut (epoch 2)" in notes[0]
    assert notes[0] in said


# --- time ------


def test_a_search_out_of_time_pauses_and_goes_on_later(script):
    # An epoch of 0.6 s: longer than the half second a run waits between two looks at its
    # stop request.
    slow = {"nap": "0.6", "epochs": "4"}
    make(script, [{"lr": "0.3", **slow}, {"lr": "0.2", **slow}], cuts=(3,), confirm_seeds=0)
    # The allowance ends while the first candidate trains: it is asked to stop at the end of
    # its epoch, before its cut, and nothing else is started.
    record, _ = go(within=0.9)
    assert record["state"] == "out_of_time"
    first, second = record["candidates"]
    assert first["run"] and first["cuts"] == [] and second["run"] is None
    assert reader(first["run"]).status()["epochs"] < 3
    assert record["seconds"] > 0

    record, _ = go()
    assert record["state"] == "done"
    first, second = record["candidates"]
    # The same run went on from its checkpoint to the cut, and then to the end.
    assert reader(first["run"]).status()["epochs"] == 4
    assert [step for step, _, _ in reader(first["run"]).series()["val/score"]] == [10, 20, 30, 40]
    assert second["cuts"][0]["kept"] is False

    make(script, rates(0.2), sweep_id="none-left", confirm_seeds=0)
    record, _ = go("none-left", within=0)
    assert record["state"] == "out_of_time" and record["candidates"][0]["run"] is None


def test_a_launch_refused_before_the_run_exists_leaves_no_run_id_behind(script):
    from training_tracker.launcher.supervisor import EnvironmentMissing

    make(script, rates(0.2), confirm_seeds=0)

    def refuse(request):
        raise EnvironmentMissing("the venv environment has no Python interpreter")

    with pytest.raises(EnvironmentMissing):
        go(launcher=refuse)
    assert [c["run"] for c in sweep.load("sweep-test")["candidates"]] == [None]


def test_a_search_waits_its_turn_behind_a_queue_worker(script):
    make(script, rates(0.2), confirm_seeds=0)
    with jobs.worker_lock():
        with pytest.raises(RuntimeError, match="a queue worker is already running"):
            go()
    assert sweep.load("sweep-test")["state"] == "new"


# --- Optuna ------


class FakeOptuna(types.ModuleType):
    """Stands in for Optuna: records the trials it is told and proposes fixed values."""

    def __init__(self) -> None:
        super().__init__("optuna")
        self.told: list[dict] = []
        self.samplers = types.SimpleNamespace(TPESampler=lambda **options: options)
        self.logging = types.SimpleNamespace(WARNING=30, set_verbosity=lambda level: None)
        states = types.SimpleNamespace(PRUNED="pruned", FAIL="fail", COMPLETE="complete")
        self.trial = types.SimpleNamespace(TrialState=states, create_trial=self._create)
        self.distributions = types.SimpleNamespace(
            FloatDistribution=lambda low, high, log=False: ("float", low, high, log),
            IntDistribution=lambda low, high: ("int", low, high),
            CategoricalDistribution=lambda values: ("choice", tuple(values)),
        )
        self.proposals = iter([0.31, 0.29, 0.305, 0.25])
        self.studies: list[dict] = []

    def _create(self, **trial):
        trial.setdefault("state", "complete")
        return trial

    def create_study(self, direction, sampler):
        outer = self
        outer.studies.append({"direction": direction, "sampler": sampler})

        class Study:
            def add_trial(self, trial):
                outer.told.append(trial)

            def ask(self, distributions):
                assert distributions == {"lr": ("float", 0.05, 0.5, True)}
                return types.SimpleNamespace(params={"lr": next(outer.proposals)})

        return Study()


def test_optuna_proposes_in_batches_from_what_the_search_has_found(script, monkeypatch):
    fake = FakeOptuna()
    monkeypatch.setitem(sys.modules, "optuna", fake)
    space = {"lr": {"kind": "log", "low": 0.05, "high": 0.5}}
    sampler = {"kind": "optuna", "space": space, "trials": 4, "batch": 2, "seed": 7}
    first = sweep_optuna.propose({"sampler": sampler, "candidates": [], "mode": "max"}, 2)
    assert first == [{"lr": "0.31"}, {"lr": "0.29"}] and fake.told == []
    make(script, first, cuts=(2,), keep=[1], confirm_seeds=0, sampler=sampler)
    record, _ = go(propose=sweep_optuna.propose)

    assert [c["params"]["lr"] for c in record["candidates"]] == ["0.31", "0.29", "0.305", "0.25"]
    assert [c["batch"] for c in record["candidates"]] == [1, 1, 2, 2]
    # Before the second batch Optuna was told the first: one finished, one cut at epoch 2.
    finished, pruned = fake.told
    assert finished["params"] == {"lr": 0.31} and finished["state"] == "complete"
    assert finished["value"] == pytest.approx(0.99 * (1 - 0.5**6))
    assert pruned["params"] == {"lr": 0.29} and pruned["state"] == "pruned"
    assert pruned["intermediate_values"] == {2: pytest.approx(0.99 * 0.75)}
    assert fake.studies[-1]["direction"] == "maximize"
    assert fake.studies[-1]["sampler"] == {"seed": 9, "n_startup_trials": 2, "constant_liar": True}
    # Each batch has its own cut: one of the two goes on, and the best of all is the winner.
    assert [c["state"] for c in record["candidates"]] == ["finished", "cut", "finished", "cut"]
    assert record["state"] == "done"


def test_asking_for_optuna_without_it_says_where_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)  # makes the import fail
    sampler = {"kind": "optuna", "space": {"lr": {"kind": "float", "low": 0, "high": 1}}}
    with pytest.raises(sweep.SweepError, match="needs the optuna package in the Python that runs"):
        sweep_optuna.propose({"sampler": sampler, "candidates": [], "mode": "max"}, 1)


def test_real_optuna_takes_the_trials_and_proposes_within_the_space():
    pytest.importorskip("optuna")
    space = {
        "lr": {"kind": "log", "low": 1e-4, "high": 1e-1},
        "width": {"kind": "int", "low": 2, "high": 6},
        "act": {"kind": "choice", "values": ["relu", "gelu"]},
    }
    sampler = {"kind": "optuna", "space": space, "trials": 9, "batch": 3, "seed": 0}
    done = {"id": 1, "state": "finished", "params": {"lr": "0.01", "width": "3", "act": "relu"},
            "cuts": [{"value": 0.5, "epochs": 2}], "final": {"value": 0.9}}  # fmt: skip
    cut = {"id": 2, "state": "cut", "params": {"lr": "0.1", "width": "6", "act": "gelu"},
           "cuts": [{"value": 0.2, "epochs": 2}], "final": None}  # fmt: skip
    failed = {"id": 3, "state": "failed", "params": {"lr": "0.0001", "width": "2", "act": "gelu"},
              "cuts": [{"value": None, "failed": "the run failed"}], "final": None}  # fmt: skip
    record = {"sampler": sampler, "candidates": [done, cut, failed], "mode": "max"}
    proposals = sweep_optuna.propose(record, 3)
    assert len(proposals) == 3 and proposals == sweep_optuna.propose(record, 3)
    for params in proposals:
        assert 1e-4 <= float(params["lr"]) <= 1e-1
        assert 2 <= int(params["width"]) <= 6 and params["act"] in ("relu", "gelu")


# --- the command line ------


def cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    queue_cli.register(sub)
    sweep_cli.register(sub)
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


def test_the_command_runs_a_search_and_reports_it(script, capsys):
    argv = ["sweep", "--grid", "lr=0.1,0.2,0.3,0.4", "--cuts", "2", "--keep", "2", "--quiet"]
    argv += ["--metric", "val/score", "--mode", "max", "--confirm-seeds", "1", "--group", "s1"]
    assert cli([*argv, "--", *script]) == 0
    out = capsys.readouterr().out
    assert "Search s1: done. 4 candidates judged by val/score (larger is better)" in out
    assert "EPOCH 2 (PLACE)" in out and "(1, kept)" in out and "(4, cut)" in out
    assert "candidate 3 with seed=1:" in out
    assert "At epoch 2 the cut kept 2 of 4" in out
    assert "with 1 more seed(s) its mean is" in out
    assert "No seed noise was measured for this search" in out

    assert cli(["sweep", "report", "s1", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["report"]["winner"] == 3 and answer["search"]["state"] == "done"
    assert cli(["sweep", "ls"]) == 0
    assert "4 candidates by val/score" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no search or noise measurement matches 'nope'"):
        cli(["sweep", "report", "nope"])


def damaged_noise(name: str, **fields) -> None:
    """A noise measurement's file as tt writes it, with some of its fields changed."""
    record = {"schema": 1, "kind": "noise", "id": name, "created": 1.0e9, "metric": "val/score"}
    record.update(runs=[], evaluations=[], **fields)
    (sweeps_dir() / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")


def test_a_record_whose_id_is_not_text_matches_no_name(store):
    sweep.save_noise("noise-a", {"metric": "val/score", "runs": [], "evaluations": []})
    damaged_noise("7", id=7)
    with pytest.raises(SystemExit, match="no search or noise measurement matches '7'"):
        cli(["sweep", "report", "7"])
    assert sweep.load("noise")["id"] == "noise-a", "a part of a name still finds the other"


@pytest.mark.parametrize("created", ["yesterday", float("nan"), float("inf"), True])
def test_a_record_whose_time_is_not_a_number_is_listed_with_an_unknown_time(store, capsys, created):
    sweep.save_noise("noise-a", {"metric": "val/score", "runs": [], "evaluations": []})
    damaged_noise("noise-b", created=created)
    assert cli(["sweep", "ls"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()[2:]}
    # NAME, KIND, STATE, then CREATED: a dash where the time is not known.
    assert rows["noise-b"][:4] == ["noise-b", "noise", "-", "-"]
    assert rows["noise-a"][3] != "-"
    assert [r["id"] for r in sweep.list_records()] == ["noise-b", "noise-a"]
    assert sweep.load("noise-a")["id"] == "noise-a" and sweep.load("noise-b")["created"] is None


@pytest.mark.parametrize("created", [1e20, 10**30], ids=["1e20", "10**30"])
def test_a_record_whose_time_no_date_can_be_made_of_is_listed_with_an_unknown_time(
    store, capsys, created
):
    # A finite number, so the record keeps it and sorts by it; no date can be made of it.
    sweep.save_noise("noise-a", {"metric": "val/score", "runs": [], "evaluations": []})
    damaged_noise("noise-b", created=created)
    assert cli(["sweep", "ls"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()[2:]}
    assert rows["noise-b"][:4] == ["noise-b", "noise", "-", "-"]
    assert rows["noise-a"][3] != "-"
    assert [r["id"] for r in sweep.list_records()] == ["noise-a", "noise-b"]


def test_the_command_pauses_with_exit_code_2_and_continue_finishes_the_search(script, capsys):
    argv = ["sweep", "--grid", "lr=0.2,0.3", "--cuts", "2", "--keep", "1", "--quiet"]
    argv += ["--metric", "val/score", "--mode", "max", "--confirm-seeds", "0", "--group", "s3"]
    assert cli([*argv, "--within", "0s", "--", *script]) == 2
    out = capsys.readouterr().out
    assert "Search s3: out_of_time." in out and "The time allowed (0s) is spent." in out
    assert "`tt sweep continue s3` goes on with it." in out
    assert list_runs() == []

    assert cli(["sweep", "continue", "s3", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "Search s3: done." in out and "goes on with it" not in out
    # A search that is over cannot be continued, and the command says so without a traceback.
    assert cli(["sweep", "continue", "s3"]) == 1
    with pytest.raises(SystemExit, match="exists already"):
        cli([*argv, "--", *script])


def test_noise_trains_the_seeds_and_a_search_is_set_against_it(script, capsys):
    argv = ["sweep", "noise", "--seeds", "3", "--metric", "val/score", "--as", "n1", "--quiet"]
    assert cli([*argv, "--difference", "0.01", "--", *script, "lr=0.3"]) == 0
    out = capsys.readouterr().out
    assert "Spread of val/score between 3 runs that differ in their seed (n1)" in out
    # The script adds 0.001 for each seed, so the spread is 0.001 at every epoch.
    assert (
        out.count("0.001 ") >= 6
        and "A difference of 0.01 stands clear of the spread from epoch 1" in out
    )
    assert "between 0.52 and 6.3 times" in out
    seeds = sorted(r.config()["seed"] for r in list_runs() if r.meta()["group"] == "n1")
    assert seeds == [0, 1, 2]

    # The same from runs that exist, and under another name.
    ids = [r.id for r in list_runs() if r.meta()["group"] == "n1"]
    assert cli(["sweep", "noise", "--of", *ids, "--metric", "val/score", "--as", "n2"]) == 0
    assert cli(["sweep", "noise", "--same-group", "n1", "--metric", "val/score", "--as", "n3"]) == 0
    capsys.readouterr()
    assert sweep.load("n2")["evaluations"] == sweep.load("n1")["evaluations"]
    assert sweep.load("n3")["runs"] == sorted(ids)

    argv = ["sweep", "--grid", "lr=0.2,0.3,0.31", "--cuts", "2", "--keep", "1", "--quiet"]
    argv += ["--metric", "val/score", "--mode", "max", "--confirm-seeds", "0", "--noise", "n1"]
    assert cli([*argv, "--group", "s2", "--", *script]) == 0
    out = capsys.readouterr().out
    # 0.3 leads 0.31 by 0.0075 at the cut, against a spread of 0.001.
    assert "against a seed spread of 0.001: clear of seed noise at this epoch" in out
    assert "No seed noise was measured" not in out
    # The plan is printed first, with the pace of the noise runs.
    assert "3 candidates, cut at epoch 2 of 6, keeping 1" in out and "The pace is run" in out


def test_noise_stops_at_a_seed_that_does_not_finish(script):
    # The run with seed 1 exits in its second epoch: the third seed is not started.
    argv = ["sweep", "noise", "--seeds", "3", "--metric", "val/score", "--as", "n1", "--quiet"]
    with pytest.raises(SystemExit, match=r"seed=0 .* failed.*2 more seed\(s\) were not started"):
        cli([*argv, "--", *script, "fail=2"])
    assert len(list_runs()) == 1 and not list(sweeps_dir().glob("*.json"))
    assert not (jobs.queue_dir() / "worker.lock").exists()


def test_the_plan_says_what_fits_without_running_anything(script, capsys):
    assert cli(["sweep", "--grid", "lr=0.3", "--", *script]) == 0
    assert cli(["queue", "run", "--quiet"]) == 0
    (like,) = [r.id for r in list_runs()]
    capsys.readouterr()
    argv = ["sweep", "plan", "--grid", "lr=0.1,0.2,0.3,0.4,0.5,0.6", "--cuts", "2,4"]
    argv += ["--metric", "val/score", "--like", like, "--confirm-seeds", "1"]
    assert cli([*argv, "--within", "1h"]) == 0
    out = capsys.readouterr().out
    assert "6 candidates, cut at epochs 2 and 4 of 6, keeping 2, then 1" in out
    assert "the best again on new seeds" in out and "That fits in 1h00m." in out
    # 6 x 2 + 2 x 2 + 1 x 2 + 1 x 6 epochs.
    assert "In all: 24 epochs, the work of 4.0 full trainings" in out
    assert len(list_runs()) == 1 and not list(sweeps_dir().glob("*.json"))
    assert cli([*argv, "--audit", "2", "--cut-window", "3"]) == 0
    audited = capsys.readouterr().out
    assert "In all: 32 epochs" in audited
    assert "lr=0.3" in audited and "different pace" in audited and "Cut window 3" in audited

    assert cli([*argv, "--within", "0.001s"]) == 0
    assert "That does not fit in 0s. Not even one candidate would." in capsys.readouterr().out
    with pytest.raises(SystemExit, match="name a finished run of the same script"):
        cli(argv[:6] + ["--metric", "val/score"])


def test_the_command_refuses_what_it_cannot_do(script):
    base = ["sweep", "--metric", "val/score", "--mode", "max", "--cuts", "2"]
    with pytest.raises(SystemExit, match="--grid or --space, not both"):
        cli([*base, "--grid", "lr=1,2", "--space", "wd=log:1e-4:1e-2", "--", *script])
    with pytest.raises(SystemExit, match="with --space, say how many candidates"):
        cli([*base, "--space", "lr=log:1e-4:1e-2", "--", *script])
    with pytest.raises(SystemExit, match="bad --space"):
        cli([*base, "--space", "lr=log:1:0", "--random", "2", "--", *script])
    with pytest.raises(SystemExit, match="--within belongs to a search, which needs --cuts"):
        cli(["sweep", "--grid", "lr=1,2", "--within", "1h", "--", *script])
    with pytest.raises(SystemExit, match="name the metric to judge by"):
        cli(["sweep", "--grid", "lr=1,2", "--cuts", "2", "--", *script])
    # A metric named here is not ranked by the project's direction for another metric.
    with pytest.raises(SystemExit, match="say which way val/score is better: --mode max"):
        cli(["sweep", "--metric", "val/score", "--cuts", "2", "--grid", "lr=1,2", "--", *script])
    with pytest.raises(SystemExit, match="--trials and --batch belong to --sampler optuna"):
        cli([*base, "--grid", "lr=1,2", "--trials", "4", "--", *script])
    with pytest.raises(SystemExit, match="2 keep counts were given for 1 cut"):
        cli([*base, "--grid", "lr=1,2", "--keep", "2,1", "--", *script])
    assert sweep_cli.parse_duration("1h30m") == 5400 and sweep_cli.parse_duration("90") == 90
    with pytest.raises(ValueError, match="cannot read"):
        sweep_cli.parse_duration("soon")


@pytest.mark.parametrize("window,kept", [(1, [2, 4]), (3, [2, 3])])
def test_recorded_curves_change_cut_ranking(window, kept):
    curves = [
        [
            0.2182,
            0.8291,
            0.8735,
            0.8785,
            0.8801,
            0.8660,
            0.8855,
            0.8791,
            0.8782,
            0.8872,
            0.8939,
            0.8659,
        ],
        [
            0.3538,
            0.6253,
            0.8338,
            0.8577,
            0.8755,
            0.8900,
            0.8859,
            0.8778,
            0.8881,
            0.8895,
            0.8989,
            0.8933,
        ],
        [
            0.4625,
            0.7836,
            0.8672,
            0.8687,
            0.8836,
            0.8937,
            0.8930,
            0.8805,
            0.8967,
            0.8941,
            0.9055,
            0.8720,
        ],
        [
            0.1804,
            0.7728,
            0.7564,
            0.8451,
            0.8800,
            0.8681,
            0.8833,
            0.8755,
            0.8705,
            0.8902,
            0.8913,
            0.8855,
        ],
    ]
    candidates = [
        {
            "id": i,
            "batch": 1,
            "state": "waiting",
            "cuts": [{"value": values[-1], "score": sweep.cut_score(values, window)}],
        }
        for i, values in enumerate(curves, 1)
    ]
    record = {"mode": "max", "cuts": [12], "keep": [2], "candidates": candidates}
    assert sorted(c["id"] for c in sweep._select(record, 0, candidates)) == kept


def test_window_search_and_old_record(script, capsys):
    make(script, rates(0.2, 0.3), cuts=(2, 4), cut_window=3, confirm_seeds=0, audit=1)
    record, said = go()
    assert "cut window 3" in said[0]
    for candidate in record["candidates"]:
        points = reader(candidate["run"]).series()["val/score"]
        assert candidate["cuts"][0]["score"] == pytest.approx(sum(p[2] for p in points[:2]) / 2)
    sweep_cli._print_report(record)
    out = capsys.readouterr().out
    assert "Cut window 3" in out and "first cut only" in out
    record.pop("cut_window")
    for candidate in record["candidates"]:
        for entry in candidate["cuts"]:
            entry.pop("score", None)
    sweep.save(record)
    assert cli(["sweep", "report", "sweep-test", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["report"]["winner"] == 2


def test_window_noise_uses_seed_means():
    record = {
        "id": "test",
        "state": "done",
        "metric": "score",
        "mode": "max",
        "cuts": [2],
        "confirm": [],
        "cut_window": 2,
        "candidates": [
            {"id": i, "final": None, "cuts": [{"value": value, "score": value, "kept": i == 1}]}
            for i, value in [(1, 2), (2, 1)]
        ],
    }
    measured = {
        "evaluations": [
            {"evaluation": 1, "values": [0, 2], "spread": 2**0.5},
            {"evaluation": 2, "values": [2, 0], "spread": 2**0.5},
        ]
    }
    result = sweep.report(record, measured)
    assert result["cuts"][0]["spread"] == 0
    assert result["cuts"][0]["clear"] is True
    assert "Nothing dropped at the cut at epoch 2 was trained on." in result["sentences"]
    assert "same cut window 2" in " ".join(result["sentences"])


@pytest.mark.parametrize("value", [0, -1, 1.5, "3", True])
def test_invalid_cut_window(script, value):
    with pytest.raises(ValueError, match="cut window"):
        make(script, rates(0.2), cut_window=value)


def test_report_marks_second_cut_as_unaudited():
    record = {
        "id": "test",
        "state": "done",
        "metric": "score",
        "mode": "max",
        "cuts": [2, 4],
        "audit": 1,
        "candidates": [
            {
                "id": 1,
                "cuts": [{"value": 3, "kept": True}, {"value": 3, "kept": True}],
                "final": {"value": 3},
            },
            {
                "id": 2,
                "cuts": [{"value": 2, "kept": True}, {"value": 2, "kept": False}],
                "final": None,
            },
            {"id": 3, "cuts": [{"value": 1, "kept": False}], "final": {"value": 1}, "audit": True},
        ],
    }
    sentences = sweep.report(record)["sentences"]
    assert "The audit covers the first cut only (epoch 2)." in sentences
    assert "Nothing dropped at the cut at epoch 4 was trained on." in sentences
    assert "Nothing dropped at the cut at epoch 2 was trained on." not in sentences


@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_command_validates_window(script, value):
    with pytest.raises(SystemExit):
        cli(["sweep", "--grid", "lr=0.2", "--cuts", "2", "--cut-window", value, "--", *script])


def test_the_default_cut_window_is_three(script):
    """A cut ranks on the last three epochs unless told otherwise; an old record means one."""
    assert sweep.DEFAULT_CUT_WINDOW == 3
    record = make(script, rates(0.2, 0.3), cuts=(2, 4))
    assert record["cut_window"] == 3
    # The command gives the same default, and only an option that was given needs --cuts.
    parser = argparse.ArgumentParser()
    sweep_cli.register(parser.add_subparsers(dest="cmd"))
    assert parser.parse_args(["sweep", "--grid", "lr=0.2"]).cut_window is None
    with pytest.raises(SystemExit, match="--cut-window needs --cuts"):
        cli(["sweep", "--grid", "lr=0.2", "--cut-window", "3", "--", *script])


def test_a_cut_that_was_decided_stands_when_the_search_goes_on(monkeypatch):
    def candidate(name, state, *cuts):
        return {"id": name, "batch": 0, "state": state, "cuts": list(cuts), "final": None}

    record = {
        "id": "s",
        "cuts": [2, 5],
        "keep": [2, 1],
        "mode": "max",
        "sampler": {},
        "audit": 0,
        "candidates": [
            # Kept at the first cut, then failed on the way to the second.
            candidate(
                "c1",
                "failed",
                {"value": 0.9, "rank": 1, "kept": True},
                {"value": None, "failed": "the run crashed", "kept": False},
            ),
            candidate("c2", "waiting", {"value": 0.8, "rank": 2, "kept": True}),
            candidate("c3", "cut", {"value": 0.7, "rank": 3, "kept": False}),
            candidate("c4", "cut", {"value": 0.6, "rank": 4, "kept": False}),
        ],
    }
    stages = []

    def stage(record, index, live, *rest):
        stages.append((index, [c["id"] for c in live]))
        return "out_of_time" if index == 1 else None

    monkeypatch.setattr(sweep, "_stage", stage)
    monkeypatch.setattr(sweep, "save", lambda record: None)
    assert sweep._search(record, None, False, None, print, None) == "out_of_time"
    # Only the candidate the cut kept and that still stands goes on: the one it dropped is
    # not put in the failed one's place.
    assert stages[-1] == (1, ["c2"])
    third = record["candidates"][2]
    assert third["cuts"][0] == {"value": 0.7, "rank": 3, "kept": False} and third["state"] == "cut"
