"""A search that trains its candidates in stages, one run at a time. Standard library only.

Every candidate trains to the first cut, a number of epochs. The best continue from their
checkpoints to the next cut, and so on to the end. Then the best one is trained again on
new seeds. That is successive halving on one machine, with the confirmation built in.

A search is one JSON file in `sweeps_dir()`, written after every run, so a search that
ran out of its time or was interrupted goes on where it stopped (`run` again). Its
candidates are ordinary runs in one group. A candidate is stopped at a cut by giving its
launch an epoch budget, which the script honours by saying which epoch it has completed:
`run.should_stop(at="epoch", epoch=...)`. The Trainer does.

The arithmetic (which to keep, the report, the forecast) is `store/search.py`.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import statistics
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._util import atomic_write_json, new_run_id, now, private_mkdir, read_json
from ..paths import ensure_store, runs_dir, sweeps_dir
from ..sdk.config import redact, redact_argv
from ..store import search
from ..store.control import request_stop
from ..store.layout import RunPaths
from ..store.reader import RunReader
from . import queue as jobs
from .supervisor import LaunchRequest, LaunchResult, launch

SCHEMA = 1
# A search in one of these states is over; in any other, `run` goes on with it.
FINAL_STATES = frozenset({"done", "failed"})

Launcher = Callable[[LaunchRequest], LaunchResult]


class SweepError(Exception):
    """The search cannot go on, for a reason the person can act on."""


class BudgetReached(SweepError):
    """A `--max-runs` or `--max-minutes` budget ended the sweep before completion."""


@dataclasses.dataclass
class _Budget:
    within_deadline: float | None = None
    max_runs: int | None = None
    minutes_deadline: float | None = None
    runs_started: int = 0
    hit_minutes: threading.Event = dataclasses.field(default_factory=threading.Event)

    def before_start(self) -> str | None:
        if self.hit_minutes.is_set() or (
            self.minutes_deadline is not None and time.monotonic() >= self.minutes_deadline
        ):
            return "max_minutes"
        if self.max_runs is not None and self.runs_started >= self.max_runs:
            return "max_runs"
        if self.within_deadline is not None and now() >= self.within_deadline:
            return "out_of_time"
        return None

    def interrupted_state(self) -> str:
        if self.hit_minutes.is_set() or (
            self.minutes_deadline is not None and time.monotonic() >= self.minutes_deadline
        ):
            return "max_minutes"
        if self.within_deadline is not None and now() >= self.within_deadline:
            return "out_of_time"
        return "stopped"


# --- the record -----------------------------------------------------------------------


# A cut ranks each candidate on the mean of its last few values, not on the one epoch at
# the cut: one epoch's validation score moves more than the candidates differ. Six seeds of
# a whole grid, compared afterwards, found a single epoch never the better rule and a
# window of five the worst when cuts come early (docs/search.md). A record made before the
# window existed has none, and is read as 1.
DEFAULT_CUT_WINDOW = 3


def _path(sweep_id: str) -> Path:
    return sweeps_dir() / f"{sweep_id}.json"


def save(record: dict[str, Any]) -> None:
    """Write the record. A search that is over is stored without what was needed to run it.

    While it can still go on, the file holds the command as it will be run, as a waiting
    job's file does. Once it is over nothing reads that again, so the command is stored with
    credential values replaced and the working directory is dropped.
    """
    ensure_store()
    private_mkdir(sweeps_dir())
    if record.get("state") in FINAL_STATES and isinstance(record.get("request"), dict):
        request = dict(record["request"])
        request["command"] = redact_argv(request.get("command") or [])
        record["request"] = request
        record.pop("cwd", None)
    atomic_write_json(_path(record["id"]), record)


def shown(record: dict[str, Any]) -> dict[str, Any]:
    """A copy of a record with no credential value in it: the form to print or send."""
    copy = dict(record)
    if isinstance(copy.get("request"), dict):
        copy["request"] = {
            **copy["request"],
            "command": redact_argv(copy["request"].get("command") or []),
        }
    copy["candidates"] = [
        {**candidate, "params": redact(candidate.get("params") or {})}
        for candidate in record.get("candidates") or []
    ]
    return copy


def list_records() -> list[dict[str, Any]]:
    """Every search and noise measurement in the store, oldest first."""
    try:
        files = list(sweeps_dir().glob("*.json"))
    except OSError:
        return []
    records = [read_json(path) for path in files]
    records = [r for r in records if isinstance(r, dict) and "id" in r and "kind" in r]
    for record in records:
        if not jobs._finite(record.get("created")):
            # Text or NaN here stopped every lookup and listing: sorting or showing it raised.
            record["created"] = None
    return sorted(records, key=lambda r: (float(r.get("created") or 0.0), str(r["id"])))


def load(ref: str) -> dict[str, Any]:
    """A record by its id, or by a part of the id that only one has."""
    records = list_records()
    for record in records:
        if record["id"] == ref:
            return record
    # tt writes every id as text. One that is not (a file edited by hand) matches nothing.
    named = [record for record in records if isinstance(record["id"], str)]
    matches = [record for record in named if ref and ref in record["id"]]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise LookupError(f"no search or noise measurement matches {ref!r}")
    raise LookupError(f"{ref!r} matches several: {', '.join(r['id'] for r in matches)}")


def create(
    request: LaunchRequest,
    cwd: Path,
    *,
    sweep_id: str,
    candidates: list[dict[str, str]],
    metric: str,
    mode: str,
    cuts: list[int],
    keep: list[int],
    confirm_seeds: int = 0,
    seed_key: str = "seed",
    audit: int = 0,
    cut_window: int = DEFAULT_CUT_WINDOW,
    noise: str | None = None,
    sampler: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a new search and return its record. Nothing is started."""
    if type(cut_window) is not int or cut_window < 1:
        raise ValueError("cut window must be an integer of 1 or more")
    if mode not in ("min", "max"):
        raise ValueError("mode must be min or max")
    if _path(sweep_id).exists():
        raise ValueError(f"a search named {sweep_id!r} exists already")
    record = {
        "schema": SCHEMA,
        "kind": "search",
        "id": sweep_id,
        "created": now(),
        "state": "new",
        "request": request.to_dict(),
        "cwd": str(Path(cwd).absolute()),
        "metric": metric,
        "mode": mode,
        "cuts": list(cuts),
        "cut_window": cut_window,
        "keep": list(keep),
        "confirm_seeds": int(confirm_seeds),
        "seed_key": seed_key,
        "audit": int(audit),
        "noise": noise,
        "sampler": sampler or {"kind": "given"},
        "seconds": 0.0,
        "candidates": [],
        "confirm": [],
        "notes": [],
    }
    _add_candidates(record, candidates)
    save(record)
    return record


def _add_candidates(record: dict[str, Any], params: list[dict[str, str]]) -> None:
    batch = 1 + max((c["batch"] for c in record["candidates"]), default=0)
    for values in params:
        record["candidates"].append(
            {
                "id": len(record["candidates"]) + 1,
                "batch": batch,
                "params": dict(values),
                "run": None,
                "state": "waiting",
                "cuts": [],
                "final": None,
                "audit": False,
            }
        )


def save_noise(noise_id: str, measured: dict[str, Any]) -> dict[str, Any]:
    """Keep a noise measurement under a name, so a search can be set against it."""
    record = {"schema": SCHEMA, "kind": "noise", "id": noise_id, "created": now(), **measured}
    ensure_store()
    private_mkdir(sweeps_dir())
    atomic_write_json(_path(noise_id), record)
    return record


# --- one run ----------------------------------------------------------------------------


def _note(record: dict[str, Any], text: str, say: Callable[[str], None]) -> None:
    if text not in [note["text"] for note in record["notes"]]:
        record["notes"].append({"t": now(), "text": text})
        say(text)


def _request(record: dict[str, Any], params: dict[str, str], name: str) -> LaunchRequest:
    request = LaunchRequest.from_dict(record["request"])
    request.command = [*request.command, *(f"{key}={value}" for key, value in params.items())]
    request.group = record["id"]
    request.name = name
    request.tags = sorted({*request.tags, "sweep"})
    return request


def _measure(reader: RunReader, metric: str, state: str) -> dict[str, Any]:
    """Where a run stands: its state, the epochs it says it completed, the metric's last value."""
    points = search.evaluations(reader, metric)
    status = reader.status()
    return {
        "state": state,
        "epochs": status.get("epochs"),
        "value": points[-1][2] if points else None,
        "step": points[-1][0] if points else None,
        "evaluations": len(points),
        "exit_code": status.get("exit_code"),
    }


def _forget_unstarted(holder: dict[str, Any], prev_run: str | None) -> None:
    """Take back a run id whose launch was refused before the run came to exist.

    A lock held by another run or a missing environment stops a launch before anything is
    written. Kept, the id would make the next attempt a resume of a run that is not there.
    """
    run_id = holder.get("run")
    if run_id != prev_run and not (run_id and (runs_dir() / run_id).is_dir()):
        holder["run"] = prev_run


def _train(
    record: dict[str, Any],
    params: dict[str, str],
    name: str,
    run_id: str | None,
    budget: int | None,
    launcher: Launcher,
    echo: bool,
    budget_state: _Budget,
    on_start: Callable[[str], None],
) -> tuple[str, dict[str, Any]]:
    """Start a run, or resume `run_id`, to `budget` epochs (None: to its end)."""
    request = _request(record, params, name)
    request.echo = echo
    request.epoch_budget = budget
    if run_id is None:
        run_id = new_run_id()
        request.run_id = run_id
    else:
        request.resume_dir = runs_dir() / run_id
    on_start(run_id)  # the record names the run before it starts, as a queued job does
    root = runs_dir() / run_id
    within_timer = None
    minutes_timer = None
    stop_lock = threading.Lock()
    if budget_state.within_deadline is not None:
        # The allowance ends while this run trains: ask it to stop at the end of its epoch,
        # where it has a checkpoint to go on from.
        def _stop_at_epoch() -> None:
            with stop_lock:
                if not budget_state.hit_minutes.is_set():
                    request_stop(RunPaths(root).stop_file, "epoch")

        within_timer = threading.Timer(
            max(0.0, budget_state.within_deadline - now()), _stop_at_epoch
        )
        within_timer.daemon = True
    if budget_state.minutes_deadline is not None:
        stop_file = RunPaths(root).stop_file

        def _stop_for_budget() -> None:
            with stop_lock:
                budget_state.hit_minutes.set()
                request_stop(stop_file, "step")

        minutes_timer = threading.Timer(
            max(0.0, budget_state.minutes_deadline - time.monotonic()), _stop_for_budget
        )
        minutes_timer.daemon = True
    if within_timer is not None or minutes_timer is not None:

        def started_run() -> None:
            # A resume clears the previous stop request before this callback runs.
            if within_timer is not None:
                within_timer.interval = max(0.0, budget_state.within_deadline - now())
                within_timer.start()
            if minutes_timer is not None:
                minutes_timer.interval = max(0.0, budget_state.minutes_deadline - time.monotonic())
                minutes_timer.start()

        request.on_started = started_run
    previous = os.getcwd()
    started = now()
    budget_state.runs_started += 1
    try:
        os.chdir(record["cwd"])
        result = launcher(request)
    finally:
        if within_timer is not None:
            within_timer.cancel()
        if minutes_timer is not None:
            minutes_timer.cancel()
        try:
            os.chdir(previous)
        except OSError:
            pass
        record["seconds"] = float(record.get("seconds") or 0.0) + (now() - started)
    return run_id, _measure(RunReader(root), record["metric"], result.state)


# --- the search -------------------------------------------------------------------------


def _reached(found: dict[str, Any], budget: int | None) -> str:
    """What became of a run that was to train to `budget`: reached, complete, failed, or
    interrupted before it got there."""
    if found["state"] == "finished":
        return "complete"
    if found["state"] != "stopped":
        return "failed"
    if budget is not None and isinstance(found["epochs"], int) and found["epochs"] >= budget:
        return "reached"
    return "interrupted"


def _stage(
    record: dict[str, Any],
    index: int,
    live: list[dict[str, Any]],
    launcher: Launcher,
    echo: bool,
    budget_state: _Budget,
    say: Callable[[str], None],
) -> str | None:
    """Train each live candidate to cut `index` (or to the end). Returns why the search has to
    pause, or None when the stage is complete."""
    cuts = record["cuts"]
    final = index >= len(cuts)
    budget = None if final else cuts[index]
    for candidate in live:
        if (final and candidate["final"]) or (not final and len(candidate["cuts"]) > index):
            continue  # done before this search was interrupted
        if candidate.get("complete"):
            # It ended by itself before an earlier cut (early stopping): its last value stands.
            last = {
                key: candidate["cuts"][-1][key]
                for key in ("value", "step", "epochs", "score")
                if key in candidate["cuts"][-1]
            }
            if final:
                candidate["final"] = last
                candidate["state"] = "finished"
            else:
                candidate["cuts"].append(last)
            continue
        pause = budget_state.before_start()
        if pause:
            return pause
        target = "the end" if final else f"epoch {budget}"
        if not final and record.get("cut_window", 1) > 1:
            target += f" (cut window {record['cut_window']})"
        say(f"candidate {candidate['id']} ({_params_text(candidate)}) to {target}")

        def started(run_id: str, candidate: dict[str, Any] = candidate) -> None:
            candidate["run"] = run_id
            save(record)

        prev_run = candidate["run"]
        try:
            _, found = _train(
                record,
                candidate["params"],
                f"{record['id']}-c{candidate['id']}",
                candidate["run"],
                budget,
                launcher,
                echo,
                budget_state,
                started,
            )
        except BaseException:
            _forget_unstarted(candidate, prev_run)
            save(record)
            raise
        outcome = _reached(found, budget)
        if outcome == "interrupted":
            save(record)
            return budget_state.interrupted_state()
        entry = {key: found[key] for key in ("value", "step", "epochs")}
        if outcome == "failed":
            entry["failed"] = f"the run {found['state']}" + (
                f" (exit code {found['exit_code']})" if found.get("exit_code") is not None else ""
            )
            entry["kept"] = False
            candidate["state"] = "failed"
        elif found["value"] is None:
            known = ", ".join(sorted(RunReader(runs_dir() / candidate["run"]).series())) or "none"
            raise SweepError(
                f"candidate {candidate['id']} never logged {record['metric']!r}, so the "
                f"candidates cannot be ranked. Its run logged: {known}"
            )
        if outcome == "complete" and not final:
            if not isinstance(found["epochs"], int) or found["epochs"] > budget:
                raise SweepError(
                    f"candidate {candidate['id']} ran to its end although it was to stop "
                    f"after epoch {budget}: the script does not honour an epoch budget. It "
                    "has to say which epoch it has completed, with "
                    'run.should_stop(at="epoch", epoch=...) at the end of each epoch; the '
                    "Trainer does. Without --cuts the same candidates run as a plain sweep."
                )
            candidate["complete"] = True
        if final:
            candidate["final"] = entry
            if outcome != "failed":
                candidate["state"] = "finished"
        else:
            points = search.evaluations(RunReader(runs_dir() / candidate["run"]), record["metric"])
            entry["score"] = cut_score(
                [value for _, _, value in points], record.get("cut_window", 1)
            )
            rate = search.learning_rate(RunReader(runs_dir() / candidate["run"]))
            if rate is not None:
                entry["lr"] = rate
            candidate["cuts"].append(entry)
        save(record)
        if not final and index == 0 and entry.get("lr", {}).get("rising"):
            _note(
                record,
                f"The learning rate was still rising at the first cut (epoch {budget}): "
                "the cut is inside the warm-up, where a score is mostly the seed. A later "
                "first cut, or a shorter warm-up, gives the cut something to rank.",
                say,
            )
    return None


def _params_text(candidate: dict[str, Any]) -> str:
    return " ".join(f"{k}={v}" for k, v in redact(candidate["params"]).items()) or "no changes"


def _select(record: dict[str, Any], index: int, live: list[dict[str, Any]]) -> list[dict]:
    """Mark which of `live` continue after cut `index`, and return them."""
    values = {
        c["id"]: c["cuts"][index].get("score", c["cuts"][index]["value"])
        for c in live
        if not c["cuts"][index].get("failed")
    }
    order = search.rank(values, record["mode"])
    # Counted from the size of the batch, so a candidate that failed does not shrink what a
    # cut keeps.
    size = sum(1 for c in record["candidates"] if c["batch"] == live[0]["batch"])
    kept = set(order[: search.keep_counts(size, record["cuts"], record["keep"])[index]])
    for candidate in live:
        entry = candidate["cuts"][index]
        if candidate["id"] in values:
            entry["rank"] = order.index(candidate["id"]) + 1
        entry["kept"] = candidate["id"] in kept
        if not entry["kept"] and candidate["state"] == "waiting":
            candidate["state"] = "cut"
    return [candidate for candidate in live if candidate["id"] in kept]


def _best(record: dict[str, Any]) -> dict[str, Any] | None:
    finished = {
        c["id"]: c["final"]["value"]
        for c in record["candidates"]
        if c["final"] and c["final"].get("value") is not None and not c["final"].get("failed")
    }
    order = search.rank(finished, record["mode"])
    return next((c for c in record["candidates"] if order and c["id"] == order[0]), None)


def run(
    ref: str,
    *,
    within: float | None = None,
    max_runs: int | None = None,
    max_minutes: float | None = None,
    echo: bool = True,
    say: Callable[[str], None] = print,
    launcher: Launcher = launch,
    propose: Callable[[dict[str, Any], int], list[dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Run a search, or go on with one that paused. Returns its record.

    `within` is an allowance in seconds for this call. When it is spent the run that is
    training is asked to stop at the end of its epoch and the search pauses in the state
    `out_of_time`. `max_runs` and `max_minutes` pause in `max_runs` or `max_minutes` (and ask
    any active run to stop at a step when `max_minutes` expires). `propose(record, count)`
    supplies the next batch of candidates for a sampler that proposes in batches; without it
    there is one batch.

    Raises SweepError when the search cannot go on, and RuntimeError when a queue worker or
    another search is running.
    """
    record = load(ref)
    if record.get("kind") != "search":
        raise SweepError(f"{record['id']} is a noise measurement, not a search")
    if record["state"] in FINAL_STATES:
        raise SweepError(f"the search {record['id']} is over ({record['state']})")
    budget_state = _Budget(
        within_deadline=None if within is None else now() + within,
        max_runs=max_runs,
        minutes_deadline=(None if max_minutes is None else time.monotonic() + max_minutes * 60.0),
    )
    with jobs.worker_lock():
        record["state"] = "running"
        save(record)
        try:
            pause = _search(record, launcher, echo, budget_state, say, propose)
        except SweepError as exc:
            record["state"] = "failed"
            record["failure"] = str(exc)
            save(record)
            raise
        except BaseException:
            # Interrupted from outside (Ctrl+C, a crash): what was recorded stands.
            record["state"] = "stopped"
            save(record)
            raise
        record["state"] = pause or "done"
        save(record)
    return record


def _search(
    record: dict[str, Any],
    launcher: Launcher,
    echo: bool,
    budget_state: _Budget,
    say: Callable[[str], None],
    propose: Callable[[dict[str, Any], int], list[dict[str, str]]] | None,
) -> str | None:
    cuts = record["cuts"]
    sampler = record["sampler"]
    while True:
        batch = max(c["batch"] for c in record["candidates"])
        live = [c for c in record["candidates"] if c["batch"] == batch and c["state"] != "failed"]
        for index in range(len(cuts) + 1):
            live = [c for c in live if c["state"] != "failed"]
            pause = _stage(record, index, live, launcher, echo, budget_state, say)
            if pause:
                return pause
            if index < len(cuts):
                live = [c for c in live if c["state"] != "failed"]
                if not live:
                    break
                if all("kept" in c["cuts"][index] for c in live):
                    # This cut was decided before the search paused. Ranking again would
                    # leave out a kept candidate that failed later and promote one that
                    # was cut in its place.
                    live = [c for c in live if c["cuts"][index]["kept"] is True]
                else:
                    live = _select(record, index, live)
                save(record)
        wanted = int(sampler.get("trials") or 0) - len(record["candidates"])
        if propose is None or wanted <= 0:
            break
        _add_candidates(record, propose(record, min(wanted, int(sampler.get("batch") or wanted))))
        save(record)

    # Train on some of the candidates the first cut dropped, to see what the cut cost.
    if cuts and record["audit"]:
        dropped = [
            c
            for c in record["candidates"]
            if c["cuts"] and c["cuts"][0].get("kept") is False and not c["cuts"][0].get("failed")
        ]
        dropped.sort(key=lambda c: c["cuts"][0].get("rank", 1e9))
        chosen = dropped[: record["audit"]]
        for candidate in chosen:
            candidate["audit"] = True
        pause = _stage(record, len(cuts), chosen, launcher, echo, budget_state, say)
        if pause:
            return pause

    best = _best(record)
    if best is None:
        raise SweepError("no candidate finished with a value, so there is nothing to confirm")
    seeds, known = _confirm_seeds(record, best)
    if seeds and not known:
        _note(
            record,
            f"Candidate {best['id']}'s run recorded no seed, so it cannot be checked that the "
            f"seeds it is trained on again ({', '.join(seeds)}) differ from its own.",
            say,
        )
    for seed in seeds:
        entry = next(
            (c for c in record["confirm"] if c["candidate"] == best["id"] and c["seed"] == seed),
            None,
        )
        if entry is not None and entry.get("done"):
            continue
        pause = budget_state.before_start()
        if pause:
            return pause
        if entry is None:
            entry = {"candidate": best["id"], "seed": seed, "run": None, "value": None}
            record["confirm"].append(entry)
        say(f"candidate {best['id']} again with {record['seed_key']}={seed}")

        def started(run_id: str, entry: dict[str, Any] = entry) -> None:
            entry["run"] = run_id
            save(record)

        prev_run = entry["run"]
        try:
            _, found = _train(
                record,
                {**best["params"], record["seed_key"]: seed},
                f"{record['id']}-c{best['id']}-seed{seed}",
                entry["run"],
                None,
                launcher,
                echo,
                budget_state,
                started,
            )
        except BaseException:
            _forget_unstarted(entry, prev_run)
            save(record)
            raise
        if _reached(found, None) == "interrupted":
            save(record)
            return budget_state.interrupted_state()
        entry.update(value=found["value"] if found["state"] == "finished" else None, done=True)
        if found["state"] != "finished":
            entry["failed"] = f"the run {found['state']}"
        save(record)
    return None


def _confirm_seeds(record: dict[str, Any], best: dict[str, Any]) -> tuple[list[str], bool]:
    """The seeds to train the best candidate on again, and whether its own seed is known.

    They follow the seed its run recorded, so they differ from it.
    """
    count = int(record["confirm_seeds"])
    if count <= 0:
        return [], True
    used = None
    if best.get("run"):
        used = (RunReader(runs_dir() / best["run"]).provenance().get("seed") or {}).get("value")
    known = isinstance(used, int) and not isinstance(used, bool)
    start = used + 1 if known else 1
    return [str(start + offset) for offset in range(count)], known


# --- runs that differ only in their seed ------------------------------------------------


def run_seeds(
    request: LaunchRequest,
    cwd: Path,
    seeds: list[str],
    *,
    group: str,
    seed_key: str = "seed",
    echo: bool = True,
    say: Callable[[str], None] = print,
    launcher: Launcher = launch,
    max_runs: int | None = None,
    max_minutes: float | None = None,
) -> list[str]:
    """Train the same command once for each seed, one after another. Returns the run ids.

    Raises BudgetReached if `--max-runs` or `--max-minutes` ends the sweep before all seeds
    finish, and SweepError when a run stops or fails for another reason.
    """
    record = {
        "request": request.to_dict(),
        "cwd": str(Path(cwd).absolute()),
        "id": group,
        "metric": "",
        "seconds": 0.0,
    }
    ids: list[str] = []
    budget_state = _Budget(
        max_runs=max_runs,
        minutes_deadline=(None if max_minutes is None else time.monotonic() + max_minutes * 60.0),
    )
    with jobs.worker_lock():
        for seed in seeds:
            pause = budget_state.before_start()
            if pause == "max_runs":
                raise BudgetReached(
                    f"stopped because --max-runs ({max_runs}) was reached "
                    f"({len(ids)} of {len(seeds)} seed(s) ran)"
                )
            if pause == "max_minutes":
                raise BudgetReached(
                    f"stopped because --max-minutes ({max_minutes:g}) was reached "
                    f"({len(ids)} of {len(seeds)} seed(s) ran)"
                )
            say(f"{seed_key}={seed}")
            name = f"{group}-seed{seed}"
            _, found = _train(
                record,
                {seed_key: seed},
                name,
                None,
                None,
                launcher,
                echo,
                budget_state,
                ids.append,
            )
            if found["state"] != "finished":
                left = len(seeds) - len(ids)
                if budget_state.interrupted_state() == "max_minutes":
                    raise BudgetReached(
                        f"stopped because --max-minutes ({max_minutes:g}) was reached "
                        f"({len(ids)} of {len(seeds)} seed(s) ran)"
                    )
                raise SweepError(
                    f"the run with {seed_key}={seed} ({ids[-1]}) {found['state']}, so the "
                    "spread of a full training cannot be read"
                    + (f"; {left} more seed(s) were not started" if left else "")
                )
    return ids


def cut_score(values: list[float], window: int) -> float | None:
    """The mean of the last available metric values at a cut."""
    return statistics.fmean(values[-window:]) if values else None


def report(record: dict[str, Any], measured: dict[str, Any] | None = None) -> dict[str, Any]:
    """Describe cuts using their recorded ranking scores and matching seed noise."""
    ranked = copy.deepcopy(record)
    for candidate in ranked["candidates"]:
        for entry in candidate["cuts"]:
            entry["value"] = entry.get("score", entry["value"])
    window = record.get("cut_window", 1)
    noise = copy.deepcopy(measured)
    if noise and window > 1:
        rows = measured["evaluations"]
        for index, row in enumerate(noise["evaluations"]):
            recent = rows[max(0, index + 1 - window) : index + 1]
            values = [
                statistics.fmean(seed) for seed in zip(*(r["values"] for r in recent), strict=True)
            ]
            row["spread"] = statistics.stdev(values)
    result = search.report(ranked, noise)
    sentences = result["sentences"]
    sentences[:] = [
        text.replace("clear of the noise", "clear of seed noise at this epoch")
        for text in sentences
    ]
    notes = []
    if window > 1:
        notes.append(
            f"Cut window {window}: ranking uses the mean of the last {window} recorded values "
            "(fewer when unavailable)."
        )
    if measured:
        settings = measured.get("config") or measured.get("params") or {}
        named = (
            " (" + ", ".join(f"{key}={value}" for key, value in settings.items()) + ")"
            if settings
            else ""
        )
        notes.append(
            f"Seed noise was measured at one configuration{named}; "
            "a gap clear of seed noise at a cut says nothing about whether the order "
            "holds at the end."
        )
        notes.append(
            "Seed spread uses "
            + (
                f"each seed's mean over the same cut window {window}."
                if window > 1
                else "each seed's value at the cut epoch."
            )
        )
    if len(record["cuts"]) > 1 and record.get("audit"):
        notes.append(f"The audit covers the first cut only (epoch {record['cuts'][0]}).")
    for index, epoch in enumerate(record["cuts"]):
        dropped = [
            c
            for c in record["candidates"]
            if len(c["cuts"]) > index
            and c["cuts"][index].get("kept") is False
            and not c["cuts"][index].get("failed")
        ]
        if dropped and not any(
            c.get("audit") and c.get("final") and not c["final"].get("failed") for c in dropped
        ):
            notes.append(f"Nothing dropped at the cut at epoch {epoch} was trained on.")
    sentences[:0] = notes
    result["energy"] = search_energy(record, measured)
    return result


def search_energy(record: dict[str, Any], noise: dict[str, Any] | None = None) -> dict[str, Any]:
    """Account for search runs from local files, keeping reusable noise separate."""
    from ..store.energy import configured_energy_settings, energy_account, gpu_energy

    candidates = []
    groups: dict[str, list[dict[str, Any]]] = {
        "training": [],
        "audit": [],
        "confirmation": [],
        "noise": [],
    }
    saved = 0.0
    saved_count = 0
    saved_sensors: set[str] = set()
    audit_split_complete = True
    for candidate in record["candidates"]:
        reader = RunReader(runs_dir() / (candidate.get("run") or "missing"))
        gpu = gpu_energy(reader)
        candidates.append({"candidate": candidate["id"], **gpu})
        training = dict(gpu)
        audit = dict(gpu)
        dropped = {}
        boundary = None
        if candidate.get("audit") and gpu["measured"]:
            # Audit resumes after the last dropped cut; events identify the boundary.
            dropped = next((c for c in candidate["cuts"] if c.get("kept") is False), {})
            epoch = dropped.get("epochs")
            points = search.evaluations(reader, record["metric"])
            boundary = (
                points[epoch - 1][1]
                if isinstance(epoch, int) and 0 < epoch <= len(points)
                else None
            )
            stages = gpu["stages"]
            if boundary is not None and stages:
                audit["joules"] = sum(s["joules"] for s in stages if s["started_at"] > boundary)
                audit["kwh"] = audit["joules"] / 3_600_000
                for part, is_audit in ((audit, True), (training, False)):
                    part["sensor"] = (
                        ", ".join(
                            sorted(
                                {
                                    s["sensor"]
                                    for s in stages
                                    if (s["started_at"] > boundary) == is_audit
                                }
                            )
                        )
                        or "none"
                    )
                audit["seconds_covered"] = sum(
                    s["seconds_covered"] for s in stages if s["started_at"] > boundary
                )
                training["seconds_covered"] -= audit["seconds_covered"]
                training["joules"] -= audit["joules"]
                training["kwh"] -= audit["kwh"]
                groups["audit"].append(audit)
            else:
                audit_split_complete = False
                groups["audit"].append({**audit, "measured": False})
        groups["training"].append(training)
        entries = [*candidate.get("cuts", []), candidate.get("final") or {}]
        completed = max(
            [e.get("epochs") or 0 for e in entries] + [reader.status().get("epochs") or 0]
        )
        pace_epochs = completed
        pace_kwh = gpu["kwh"]
        if candidate.get("audit"):
            pace_epochs = dropped.get("epochs") or 0
            pace_kwh = training["kwh"] if boundary is not None and gpu["stages"] else None
        full = reader.config().get("epochs")
        if (
            gpu["measured"]
            and completed
            and pace_epochs
            and pace_kwh is not None
            and isinstance(full, int)
            and full > completed
            and any(c.get("kept") is False for c in candidate["cuts"])
        ):
            saved += pace_kwh / pace_epochs * (full - completed)
            saved_count += 1
            saved_sensors.add(training["sensor"])
    for name, entries in (
        ("confirmation", record.get("confirm", [])),
        ("noise", (noise or {}).get("runs", [])),
    ):
        for entry in entries:
            run_id = entry.get("run") if isinstance(entry, dict) else entry
            groups[name].append(gpu_energy(RunReader(runs_dir() / (run_id or "missing"))))

    def total(items: list[dict[str, Any]]) -> dict[str, Any]:
        measured = [item for item in items if item["measured"]]
        return {
            "measured": bool(measured),
            "runs_measured": len(measured),
            "runs": len(items),
            "sensor": ", ".join(sorted({item["sensor"] for item in measured or items})) or "none",
            "kwh": sum(item["kwh"] for item in measured) if measured else None,
            "joules": sum(item["joules"] for item in measured) if measured else None,
            "seconds_covered": sum(item["seconds_covered"] or 0 for item in measured),
        }

    # Candidate totals already include the audit, so count each run once.
    combined = total([*candidates, *groups["confirmation"]])
    combined["_price_samples"] = [
        sample
        for item in [*candidates, *groups["confirmation"]]
        for sample in item.get("_price_samples", [])
    ]
    account = energy_account(combined, **configured_energy_settings())
    for item in [combined, *candidates, *groups["confirmation"], *groups["noise"]]:
        item.pop("_price_samples", None)
    return {
        "candidates": candidates,
        **{name: total(items) for name, items in groups.items()},
        "total": combined,
        "audit_split_complete": audit_split_complete,
        "account": account,
        "candidates_measured": sum(c["measured"] for c in candidates),
        "candidates_count": len(candidates),
        "saved_estimate": {
            "kwh": saved if saved_count else None,
            "candidates": saved_count,
            "sensor": ", ".join(sorted(saved_sensors)) or "none",
        },
    }
