"""An experiment loop that works inside an energy budget.

It changes one setting of a small model at a time, trains, reads the result back from
Reapoch, keeps the change only when it is clear of seed noise, and stops when a budget of
energy, or of money at the electricity price Reapoch is given, is used up.

    python loop.py --budget-wh 10 --other-watts 65   # on a CPU: the machine's draw is your estimate
    python loop.py --budget-wh 10 --backend cuda     # on a GPU with a power sensor: measured
    python loop.py --budget-cost 0.002               # money, once a price is set (see `tt price`)

The script drives the `tt` command line, as an agent would, and never reads the store's
files. README.md has the nine rules it follows and why.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

METRIC = "val/accuracy"
TEST_METRIC = "test/accuracy"
SEARCH_ORDER = ("lr", "width", "weight_decay", "dropout")
BASELINE_SETTINGS: dict[str, float | int] = {
    "lr": 0.00003,
    "width": 16,
    "weight_decay": 0.0,
    "dropout": 0.0,
}

UNMEASURED = (
    "this run's energy was not measured, so a budget cannot be kept. A run on the CPU has no "
    "measured energy of its own: pass --other-watts W, your own estimate of the machine's "
    "draw, which is then labelled as entered and not measured. A run of a few seconds is too "
    "short for the power sensor, which is read about every two seconds: raise --epochs."
)
NO_PRICE = (
    "the tool reported no cost for this run, so a budget in money cannot be kept. Set a price "
    "with `tt config set energy.price_source PROVIDER:ZONE` (a daily price; see `tt price`) or "
    "`tt config set energy.price_per_kwh 0.30` (your own tariff)."
)


class ToolError(RuntimeError):
    """A `tt` command failed or answered with something unexpected."""


class Stop(Exception):
    """The loop ends here. Exit code 0 for a budget used up, 1 for one that cannot be kept."""

    def __init__(self, reason: str, code: int = 0) -> None:
        super().__init__(reason)
        self.code = code


# --- the decisions, as functions of numbers ------------------------------------------------


@dataclass(frozen=True)
class Proposal:
    """The incumbent's settings with one of them changed."""

    settings: dict[str, float | int]
    key: str
    old_value: float | int
    new_value: float | int
    direction: str


@dataclass(frozen=True)
class Decision:
    """A candidate's seeds against the incumbent's."""

    kept: bool
    candidate_mean: float
    incumbent_mean: float
    margin_needed: float
    margin_found: float
    candidate_std: float
    incumbent_std: float


def settings_key(settings: Mapping[str, float | int]) -> tuple[float, int, float, float]:
    """One value per combination of settings, however the floats were arrived at."""
    return (
        float(f"{float(settings['lr']):.6g}"),
        int(settings["width"]),
        float(f"{float(settings['weight_decay']):.6g}"),
        round(float(settings["dropout"]), 2),
    )


def _step(key: str, value: float | int, direction: str) -> float | int | None:
    # Rule 4: a rate moves by a factor, because its effect is spread over orders of magnitude.
    up = direction == "up"
    if key in ("lr", "weight_decay"):
        if float(value) == 0.0:
            return 0.0001 if up else None
        return float(f"{float(value) * 3.0 if up else float(value) / 3.0:.6g}")
    if key == "width":
        return int(value) * 2 if up else (int(value) // 2 if int(value) >= 2 else None)
    stepped = round(float(value) + (0.1 if up else -0.1), 1)
    return stepped if 0.0 <= stepped <= 0.5 else None


def neighbours(
    settings: Mapping[str, float | int],
    tried: Iterable[tuple[float, int, float, float] | Mapping[str, float | int]],
    prefer: str | None = None,
) -> list[Proposal]:
    """The changes of one setting that have not been tried, in the order they are tried."""
    # Rule 3: one change at a time, or nobody can say which change did it.
    # Rule 5: the neighbours of the incumbent, so there is no fixed range to run out of.
    seen = {item if isinstance(item, tuple) else settings_key(item) for item in tried}
    proposals = []
    for key in SEARCH_ORDER:
        for direction in ("down", "up") if prefer == "down" else ("up", "down"):
            value = _step(key, settings[key], direction)
            if value is not None and settings_key({**settings, key: value}) not in seen:
                changed = {**settings, key: value}
                proposals.append(Proposal(changed, key, settings[key], value, direction))
    return proposals


def screen(first_value: float, incumbent_values: list[float]) -> bool:
    """Whether a candidate's first seed is good enough to pay for the others."""
    # Rule 7: a candidate below the incumbent's worst seed will not clear rule 6.
    return first_value >= min(incumbent_values)


def decide(candidate_values: list[float], incumbent_values: list[float]) -> Decision:
    """Keep a candidate only when its mean is better by more than seed noise explains."""
    # Rule 6: twice the standard error of the difference between the two means.
    n_c, n_i = len(candidate_values), len(incumbent_values)
    mean_c, mean_i = statistics.mean(candidate_values), statistics.mean(incumbent_values)
    std_c = statistics.stdev(candidate_values) if n_c >= 2 else 0.0
    std_i = statistics.stdev(incumbent_values) if n_i >= 2 else 0.0
    if n_c < 2 or n_i < 2:
        return Decision(False, mean_c, mean_i, float("inf"), mean_c - mean_i, std_c, std_i)
    needed = 2.0 * math.sqrt(std_c**2 / n_c + std_i**2 / n_i)
    found = mean_c - mean_i
    return Decision(found > needed, mean_c, mean_i, needed, found, std_c, std_i)


def can_afford(spent: float, largest: float, reserve: float, budget: float) -> bool:
    """Whether one more run, taken to need as much as the largest so far, stays inside."""
    return spent + largest + reserve <= budget


# --- the tool, through its command line -----------------------------------------------------


@dataclass(frozen=True)
class Account:
    """What `tt energy --json` says about one run."""

    measured: bool
    used_gpu: bool | None
    gpu_energy_kwh: float | None
    total_energy_kwh: float | None
    cost: float | None
    currency: str | None
    price_per_kwh: float | None
    sensor: str | None

    def kwh(self) -> float | None:
        """The energy to charge for the run, or None when there is nothing to go by."""
        if not self.measured:
            return None
        if self.total_energy_kwh is not None:
            energy = self.total_energy_kwh  # the GPU as measured, plus the entered rest
        elif self.used_gpu is False:
            return None  # the GPU's idle draw is not the energy of a run on the CPU
        else:
            energy = self.gpu_energy_kwh
        return energy or None  # zero: the run was over before the sensor was read twice


def _override(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return f"{key}={'true' if value else 'false'}"
    return f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"


class Tool:
    """Every call to `tt` the loop makes, so that a test can put a fake in its place."""

    def __init__(
        self,
        tt_path: str | None = None,
        workdir: Path | None = None,
        timeout_s: float = 1800.0,
        other_watts: float | None = None,
        backend: str | None = None,
    ) -> None:
        self.tt_cmd = (
            [tt_path] if tt_path else [sys.executable, "-m", "training_tracker.launcher.cli"]
        )
        self.workdir = workdir or Path(__file__).resolve().parent
        self.timeout_s = timeout_s
        self.other_watts = other_watts
        self.backend = backend

    def _run(self, args: list[str], timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
        command = [*self.tt_cmd, *args]
        try:
            return subprocess.run(
                command,
                cwd=self.workdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"command {command!r} did not answer in {timeout:.0f} s") from None

    def _json(self, args: list[str], *, any_exit: bool = False, timeout: float = 120.0) -> dict:
        proc = self._run(args, timeout=timeout)
        failed = f"command {[*self.tt_cmd, *args]!r} failed (exit {proc.returncode})"
        try:
            document = json.loads(proc.stdout)
        except json.JSONDecodeError:
            raise ToolError(f"{failed}: {proc.stderr.strip()}") from None
        if not isinstance(document, dict):
            raise ToolError(f"{failed}: its output is not a JSON object")
        if proc.returncode != 0 and not any_exit:
            error = document.get("error")
            message = error.get("message") if isinstance(error, dict) else proc.stderr.strip()
            raise ToolError(f"{failed}: {message}")
        return document

    def start(
        self,
        name: str,
        settings: Mapping[str, Any],
        question: str,
        prediction: str,
        baseline: str | None,
        group: str,
    ) -> str:
        """Start one training in the background and return its run id."""
        args = ["run", "--detach", "--json", "--name", name, "--group", group]
        args += ["--question", question, "--predict", prediction]
        if baseline is not None:
            args += ["--baseline", baseline]
        if self.backend:
            args += ["--backend", self.backend]
        overrides = [_override(key, value) for key, value in settings.items()]
        document = self._json([*args, "--", sys.executable, "train.py", *overrides])
        run_id = document.get("id")
        if not isinstance(run_id, str) or not run_id:
            raise ToolError(f"`tt run --detach` gave no run id: {document!r}")
        return run_id

    def wait(self, run_ids: list[str]) -> dict[str, str]:
        """Wait for runs to end; the state of each (finished, failed, stopped or stale)."""
        # `tt wait` exits non-zero when a run failed, and still prints its document.
        document = self._json(["wait", *run_ids, "--json"], any_exit=True, timeout=self.timeout_s)
        if "runs" not in document:
            raise ToolError(f"`tt wait` gave no runs: {document!r}")
        return {entry["id"]: entry["state"] for entry in document["runs"]}

    def best(self, run_ids: list[str], metric: str) -> list[float | None]:
        """Each run's best value of a declared metric, as the tool reads it."""
        # Rule 2: the best value of the declared validation metric, never the last value,
        # the training loss or the test split.
        if len(run_ids) == 1:
            document = self._json(["show", run_ids[0], "--json"])
            entry = (document.get("declarations") or {}).get("metrics", {}).get(metric) or {}
            bests = [entry.get("best")]
        else:
            document = self._json(["compare", *run_ids, "--json"])
            entry = (document.get("declared") or {}).get("metrics", {}).get(metric) or {}
            bests = list(entry.get("best") or [])
        bests += [None] * (len(run_ids) - len(bests))
        return [
            float(best["value"])
            if isinstance(best, dict) and best.get("value") is not None
            else None
            for best in bests
        ]

    def energy(self, run_ids: list[str]) -> list[Account]:
        """Each run's energy and cost, as the tool accounts for them."""
        args = ["energy", *run_ids, "--json"]
        if self.other_watts is not None:
            args += ["--other-watts", str(self.other_watts)]
        fields = ("used_gpu", "gpu_energy_kwh", "total_energy_kwh", "cost", "currency")
        return [
            Account(
                measured=bool(item.get("measured")),
                price_per_kwh=item.get("price_per_kwh"),
                sensor=item.get("sensor"),
                **{key: item.get(key) for key in fields},
            )
            for item in self._json(args).get("runs", [])
        ]

    def price(self) -> dict[str, Any] | None:
        """Today's price as `tt price --json` gives it, or None when no source is set."""
        try:
            document = self._json(["price", "--json"])
        except ToolError:
            return None
        return document if document.get("source") else None

    def log_entry(self, run_id: str, baseline: str, directory: str) -> str:
        """Have `tt log-entry` draft an experiment-log entry in a directory; the file's path."""
        proc = self._run(["log-entry", run_id, "--baseline", baseline, "-o", directory])
        if proc.returncode != 0:
            raise ToolError(f"`tt log-entry {run_id}` failed: {proc.stderr.strip()}")
        return proc.stdout.strip()


# --- the budget -----------------------------------------------------------------------------


@dataclass
class Budget:
    """What may be spent, in Wh or in money, and what has been."""

    limit: float
    in_money: bool
    spent: float = 0.0
    largest: float = 0.0  # the most one run has used: what the next is taken to need
    reserve: float = 0.0  # kept back for the two runs on the test split (rule 8)
    energy_wh: float = 0.0
    costs: list[float | None] = field(default_factory=list)
    currency: str | None = None
    price_per_kwh: float | None = None

    @property
    def cost(self) -> float | None:
        """The cost of every run so far, or None when the tool priced none or only some."""
        known = [cost for cost in self.costs if cost is not None]
        return sum(known) if known and len(known) == len(self.costs) else None

    def charge(self, account: Account, finished: bool = True) -> float:
        """Add one run's energy, and its cost, to what has been spent; return what it used."""
        kwh = account.kwh()
        if kwh is None and not finished:
            return 0.0  # a run that died at once has next to nothing to charge
        if kwh is None:
            raise Stop(UNMEASURED, 1)
        if self.in_money and account.cost is None:
            raise Stop(NO_PRICE, 1)
        self.energy_wh += kwh * 1000.0
        self.costs.append(account.cost)
        self.currency = account.currency or self.currency
        if account.price_per_kwh is not None:
            self.price_per_kwh = account.price_per_kwh
        used = float(account.cost) if self.in_money else kwh * 1000.0
        self.spent += used
        self.largest = max(self.largest, used)
        return used

    def allows_a_run(self, reserve: float | None = None) -> bool:
        kept_back = self.reserve if reserve is None else reserve
        return can_afford(self.spent, self.largest, kept_back, self.limit)

    def amount(self, value: float) -> str:
        if not self.in_money:
            return f"{value:.2f} Wh"
        return f"{value:.6f} {self.currency or ''}".rstrip()

    def progress(self) -> str:
        return f"{self.amount(self.spent)} of {self.amount(self.limit)} spent"


# --- the loop -------------------------------------------------------------------------------


def _spread(mean: float | None, std: float | None) -> str:
    return "-" if mean is None else f"{mean:.3f} +/- {std or 0.0:.3f}"


class Loop:
    """The search: the incumbent, what has been tried, and what has been spent."""

    def __init__(self, tool: Tool, args: argparse.Namespace) -> None:
        self.tool, self.args = tool, args
        in_money = args.budget_cost is not None
        self.budget = Budget(float(args.budget_cost if in_money else args.budget_wh), in_money)
        self.group = args.group or time.strftime("loop-%Y%m%d-%H%M%S", time.gmtime())
        self.incumbent = dict(BASELINE_SETTINGS)
        self.incumbent_runs: list[str] = []
        self.incumbent_values: list[float] = []
        self.baseline_runs: list[str] = []
        self.baseline_values: list[float] = []
        self.baseline_used: list[float] = []
        self.tried = {settings_key(self.incumbent)}
        self.kept_moves: set[tuple[str, str]] = set()
        self.prefer: str | None = None
        self.runs: list[str] = []
        self.rounds: list[dict[str, Any]] = []
        self.skipped_seeds = 0
        self.test_runs: dict[str, str | None] = {"baseline": None, "incumbent": None}
        self.test_values: dict[str, float | None] = {"baseline": None, "incumbent": None}

    def train(
        self,
        name: str,
        settings: dict[str, Any],
        question: str,
        prediction: str,
        baseline: str | None,
    ) -> tuple[str, bool, float]:
        """Train one run to its end and charge it: its id, whether it finished, what it used."""
        # Rule 9: the question and the prediction are written down before the result exists.
        if self.args.epochs is not None:
            settings = {**settings, "epochs": self.args.epochs}
        run_id = self.tool.start(name, settings, question, prediction, baseline, self.group)
        self.runs.append(run_id)
        finished = self.tool.wait([run_id]).get(run_id) == "finished"
        (account,) = self.tool.energy([run_id])
        used = self.budget.charge(account, finished)
        energy = f"{(account.kwh() or 0.0) * 1000.0:.2f} Wh"
        if account.cost is not None:
            energy += f", {account.cost:.6f} {account.currency or ''}".rstrip()
        # The live part: after every run, what it used and what is left.
        print(f"  {name} ({run_id})  {energy}  [{self.budget.progress()}]", flush=True)
        return run_id, finished, used

    def values(self, run_ids: list[str]) -> list[float]:
        found = self.tool.best(run_ids, METRIC)
        if any(value is None for value in found):
            raise ToolError(f"a run of {run_ids} recorded no {METRIC}")
        return [float(value) for value in found]

    def baseline(self) -> None:
        # Rule 1: never decide on one seed. The starting settings are trained on every seed.
        print(f"baseline: {self.args.seeds} seeds (group {self.group})", flush=True)
        for seed in range(self.args.seeds):
            if seed and not self.budget.allows_a_run(reserve=0.0):
                raise Stop(f"the budget ran out during the baseline, before seed {seed}")
            question = f"What {METRIC} do the starting settings reach (seed {seed})?"
            run_id, finished, used = self.train(
                f"baseline-s{seed}", {**self.incumbent, "seed": seed}, question, "unsure", None
            )
            if not finished:
                raise ToolError(f"baseline run {run_id} did not finish")
            self.baseline_runs.append(run_id)
            self.baseline_used.append(used)
        self.baseline_values = self.values(self.baseline_runs)
        self.incumbent_runs = list(self.baseline_runs)
        self.incumbent_values = list(self.baseline_values)
        # Rule 8: the two runs on the test split at the end are paid for from the start.
        self.budget.reserve = 2.0 * statistics.mean(self.baseline_used)
        mean, std = statistics.mean(self.baseline_values), statistics.stdev(self.baseline_values)
        print(
            f"baseline {METRIC} {_spread(mean, std)}; "
            f"{self.budget.amount(self.budget.reserve)} kept back for the final test",
            flush=True,
        )

    def try_change(self, number: int, change: Proposal) -> None:
        """Train one proposed change, seed by seed, and keep it or not."""
        label = f"{change.key} {change.old_value:g} -> {change.new_value:g}"
        question = (
            f"Does {change.key} {change.new_value:g} raise {METRIC} over {change.old_value:g}?"
        )
        moved_before = (change.key, change.direction) in self.kept_moves
        prediction = "higher" if moved_before else "unsure"
        energy_before, runs, values = self.budget.energy_wh, [], []
        outcome: tuple[str, str] | None = None
        stopped: Stop | None = None
        for seed in range(self.args.seeds):
            if not self.budget.allows_a_run():
                stopped = Stop(
                    f"the budget would not cover another run: round {number} ({label}) "
                    f"stopped before seed {seed}"
                )
                outcome = ("stopped", str(stopped))
                break
            self.tried.add(settings_key(change.settings))
            run_id, finished, _ = self.train(
                f"r{number}-{change.key}-{change.direction}-s{seed}",
                {**change.settings, "seed": seed},
                question,
                prediction,
                self.incumbent_runs[0],
            )
            runs.append(run_id)
            if not finished:
                outcome = ("discarded", f"run {run_id} did not finish")
                break
            if seed == 0:
                # Rule 7: the first seed is trained alone, and a candidate that is already
                # below the incumbent's worst seed is not trained further.
                values = self.values([run_id])
                if not screen(values[0], self.incumbent_values):
                    self.skipped_seeds += self.args.seeds - 1
                    worst = min(self.incumbent_values)
                    reason = f"first seed {values[0]:.3f}, below the incumbent's worst {worst:.3f}"
                    outcome = ("discarded", f"screened out: {reason}")
                    break
        decision = None
        if outcome is None:
            values = self.values(runs)
            decision = decide(values, self.incumbent_values)
            if decision.kept:
                outcome = ("kept", f"clear by {decision.margin_found - decision.margin_needed:.4f}")
                if self.args.log:
                    # The draft sets the kept run's numbers against the incumbent it replaced.
                    entry = self.tool.log_entry(runs[0], self.incumbent_runs[0], self.args.log)
                    print(f"  log entry drafted: {entry}", flush=True)
                self.incumbent, self.incumbent_runs = dict(change.settings), runs
                self.incumbent_values = values
                self.prefer = change.direction
                self.kept_moves.add((change.key, change.direction))
            else:
                missed = decision.margin_needed - decision.margin_found
                outcome = ("discarded", f"inside seed noise: missed by {missed:.4f}")
        used_wh = self.budget.energy_wh - energy_before
        self.rounds.append(
            {
                "round": number,
                "change": {
                    "key": change.key,
                    "from": change.old_value,
                    "to": change.new_value,
                    "direction": change.direction,
                },
                "question": question,
                "prediction": prediction,
                "run_ids": runs,
                "values": values,
                "decision": outcome[0],
                "reason": outcome[1],
                "candidate_mean": decision.candidate_mean if decision else None,
                "candidate_std": decision.candidate_std if decision else None,
                "incumbent_mean": decision.incumbent_mean if decision else None,
                "incumbent_std": decision.incumbent_std if decision else None,
                "margin_found": decision.margin_found if decision else None,
                "margin_needed": decision.margin_needed if decision else None,
                "energy_wh": used_wh,
            }
        )
        compared = (
            f"{METRIC} {_spread(decision.candidate_mean, decision.candidate_std)} against "
            f"{_spread(decision.incumbent_mean, decision.incumbent_std)}   "
            if decision
            else ""
        )
        print(
            f"round {number}  {label}   {compared}{outcome[0]} ({outcome[1]})   "
            f"{used_wh:.2f} Wh this round, {self.budget.progress()}",
            flush=True,
        )
        if stopped:
            raise stopped

    def final_test(self) -> None:
        # Rule 8: the test split is used once, at the end, and nothing is chosen from it.
        if not self.baseline_values:
            return
        expected = statistics.mean(self.baseline_used)
        cases = [("baseline", dict(BASELINE_SETTINGS), self.baseline_runs[0])]
        if self.incumbent != BASELINE_SETTINGS:
            cases.append(("incumbent", self.incumbent, self.incumbent_runs[0]))
        print("final test: the held-out split, once", flush=True)
        for which, settings, baseline in cases:
            if self.budget.spent + expected > self.budget.limit:
                print(f"  no budget left for the {which} settings' test run")
                continue
            question = f"What {TEST_METRIC} do the {which} settings reach on the held-out split?"
            run_id, finished, _ = self.train(
                f"final-test-{which}",
                {**settings, "seed": 0, "final_test": True},
                question,
                "unsure",
                baseline,
            )
            self.test_runs[which] = run_id
            if finished:
                self.test_values[which] = self.tool.best([run_id], TEST_METRIC)[0]
        if len(cases) == 1:
            # Nothing was kept, so the final settings are the first: one run answers for both.
            self.test_runs["incumbent"] = self.test_runs["baseline"]
            self.test_values["incumbent"] = self.test_values["baseline"]

    def report(self, stop_reason: str, exit_code: int) -> dict[str, Any]:
        budget = self.budget
        per_run_wh = budget.energy_wh / len(self.runs) if self.runs else 0.0
        return {
            "group": self.group,
            "budget": {
                "kind": "cost" if budget.in_money else "wh",
                "limit": budget.limit,
                "spent": budget.spent,
                "currency": budget.currency,
                "reserve": budget.reserve,
            },
            "initial_settings": dict(BASELINE_SETTINGS),
            "final_settings": self.incumbent,
            "baseline": {
                "run_ids": self.baseline_runs,
                "values": self.baseline_values,
                "mean": statistics.mean(self.baseline_values) if self.baseline_values else None,
                "std": (
                    statistics.stdev(self.baseline_values)
                    if len(self.baseline_values) >= 2
                    else None
                ),
            },
            "rounds": self.rounds,
            "final_test": {
                "baseline_run_id": self.test_runs["baseline"],
                "baseline_test_accuracy": self.test_values["baseline"],
                "incumbent_run_id": self.test_runs["incumbent"],
                "incumbent_test_accuracy": self.test_values["incumbent"],
            },
            "totals": {
                "runs": len(self.runs),
                "energy_wh": budget.energy_wh,
                "cost": budget.cost,
                "currency": budget.currency,
                "price_per_kwh": budget.price_per_kwh,
                "skipped_seeds": self.skipped_seeds,
                # What rule 7 saved: the seeds it did not train, at the mean energy of a run.
                "estimated_saved_wh": self.skipped_seeds * per_run_wh,
            },
            "run_ids": self.runs,
            "stop_reason": stop_reason,
            "exit_code": exit_code,
        }


def _announce(tool: Tool, budget: Budget) -> None:
    """Say what the budget is and, when the tool has a daily price, what it is today."""
    price = tool.price()
    mean = price.get("cost_price_per_kwh") if price else None
    money = (price.get("currency") or "") if price else ""
    if not budget.in_money:
        print(f"budget: {budget.limit:g} Wh")
    elif mean and mean > 0:
        in_wh = budget.limit / mean * 1000.0
        print(f"budget: {budget.limit:g} {money}, about {in_wh:.1f} Wh at today's mean price")
    else:
        print(f"budget: {budget.limit:g}, in the currency of the price the tool reports")
    if price and mean is not None:
        print(
            f"price: {price.get('source')}, {mean:.4f} {money}/kWh on average for "
            f"{price.get('date')}; {price.get('kind')}"
        )


def run_loop(tool: Tool, args: argparse.Namespace) -> dict[str, Any]:
    """Run the search inside its budget, print what happened and write the report."""
    if args.seeds < 2:
        raise ValueError("--seeds must be at least 2: one seed cannot show seed noise")
    loop = Loop(tool, args)
    _announce(tool, loop.budget)
    stop_reason, exit_code = "", 0
    try:
        loop.baseline()
        for number in range(1, args.max_rounds + 1):
            proposals = neighbours(loop.incumbent, loop.tried, loop.prefer)
            if not proposals:
                stop_reason = "every neighbour of the final settings has been tried"
                break
            loop.try_change(number, proposals[0])
        else:
            stop_reason = f"--max-rounds ({args.max_rounds}) reached"
    except Stop as stop:
        stop_reason, exit_code = str(stop), stop.code
    if exit_code == 0:
        try:
            loop.final_test()
        except Stop as stop:
            stop_reason, exit_code = str(stop), stop.code
    report = loop.report(stop_reason, exit_code)
    _summary(report, loop.budget)
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_finite(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _finite(value: Any) -> Any:
    """Strict JSON has no NaN or infinity: they are written as null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    return [_finite(item) for item in value] if isinstance(value, list) else value


def _summary(report: dict[str, Any], budget: Budget) -> None:
    print("\nround  change                         candidate         incumbent         decision")
    for entry in report["rounds"]:
        change = entry["change"]
        label = f"{change['key']} {change['from']:g} -> {change['to']:g}"
        print(
            f"{entry['round']:>5}  {label:<29}  "
            f"{_spread(entry['candidate_mean'], entry['candidate_std']):<16}  "
            f"{_spread(entry['incumbent_mean'], entry['incumbent_std']):<16}  "
            f"{entry['decision']}: {entry['reason']} "
            f"({len(entry['run_ids'])} runs, {entry['energy_wh']:.2f} Wh)"
        )
    changed = {
        key: (report["initial_settings"][key], value)
        for key, value in report["final_settings"].items()
        if value != report["initial_settings"][key]
    }
    print(
        "settings: "
        + (", ".join(f"{k} {a:g} -> {b:g}" for k, (a, b) in changed.items()) or "unchanged")
    )
    test, totals = report["final_test"], report["totals"]
    first, final = test["baseline_test_accuracy"], test["incumbent_test_accuracy"]
    if first is not None and final is not None:
        print(
            f"{TEST_METRIC}, held out until now: {first:.3f} with the first settings, "
            f"{final:.3f} with the final"
        )
    spent = f"{totals['runs']} runs, {totals['energy_wh']:.2f} Wh"
    if totals["cost"] is not None:
        spent += f", {totals['cost']:.6f} {totals['currency'] or ''}".rstrip()
        if totals["price_per_kwh"] is not None:
            spent += f" (last run priced at {totals['price_per_kwh']:.4f}/kWh)"
    print(f"spent: {spent}; budget {budget.amount(budget.limit)}")
    if totals["skipped_seeds"]:
        print(
            f"screening left {totals['skipped_seeds']} seeds untrained: "
            f"about {totals['estimated_saved_wh']:.2f} Wh not spent"
        )
    print(f"stopped: {report['stop_reason']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="An experiment loop inside an energy budget.")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--budget-wh", type=float, help="energy budget in watt-hours")
    budget.add_argument(
        "--budget-cost", type=float, help="budget in money, in the currency of the tool's price"
    )
    parser.add_argument(
        "--other-watts",
        type=float,
        help="your estimate of the rest of the machine's draw, in watts",
    )
    parser.add_argument("--backend", help="backend for `tt run` (cpu, cuda, rocm, mps, xpu)")
    parser.add_argument("--seeds", type=int, default=3, help="seeds per setting, at least 2")
    parser.add_argument("--max-rounds", type=int, default=12, help="changes to try at most")
    parser.add_argument("--epochs", type=int, help="epochs of each training (default: train.py's)")
    parser.add_argument("--group", help="group for the runs (default: loop- and the UTC time)")
    parser.add_argument("--report", default="loop-report.json", help="where the JSON report goes")
    parser.add_argument(
        "--log", metavar="DIR", help="draft a `tt log-entry` there for each kept change"
    )
    parser.add_argument("--tt", help="the `tt` executable (default: this Python's)")
    parser.add_argument("--timeout-minutes", type=float, default=30.0, help="limit for one run")
    parser.add_argument("--dry-run", action="store_true", help="print the first proposals only")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seeds < 2:
        parser.error("--seeds must be at least 2: one seed cannot show seed noise")
    if args.max_rounds < 0 or (args.epochs is not None and args.epochs < 1):
        parser.error("--max-rounds must not be negative and --epochs must be at least 1")
    if not math.isfinite(args.timeout_minutes) or args.timeout_minutes <= 0:
        parser.error("--timeout-minutes must be a positive number")
    if args.other_watts is not None and not (
        math.isfinite(args.other_watts) and args.other_watts >= 0
    ):
        parser.error("--other-watts must be a number that is not negative")
    if args.dry_run:
        for number, change in enumerate(neighbours(BASELINE_SETTINGS, set()), 1):
            print(f"{number}. {change.key}: {change.old_value:g} -> {change.new_value:g}")
        return 0
    if args.budget_wh is None and args.budget_cost is None:
        parser.error("one of --budget-wh and --budget-cost is required")
    for value, flag in ((args.budget_wh, "--budget-wh"), (args.budget_cost, "--budget-cost")):
        if value is not None and not (math.isfinite(value) and value > 0):
            parser.error(f"{flag} must be a positive number")
    tool = Tool(
        tt_path=args.tt,
        timeout_s=args.timeout_minutes * 60.0,
        other_watts=args.other_watts,
        backend=args.backend,
    )
    try:
        return int(run_loop(tool, args)["exit_code"])
    except ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
