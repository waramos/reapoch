"""Let Optuna propose a search's candidates. Standard library only at import.

Optuna is not a dependency. It is imported when a search asks for it, from the Python that
runs `tt` (not from a training environment), and a search without it never touches it.

The division of work: Optuna proposes, the tracker trains, cuts and records. Optuna's own
pruners are not used, so there is one rule for stopping a candidate, the search's cuts.
Nothing of Optuna's is stored. Each time a batch is wanted, a study is built in memory from
the search's record: a candidate that finished is a completed trial with its final value,
one that was cut is a pruned trial with the value it had at its last cut, one that failed
is a failed trial. So the record stays the only state, and a search that paused goes on
with the same history.
"""

from __future__ import annotations

import sys
from typing import Any

from ..store.search import format_value
from .sweep import SweepError


def _optuna() -> Any:
    try:
        import optuna
    except ImportError:
        raise SweepError(
            "--sampler optuna needs the optuna package in the Python that runs tt "
            f"({sys.executable}), and it is not installed there. Install it with that "
            "Python's pip (`python -m pip install optuna`), or leave --sampler out to sample "
            "the space at random."
        ) from None
    return optuna


def _distribution(optuna: Any, spec: dict[str, Any]) -> Any:
    kind = spec["kind"]
    if kind == "choice":
        return optuna.distributions.CategoricalDistribution(list(spec["values"]))
    if kind == "int":
        return optuna.distributions.IntDistribution(int(spec["low"]), int(spec["high"]))
    return optuna.distributions.FloatDistribution(
        float(spec["low"]), float(spec["high"]), log=kind == "log"
    )


def _typed(spec: dict[str, Any], text: str) -> Any:
    """A candidate's value as Optuna holds it, from the text it was run with."""
    if spec["kind"] == "choice":
        return text
    value = int(text) if spec["kind"] == "int" else float(text)
    # Text keeps six digits, which can step just over an end of the range.
    return min(max(value, spec["low"]), spec["high"])


def propose(record: dict[str, Any], count: int) -> list[dict[str, str]]:
    """The next `count` candidates, proposed by Optuna from what the search has found so far.

    The first batch is drawn at random, as Optuna's sampler does until it has trials to
    learn from. Raises SweepError when Optuna is not installed.
    """
    optuna = _optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler_settings = record["sampler"]
    space = sampler_settings["space"]
    distributions = {key: _distribution(optuna, spec) for key, spec in space.items()}
    states = optuna.trial.TrialState
    sampler = optuna.samplers.TPESampler(
        # Different for each batch, the same when a batch is asked for again.
        seed=int(sampler_settings.get("seed", 0)) + len(record["candidates"]),
        # One batch is the least Optuna can learn from; several asks in a row must not
        # all land on the same point.
        n_startup_trials=max(1, int(sampler_settings.get("batch") or 1)),
        constant_liar=True,
    )
    study = optuna.create_study(
        direction="maximize" if record["mode"] == "max" else "minimize", sampler=sampler
    )
    for candidate in record["candidates"]:
        params = {key: _typed(space[key], candidate["params"][key]) for key in space}
        final = candidate.get("final") or {}
        reached = [cut for cut in candidate.get("cuts") or [] if cut and not cut.get("failed")]
        if final.get("value") is not None and not final.get("failed"):
            trial = optuna.trial.create_trial(
                params=params, distributions=distributions, value=float(final["value"])
            )
        elif reached and reached[-1].get("value") is not None and candidate["state"] == "cut":
            last = reached[-1]
            trial = optuna.trial.create_trial(
                params=params,
                distributions=distributions,
                intermediate_values={int(last.get("epochs") or len(reached)): float(last["value"])},
                state=states.PRUNED,
            )
        elif candidate["state"] == "failed":
            trial = optuna.trial.create_trial(
                params=params, distributions=distributions, state=states.FAIL
            )
        else:
            continue  # still in play: nothing to tell yet
        study.add_trial(trial)
    proposals = []
    for _ in range(count):
        asked = study.ask(distributions)
        proposals.append({key: format_value(asked.params[key]) for key in space})
    return proposals
