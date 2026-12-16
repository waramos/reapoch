# An experiment loop inside an energy budget

`loop.py` searches a small model's settings one change at a time and stops when an energy or money budget is spent. It drives Reapoch via the CLI (`tt run`, `tt show`, `tt compare`, `tt energy`) as an agent would, never reading store files directly.

`train.py` trains a small classifier on synthetic data (no downloads) with deliberately poor defaults (low learning rate, narrow width) so the search has room to improve. One training takes about ten seconds on a desktop CPU. It is an example to read and to copy. The model is a toy; the rules are the point.

## Run it

```sh
cd examples/experiment_loop
python loop.py --dry-run                           # the first proposals, and nothing started
python loop.py --budget-wh 4 --other-watts 65      # on a CPU
python loop.py --budget-wh 4 --backend cuda        # on a GPU with a power sensor
python loop.py --budget-cost 0.001                 # in money, once a price is set
```

Use a Python environment with PyTorch and Reapoch (here: `pixi run -e torch python loop.py ...`).

**On a CPU** there is no measured energy for the run itself, so pass `--other-watts` as your estimate of the machine's draw while training (labelled as entered, not measured). **On a GPU** with a power sensor (NVIDIA, or AMD on Linux and Windows), GPU energy is measured and `--other-watts` optionally adds an estimate for the rest of the machine.

**In money**, set a tariff or a published daily price (fetched once a day and applied interval by interval):

```sh
tt config set energy.price_per_kwh 0.30            # your tariff, with energy.currency
tt config set energy.price_source energinet:DK1    # or a daily price: see `tt price`
```

[docs/energy.md](../../docs/energy.md#a-live-price) lists the sources and price types; three of the four are wholesale prices, not household tariffs.

## What it prints

```text
budget: 4 Wh
price: energinet:DK1, 0.1592 EUR/kWh on average for 2026-11-18; wholesale day-ahead price (not what a household pays: delivery, fees and taxes are not in it)
baseline: 3 seeds (group loop-20261118-165246)
  baseline-s0 (20261118-085247-b5ni)  0.23 Wh, 0.000050 EUR  [0.23 Wh of 4.00 Wh spent]
  ...
baseline val/accuracy 0.612 +/- 0.003; 0.47 Wh kept back for the final test
  r1-lr-up-s0 (20261118-085331-fbsw)  0.24 Wh, 0.000051 EUR  [0.94 Wh of 4.00 Wh spent]
  ...
round 1  lr 3e-05 -> 9e-05   val/accuracy 0.661 +/- 0.004 against 0.612 +/- 0.003   kept (clear by 0.0433)   0.72 Wh this round, 1.42 Wh of 4.00 Wh spent
```

After each run, `loop.py` prints what the run used and how much of the budget is spent; after each round, candidate mean and spread over seeds against the incumbent and whether it was kept. At the end, it prints a round table, the settings that changed, held-out test accuracy for initial and final settings, totals, and stop reason. The same goes to `loop-report.json` (`--report PATH`) as strict JSON with run ids for `tt show` or the dashboard. `--log DIR` calls `tt log-entry` to draft an experiment-log entry there for each kept change.

## The nine rules, and why

Each rule is commented where applied in `loop.py`:

1. **Never decide on one seed.** Initial settings and candidates train on the same seeds (`--seeds`, default 3) so lucky seeds do not mislead.
2. **Decide on the best value of the declared validation metric** as reported by Reapoch, not the last value (which may be past the best), training loss (which rewards memorising), or test split.
3. **One change at a time**, so each effect has one cause.
4. **Rates move by a factor.** Learning rate and weight decay go up or down threefold, width twofold; their effect spans orders of magnitude, and equal steps would crowd one end.
5. **No fixed range.** Each proposal neighbours the current best, so when the best is at the edge of what was tried, the next lies beyond it; no combination is trained twice.
6. **Clear seed noise.** A change is kept only when its mean beats the incumbent's by over twice the standard error of the difference; otherwise the report records the shortfall.
7. **Screen before confirming.** A candidate trains seed 0 first; if below the incumbent's worst seed, remaining seeds are skipped to save energy.
8. **The test split is used once, at the end.** Initial and final settings are each trained once more and scored on untouched test data, with their energy reserved from the start.
9. **State question and prediction beforehand** (`tt run --question ... --predict ...`), naming the incumbent as baseline. A prediction written afterwards is not one.

## What the budget counts

- Before each run, `loop.py` checks that what has been spent plus the most any one run has used so far plus the test reserve stays inside the budget; otherwise it stops and names the skipped run. A run exceeding prior peaks can push the total slightly over budget.
- **Energy**: GPU power sensor readings roughly every two seconds; the rest of the machine counts only as the constant you enter. The second or so before the first reading is missed; Reapoch reports coverage (about 85 per cent for a ten-second run).
- Trainings of a few seconds are too short to measure; the loop stops and asks for more epochs.
- **Money**: that energy priced by your tariff or the fetched price of each interval the run spanned (wholesale prices reflect wholesale energy value, not a bill).
- **Not counted**: overhead outside runs (the loop, idle gaps), cooling, and power-supply losses.

## The same loop by hand

An agent or human can run the same steps manually:

```sh
tt run --detach --json --name r1-lr-up-s0 --group my-loop \
  --question "Does lr 9e-05 raise val/accuracy over 3e-05?" --predict unsure --baseline BASELINE_ID \
  -- python train.py lr=9e-05 seed=0
tt wait RUN_ID --json
tt show RUN_ID --json                  # one run; `tt compare ID ID ID --json` for several seeds
tt energy RUN_ID --json                # add --other-watts 65 on a CPU
tt price                               # today's price, when a source is set
tt log-entry RUN_ID --baseline BASELINE_ID
```

The script only adds bookkeeping: tried combinations, the rule 6 check, and the budget.

## What has been run

Three times on 2026-11-18, using the published day-ahead wholesale price for one Danish zone (`energinet:DK1`):

| Where | Budget | Trainings | Energy | Cost | Settings at the end | `test/accuracy`, first and final |
|---|---|---|---|---|---|---|
| Linux desktop CPU (8 cores), `--other-watts 65` | 4 Wh | 16, about 10 s each | 3.75 Wh, of which the 65 W is entered | 0.000795 EUR | lr 3e-05 to 0.00027 | 0.600 and 0.657 |
| Hosted Tesla T4, GPU energy measured by NVML | 6 Wh | 23, about 39 s each | 5.83 Wh | 0.001218 EUR | lr 3e-05 to 0.00243, width 16 to 32 | 0.600 and 0.725 |
| The same T4 | 0.0008 EUR | 14 | 3.61 Wh | 0.000759 EUR | lr 3e-05 to 0.00027 | 0.600 and 0.657 |

Each stopped when the budget could not cover another training, then ran the final test inside the budget. On CPU, a third learning-rate step looked better by 0.008 but was discarded after missing the seed-noise test by 0.0006.

T4 rows come from printed summaries; full reports were lost when the hosted connection dropped. Costs are wholesale energy values, not bills. Not run: AMD, Apple, or Intel GPUs, Windows, macOS, a loop crossing midnight, or a budget large enough for search to finish on its own. Rule 7 never fired in these runs (no candidate's first seed fell below the incumbent's worst), so it has run in tests only. On this small model, small batches made the T4 slower than the desktop CPU.
