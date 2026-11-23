# An experiment loop inside an energy budget

`loop.py` searches the settings of a small model, one change at a time, and stops when a budget of energy or of money is used up. It drives Reapoch through its command line, as an agent would: it starts each training with `tt run`, reads the result with `tt show` and `tt compare`, and asks `tt energy` what the run used. It never reads the store's files.

`train.py` is the model: a small classifier on made-up data, so nothing is downloaded. Its default settings are poor on purpose (a low learning rate and a narrow model), so that the search has something to find. One training lasts about ten seconds on a desktop CPU.

It is an example to read and to copy. The model is a toy; the rules are the point.

## Run it

```sh
cd examples/experiment_loop
python loop.py --dry-run                           # the first proposals, and nothing started
python loop.py --budget-wh 4 --other-watts 65      # on a CPU
python loop.py --budget-wh 4 --backend cuda        # on a GPU with a power sensor
python loop.py --budget-cost 0.001                 # in money, once a price is set
```

Use the Python of an environment that has PyTorch and Reapoch in it (in this repository: `pixi run -e torch python loop.py ...`).

**On a CPU** there is no measured energy for the run itself, so the budget needs `--other-watts`: your own estimate of what the machine draws while training. Reapoch labels it as entered, not measured. **On a GPU** with a power sensor (NVIDIA, or AMD on Linux and Windows) the GPU's energy is measured, and `--other-watts` adds your estimate for the rest of the machine if you want it counted.

**In money**, the loop needs a price from the tool. Either set your own tariff, or name a published price that changes through the day, which Reapoch fetches once a day and applies interval by interval:

```sh
tt config set energy.price_per_kwh 0.30            # your tariff, with energy.currency
tt config set energy.price_source energinet:DK1    # or a daily price: see `tt price`
```

[docs/energy.md](../../docs/energy.md#a-live-price) lists the sources and says what kind of price each is. Three of the four are wholesale prices, which are not what a household pays.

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

After every run: what it used, and how much of the budget is spent. After every round: the candidate's mean and spread over its seeds against the incumbent's, and whether the change was kept. At the end: a table of the rounds, the settings that changed, the accuracy on the held-out test split with the first settings and the final ones, the totals, and why it stopped. The same goes to `loop-report.json` (`--report PATH`) as strict JSON with every run id, so each run can be opened in `tt show` or the dashboard. `--log DIR` has `tt log-entry` draft an experiment-log entry there for each change that was kept.

## The nine rules, and why

Each is a comment in `loop.py` where it is applied.

1. **Never decide on one seed.** The starting settings and every candidate are trained on the same seeds (`--seeds`, default 3). One run cannot tell a better setting from a lucky one.
2. **Decide on the best value of the declared validation metric**, as the tool reads it. Not the last value, which may be past the best; not the training loss, which rewards memorising; not the test split.
3. **One change at a time.** When two settings change together, nobody can say which one did it.
4. **Rates move by a factor.** The learning rate and weight decay go up or down threefold, the width twofold. Their effect is spread over orders of magnitude, and equal steps would crowd one end.
5. **No fixed range.** Each proposal is a neighbour of the current best, so when the best value is at the edge of what was tried, the next proposal lies beyond it. A combination is never trained twice.
6. **A change is kept only when it is clear of seed noise**: its mean must beat the incumbent's by more than twice the standard error of the difference. Otherwise it is discarded, and the report says by how much it missed.
7. **Screen before confirming.** A candidate's first seed is trained alone. If it is already below the incumbent's worst seed, the other seeds are not trained, and the energy is kept for a better candidate.
8. **The test split is used once, at the end.** The first settings and the final ones are each trained once more and scored on data that no decision looked at. Their energy is kept back from the start, so the budget covers them.
9. **Every run states its question and its prediction before it starts** (`tt run --question ... --predict ...`), and names the incumbent as its baseline. A prediction written afterwards is not one.

## What the budget counts

- Before each run, the loop checks that what has been spent, plus the most any one run has used so far, plus what is kept back for the final test, stays inside the budget. If not, it stops there and says which run it did not start. A run that uses more than any before it can take the total a little past the line.
- **Energy is what Reapoch measured**: the GPU's power sensor, read about every two seconds. The rest of the machine counts only as the constant you enter. The second or so before the first reading is not counted; the tool reports how much of each run was covered (about 85 per cent for a ten-second run).
- A training of a few seconds is too short to measure. The loop then stops and says so: give it more epochs.
- **Money is that energy at the price the tool reports**: your tariff, or the fetched price of each interval the run spanned. With a wholesale price the figure is the wholesale value of the energy, not a bill.
- Not counted: anything outside the runs (the loop itself, idle time between runs), cooling, and the power supply's losses.

## The same loop by hand

An agent, or you, can run the same steps without the script:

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

The script only adds the bookkeeping: which combinations were tried, the test of rule 6, and the budget.

## What has been run

Three times, on 2026-11-18, with a published day-ahead price for one Danish zone (`energinet:DK1`) as the price:

| Where | Budget | Trainings | Energy | Cost | Settings at the end | `test/accuracy`, first and final |
|---|---|---|---|---|---|---|
| Linux desktop CPU (8 cores), `--other-watts 65` | 4 Wh | 16, about 10 s each | 3.75 Wh, of which the 65 W is entered | 0.000795 EUR | lr 3e-05 to 0.00027 | 0.600 and 0.657 |
| Hosted Tesla T4, GPU energy measured by NVML | 6 Wh | 23, about 39 s each | 5.83 Wh | 0.001218 EUR | lr 3e-05 to 0.00243, width 16 to 32 | 0.600 and 0.725 |
| The same T4 | 0.0008 EUR | 14 | 3.61 Wh | 0.000759 EUR | lr 3e-05 to 0.00027 | 0.600 and 0.657 |

Each stopped because the budget would not cover another training, and each then ran the final test inside the budget. On the CPU a third step of the learning rate looked better by 0.008 and was discarded: it missed the seed-noise test by 0.0006.

The T4 rows were read from the loops' printed summaries; their full reports were lost when the connection to the hosted machine dropped. The costs are wholesale values of the energy, not bills. Not run: an AMD, Apple or Intel GPU, Windows or macOS, a loop across midnight, or a budget large enough for the search to end by itself. Rule 7 never fired in these runs (no candidate's first seed fell below the incumbent's worst), so it has run in the tests only. On this small model the T4 was slower than the desktop CPU, because the batches are small.
