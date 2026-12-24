# Searching for hyperparameters

`tt sweep` tries several settings of one training command. Without `--cuts` it queues one job for each, as described in [commands.md](commands.md#queue-jobs-and-sweeps). With `--cuts` it runs a **search**: every candidate trains to a cut, the best continue from their checkpoints to the next cut, and the winner is trained again on new seeds. This page is about the search.

It is successive halving on one machine, one run at a time, built on what the tracker already has: runs that stop at the end of an epoch and resume as one series, checkpoints, timings, and a record of every run. It does not claim to find better settings than Optuna or Ray Tune. What it adds is that the search says how far its own answers can be trusted: how noisy the metric is between seeds, how wide the gap was at each cut, and what a cut would have cost.

```bash
tt sweep noise --seeds 3 --metric val/dice -- python train.py           # 1. how much a seed alone does
tt sweep plan  --grid lr=3e-4,1e-3,3e-3,1e-2 --cuts 2,4 --metric val/dice --like RUN --within 1h   # 2. what fits
tt sweep --grid lr=3e-4,1e-3,3e-3,1e-2 --cuts 2,4 --metric val/dice --mode max \
         --noise NAME -- python train.py                                # 3. the search
tt sweep report NAME                                                    # 4. what it found
```

## What the script has to do

A candidate is stopped at a cut by giving its launch a budget in epochs. The run stops when the script tells it that the budget is reached, so the script has to say which epoch it has completed:

```python
for epoch in range(start_epoch, epochs):
    ...train, evaluate, save a checkpoint...
    if run.should_stop(at="epoch", epoch=epoch + 1):   # epochs completed, resumes included
        break
```

The [Trainer](commands.md#optional-let-the-trainer-own-the-loop) does this itself. The script must also resume from its last checkpoint, as for `tt resume`, save a checkpoint at the end of the epoch it stops at (a candidate that is kept goes on from there, and one saved earlier means repeated epochs), and log the metric the candidates are judged by once an epoch.

A script that calls `run.should_stop(at="epoch")` without the epoch cannot be stopped at a cut. The search notices on the first candidate, which runs to its end, and stops there with a message that says what to change. Nothing else is started.

## 1. Measure the noise first

Two runs that differ only in their seed do not score the same. Until that spread is known, a cut cannot be placed and a winner cannot be told from a lucky run.

```bash
tt sweep noise --seeds 3 --metric val/dice --difference 0.01 -- python train.py
tt sweep noise --of RUN RUN RUN --metric val/dice         # from runs that exist
tt sweep noise --same-group GROUP --metric val/dice
```

`--seeds N` trains the command N times with `seed=0` to `seed=N-1` added to it (`--seed-key` names another config key), one after another. The table gives, for each epoch, the mean of the metric, its **spread** (the standard deviation over the runs), and the difference between two single runs that stands clear of it: 2.8 times the spread, which two runs exceed by their seeds alone in about one case of five when the spread comes from three seeds, one of nine from five seeds and one of thirteen from ten (the spread is itself an estimate, so the fewer the seeds the more often). The command prints the figure for the seeds it was given.

`--difference D` adds the first epoch from which a difference of D stays clear of the spread to the end. A cut before that epoch compares candidates by their seeds. An epoch in the middle where the spread happens to be small does not count if a later one is noisy again.

On the nuclei U-Net of the example (8 epochs, a warm-up and cosine schedule, three seeds), measured from the runs in the store:

| Epoch | Mean Dice | Spread | A difference has to exceed |
|---|---|---|---|
| 1 | 0.344 | 0.225 | 0.64 |
| 2 | 0.775 | 0.032 | 0.089 |
| 3 | 0.751 | 0.126 | 0.36 |
| 4 | 0.876 | 0.0070 | 0.020 |
| 5 | 0.863 | 0.011 | 0.032 |
| 6 | 0.884 | 0.0011 | 0.0032 |
| 7 | 0.887 | 0.0019 | 0.0053 |
| 8 | 0.888 | 0.0012 | 0.0035 |

At epoch 1 the result is the seed: one setting scores 0.59, 0.29 and 0.15. A cut there would be a draw from a hat. A difference of 0.05 shows from epoch 4; one of 0.005 only at the last epoch.

Three runs measure a spread roughly. The output says so in numbers: with three runs the true spread is probably between 0.52 and 6.3 times the one given, and with five between 0.60 and 2.9. The result is kept under a name (`--as NAME`, else `noise-MMDD-HHMMSS`) for a search to be set against.

The noise is that of one configuration, the one that was trained. Another learning rate can be noisier. Measure it on the configuration the search starts from.

## 2. Plan

```bash
tt sweep plan --grid lr=3e-4,1e-3,3e-3,1e-2 --cuts 2,4 --keep 2,1 --confirm-seeds 1 \
              --metric val/dice --like RUN --within 30m
```

`tt sweep plan` takes the options of the search and runs nothing. It needs one finished run of the same script to take the pace from (`--like RUN`, or the first run of `--noise NAME`): the seconds an epoch took with its evaluation and checkpoint (the median gap between two logged values of the metric), and what the first epoch took beyond that, which every stage pays again when it starts or resumes. `--epochs N` gives the full length of a training when it differs from that run's.

```
4 candidates, cut at epochs 2 and 4 of 6, keeping 2, then 1
STAGE                        RUNS  EPOCHS EACH  TIME
to epoch 2                   4     2            8m08s
to epoch 4                   2     2            4m04s
to the end (epoch 6)         1     2            2m02s
the best again on new seeds  1     6            6m04s
In all: 20 epochs, the work of 3.3 full trainings, about 20m18s. Without cuts, the same
candidates and repeats would be 5 full trainings, about 30m18s.
Disk: about 88 MB of checkpoints for 5 runs ...
That fits in 30m00s.
```

When it does not fit, the plan says how many candidates would. The disk figure is the size of one checkpoint times what a run keeps times the runs: a candidate that was cut keeps its checkpoints until `tt gc` or `tt rm` removes them.

## 3. Search

| Option | Meaning |
|---|---|
| `--grid KEY=V1,V2` | Values to try, every combination; `--random N` samples N of them |
| `--space KEY=KIND:...` | A range to draw from: `float:LOW:HIGH`, `log:LOW:HIGH` (uniform in the logarithm, for rates), `int:LOW:HIGH`, `choice:A,B`. LOW and HIGH are finite numbers, LOW below HIGH (and above 0 for `log`), and HIGH - LOW is a finite number too. With `--random N`, or `--sampler optuna` |
| `--cuts E1,E2` | The epochs at which candidates are compared. This is what makes the sweep a search |
| `--keep K1,K2` | How many continue after each cut. Default: the best third each time, rounded up |
| `--cut-window N` | Rank a cut on the mean of each candidate's last N values; default 3. `1` ranks on the epoch of the cut alone |
| `--metric`, `--mode` | What candidates are judged by, and whether larger (`max`) or smaller (`min`) is better. Default: the project's `[checkpoints] best_metric` and `mode`. A metric named here needs its `--mode` too: the project's direction is for the project's metric, and a Dice ranked like a loss would keep the worst candidates |
| `--confirm-seeds N` | Train the best candidate again from the start on N new seeds. Default 2; 0 for none |
| `--audit N` | Also train on, to the end, the N best candidates that the first cut dropped |
| `--within TIME` | Stop when this much time is spent: `3h`, `90m`, `1h30m` |
| `--noise NAME` | A noise measurement to set the gaps at the cuts against |
| `--group NAME` | The search's name. Default `sweep-MMDD-HHMMSS` |

The search runs in the foreground and holds the queue worker's lock, so `tt queue run` and a second search wait: one training at a time on the machine. Every candidate is an ordinary run in a group named after the search, tagged `sweep`, and can be compared, analysed and exported like any other. A candidate that is kept continues in the same run, so its curves are one series. A candidate that fails is recorded as failed and the others go on.

The candidates of one search all run the script's own seed unless they set another, so they are compared on the same seed. The confirmation uses the seeds that follow the one the winner's run recorded.

**Time.** With `--within`, the run that is training when the time is spent is asked to stop at the end of its epoch, where it has a checkpoint, and the search pauses in the state `out_of_time`. `tt sweep continue NAME [--within TIME]` goes on with it: the interrupted candidate resumes to its cut. Ctrl+C pauses a search too, in the state `stopped`: the run that is training stops at its next step, as under `tt run`, and repeats its unfinished epoch when the search goes on. The exit code is 0 when the search is done, 2 when it paused, 1 when it could not go on.

**The schedule matters more than the method.** A learning-rate schedule tied to the full length of training (cosine, one-cycle) is still near its peak at an early cut: the candidates are ranked before they are annealed. And a cut inside the warm-up ranks them by their seeds. The search reads the learning rate each candidate logged (`lr`, or a metric whose name ends in `/lr`) and says, while it runs, when the rate was still rising at the first cut. The cure is a schedule that can be cut anywhere: a constant rate with a short cooldown at the end performs like cosine (arXiv:2405.18392). `training_tracker.torch.data.constant_with_cooldown(optimizer, epochs)` is one for the Trainer, and the nuclei example has `schedule=constant_cooldown`. With it, the first epochs of a long run are exactly what a short run would have done: a test trains the example to epoch 2 under a budget and gets the losses of a full run's first two epochs.

## 4. Report

`tt sweep report NAME` (and the end of every search) prints a table of the candidates with their value and place at each cut, and then, in sentences:

- **Each cut's margin**: how far the last candidate kept led the first one cut. With `--noise`, the margin is set against the spread at that epoch: clear of the noise, or inside it, in which case which of the two was kept is partly luck.
- **What the first cut would have cost** had it kept one candidate: among the candidates trained to the end, whether the best at the cut was the best at the end, and by how much it fell short if not.
- **The audit**, with `--audit N`: where a candidate that was cut and trained on anyway finished. This is the only direct evidence about what the cuts dropped. When the audited candidate ends best, the report says that the cut dropped the candidate that ends best.
- **The winner**: its score, and its mean and spread over the confirmation seeds beside the runner-up's score. With `--confirm-seeds 0` it says that one seed cannot be told from a lucky run.
- **A cut inside the warm-up**, when the learning rate was still rising there for half the candidates or more.

`--json` gives the record and the same findings as numbers. `tt sweep ls` lists the searches and noise measurements in the store.

What the report cannot say: how the cut candidates would have ended, unless they were audited; and whether the winner is the best setting, since the same validation data chose it and scores it.

## Letting Optuna propose

```bash
tt sweep --space lr=log:1e-4:1e-2 --space wd=log:1e-6:1e-2 --sampler optuna --trials 12 --batch 4 \
         --cuts 2,4 --metric val/dice --mode max -- python train.py
```

Optuna proposes, the tracker trains, cuts and records. The candidates come in batches: the first is drawn at random, each batch goes through the cuts, and the next is proposed from everything found so far. The best of all batches is confirmed at the end. Optuna's own pruners are not used, so there is one rule for stopping a candidate. Nothing of Optuna's is stored: for each batch a study is rebuilt from the search's record, a finished candidate as a completed trial, a cut one as a pruned trial with its value at its last cut, a failed one as a failed trial.

Optuna is not a dependency. It has to be importable by the Python that runs `tt` (not by the training environment): `python -m pip install optuna` with that Python. Without `--sampler`, a `--space` is sampled at random with `--random N`, which needs nothing.

Optuna's sampler (TPE) improves on random sampling once it has a few dozen trials. With twelve it is mostly random.

## Cheaper epochs: a share of the data

To compare candidates before one full pass over the data, make the epochs shorter instead of training on less data:

```python
from training_tracker.torch.data import ShareSampler

sampler = ShareSampler(dataset, share=0.25, seed=cfg.seed)
loader = DataLoader(dataset, batch_size=32, sampler=sampler)
```

Each epoch then trains on a fresh random quarter of the data. The model still learns from all of it, so this is a shorter epoch and nothing else, and four of them cost one pass. The draw depends on the seed and the epoch alone: every candidate sees the same images in the same order, and a resumed run goes on with the sequence (the Trainer tells the sampler the epoch; a loop of its own calls `sampler.set_epoch(epoch)`). The share is written into the run. The nuclei example takes `data_share=0.25`. Ask for as many more epochs as the share is smaller: 32 epochs of a quarter for 8 passes.

A **fixed** subset is a different thing: a model tuned on a tenth of the data is tuned for a smaller dataset. The best weight decay falls as the dataset grows (arXiv:2405.13698), and so do warm-up and schedule lengths counted in epochs. `training_tracker.torch.data.stratified_subset(labels, share, seed)` picks one with each label in proportion, for quick checks, and records it. Either way the run's record says what part of the data it trained on (`Run.data_selection`), and `tt compare --same data` no longer takes a run on a tenth of a dataset for a run on all of it.

## One search, read honestly

The nuclei U-Net of the example on a CPU: 6 epochs, `schedule=constant_cooldown`, four learning rates, cuts at epochs 2 and 4. The noise of the starting configuration (three seeds) came first:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Mean Dice | 0.328 | 0.806 | 0.823 | 0.865 | 0.810 | 0.882 |
| Spread | 0.321 | 0.037 | 0.041 | 0.016 | 0.109 | 0.0011 |

```
#  CHANGES  EPOCH 2 (PLACE)    EPOCH 4 (PLACE)    END      RUN
1  lr=3e-4  0.71085 (4, cut)   -                  -        ...
2  lr=1e-3  0.76379 (3, cut)   -                  -        ...
3  lr=3e-3  0.77725 (1, kept)  0.84986 (1, kept)  0.88272  ...
4  lr=1e-2  0.76683 (2, kept)  0.84131 (2, cut)   -        ...
  candidate 3 with seed=1: 0.88507

At epoch 2 the cut kept 2 of 4; the last one kept led the first one cut by 0.003047, against a
seed spread of 0.03687: inside the noise, so which of the two was kept is partly luck.
At epoch 4 the cut kept 1 of 2; the last one kept led the first one cut by 0.008547, against a
seed spread of 0.01557: inside the noise, so which of the two was kept is partly luck.
The best candidate (3) scored 0.8827; with 1 more seed(s) its mean is 0.8839 with a spread of 0.001663.
```

The search did 20 epochs of training in 20m54s where the plan had said 21m06s, against 30 epochs for the four candidates and the repeat in full. And its report says not to make much of the winner: both cuts were decided inside the noise. The noise runs happen to show what the report cannot: `lr=1e-3`, cut at epoch 2, had finished at 0.8813, 0.8835 and 0.8825 on three seeds, which is the winner's 0.8827 and 0.8851 to within what two seeds differ by. A search with cuts saves time. Whether its answer means anything is what the noise table and the margins are for.

## What is recorded

A search is one JSON file in `sweeps/` in the store, written after every run: its candidates with their settings, runs, value and place at each cut and at the end, the confirmation runs, the time spent, and the notes it printed. While a search can still go on, the file holds the command as it will be run, as a waiting job's file does. When it is over the command is stored with credential values replaced and the working directory is dropped. A noise measurement is a file in the same folder. Each run records the epochs it completed in `status.json`, and a `budget_reached` event where it stopped at a cut.

The record stays in this store. `tt export` and `tt pull` carry a search's runs like any others, not the record of the search. The dashboard shows the candidates as the runs of one group; it has no page for a search, so the plan and the report are in the terminal and in `--json`.

## What has been tested

See [limits.md](limits.md) for the full statement. In short: the arithmetic is unit-tested; the search is tested end to end by starting real processes of a small script (cuts, resumes, failures, the time allowance, the audit, Optuna through a stand-in); the Trainer and the nuclei example are tested under a budget on the CPU; and one real search of the nuclei U-Net ran on a CPU. The GPU search described below ran on a hosted GPU; Windows searches have run only in automated tests.

`--cut-window N` ranks each cut by the mean of the last N recorded metric values up to that cut (fewer if unavailable); N must be at least 1 and defaults to 3: one epoch's validation score moves more than candidates differ, and the comparison below found a single epoch never the better rule. `--cut-window 1` ranks on the epoch of the cut alone, as a search recorded before the window existed did. The plan accepts and shows it without changing the forecast. With noise, the spread is computed over each seed's mean over the same window, rather than averaging epoch spreads. The report names that choice. A gap described as “clear of seed noise at this epoch” says nothing about whether the order holds at the end; noise was measured at one configuration. The report identifies the first cut as the audit's scope and says when nothing dropped at a cut was trained on.

The plan accepts `--audit N` and counts the remaining epochs of up to N candidates dropped at the first cut. It names the pace run and its settings for keys the candidates vary; changing model or data size can change the pace. It does not combine timings from different configurations. In `tt ls`, TRAINED excludes waiting between complete recorded training stretches; JSON `duration_s` remains wall-clock time, and incomplete event histories fall back to that figure.

On 2026-11-18 a search ran on a cloud GPU: eight candidates (four learning rates by two widths of the nuclei U-Net), 24 epochs, cuts after epochs 6 and 12, with seed noise measured first from five seeds at one configuration. The second cut, which the report called clear (its gap was 102 % of the smallest gap that seed noise could not explain), dropped the candidate that ended best. The plan had forecast 8m46s from the pace of a narrow model; the wide models ran at about half that speed and the search took 19m16s.

To find out how a cut should rank, all eight candidates were then trained to the end for six seeds, and each rule was worked out afterwards from the complete curves (regret is the final Dice of the grid's best minus that of the candidate chosen):

| Ranking at a cut | Cuts 6 and 12: best found, mean regret | Cuts 4 and 8 | One cut at 8 |
|---|---|---|---|
| the value at the cut (`--cut-window 1`) | 1 of 6, 0.0014 | 3 of 6, 0.0008 | 3 of 6, 0.0008 |
| mean of the last 2 | 2 of 6, 0.0012 | 5 of 6, 0.0004 | 4 of 6, 0.0007 |
| mean of the last 3 (the default) | 3 of 6, 0.0009 | 4 of 6, 0.0007 | 4 of 6, 0.0007 |
| mean of the last 5 | 3 of 6, 0.0009 | 2 of 6, 0.0014 | 5 of 6, 0.0003 |
| best value so far (not an option of the tool) | 4 of 6, 0.0004 | 5 of 6, 0.0004 | 4 of 6, 0.0005 |

A random pick of the eight gives up 0.0041, and one run's final value moves by about 0.0016 from seed to seed. So every rule is far better than chance, every difference between rules is smaller than the seed-to-seed spread, and six seeds show only weakly (1.5 to 2 standard errors) that a window of 2 or 3 beats a single epoch. A window of 5 was the worst rule when the cuts came early. One model, one data set, one grid.

### Energy in the report

Each candidate has GPU energy summed over its recorded training stretches, or `not measured`. The report names the sensors and shows how many candidates the total covers. Search training, audit continuations and confirmation seeds are shown separately; reusable noise measurement energy is shown beside them and excluded from the total. The total counts each candidate run once. Missing power samples contribute no measured energy, so partial coverage is not a forecast of the missing runs.

Audit energy is separated using complete stretch events after the dropped epoch's metric timestamp. With missing events or metric timestamps, its split is unavailable; the candidate's measured energy remains in training and the total. The report works directly from local files, including old search records. `[energy]` settings apply to total electricity cost and carbon as for `tt energy`, including entered rest-of-machine watts. GPU energy excludes the CPU, cooling, power losses and telemetry gaps, and may include unrelated GPU work.

Cuts saved is an **estimate from each candidate's pace before the cut**: its measured GPU energy divided by completed epochs, multiplied by configured full epochs minus completed epochs. Only candidates actually dropped with known counts and measured energy contribute; audited epochs already trained are not counted as saved. Changed power or epoch duration later in training can make this estimate wrong. These additions were checked with artificial samples and fake probes only.
