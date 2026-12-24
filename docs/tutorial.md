# The first ten minutes

Walk from install to a recorded run, comparison, dashboard, and your own script. Needs Python 3.11 or later only: no GPU, download, or account. Run the steps in order. Outputs below are from Linux; ids, times, and trailing digits will vary.

## 1. Install

Reapoch is not on a package index yet, so install from a checkout in its top directory:

```bash
pixi install                 # then put `pixi run` in front of every tt below
```

or in your own Python 3.11 or later environment:

```bash
pip install -e ".[server]"   # the server extra is what `tt serve` needs
```

Verify the command:

```bash
tt
```

This prints the command overview starting with `tt records, compares and explains training runs, on this machine only.` and `Start here`. Everything below is listed there.

## 2. Run the demo

```bash
tt demo
```

```
[tt] launching in the current environment
[tt] run 20261117-113431-ia98 finished (exit code 0)
  val/accuracy: best 0.9 at step 159, last 0.9
  next: tt show 20261117-113431-ia98, tt metrics 20261117-113431-ia98, tt serve
```

That trained a plain-Python logistic regression on generated points (`src/training_tracker/demo.py`) in about two seconds inside project `demo`. `tt` supervised the process, kept its output, recorded the result in plain files under `~/.training-tracker`, and suggested next commands with the run id.

## 3. List your runs

```bash
tt ls
```

```
ID                    NAME       PROJECT  STATE     BACKEND                      STEP  METRIC                 ...
--------------------  ---------  -------  --------  ---------------------------  ----  ---------------------  ...
20261117-113431-ia98  demo-ia98  demo     finished  cpu (reported, not checked)  159   best val/accuracy=0.9  ...
```

The full table is wider than most terminals and ends with the training time and some flags; the leading columns shown here are the part to read. `STEP` is the last step the run logged: the demo numbers its 160 steps from 0. `BACKEND` says `cpu (reported, not checked)`, as expected, because the demo explicitly reports `cpu` without a device check, and `METRIC` shows the best value of its declared primary metric, `val/accuracy`.

## 4. Look at the run

```bash
tt show latest
```

`latest` picks the newest run; an id, unique prefix, or run name also works. Main parts of the output (shortened):

```
20261117-113431-ia98  demo-ia98  [finished]
  project      demo
  started      2026-11-17 11:34   ran 1s
  directory    ~/.training-tracker/runs/20261117-113431-ia98
  result       val/accuracy: best 0.9 at step 159, last 0.9

backend
  status       cpu (reported, not checked)
  backend      cpu (requested nothing, selected by script)
  framework    python

provenance
  code         155786530131 +uncommitted changes
  environment  pixi:default python 3.14.10 [aeb2e9ac7e14]
  hardware     (your processor or graphics card, and its driver)

config
  lr = 0.05
  epochs = 8
  batch_size = 20
  seed = 0

metrics
  metric        points  first    last     min            max
  ------------  ------  -------  -------  -------------  -----------
  train/loss    160     0.999    0.17589  0.052898 @132  1.0995 @3
  val/loss      8       0.68485  0.28447  0.28447 @159   0.68485 @19
  val/accuracy  8       0.68     0.9      0.68 @19       0.9 @159

step time (mean of 3 profiled steps)
  data            0.00 ms    0.0%
  compute        10.08 ms   99.0%
  other           0.10 ms    0.9%
  total          10.18 ms   (not synchronised: no backend registered)
```

From the top: `config`, `code`, and `environment` record how to repeat the run. Training loss fell from about 1 to 0.18 and validation accuracy rose from 0.68 to 0.9. `step time` breaks down each step (mostly `compute`, with no data loading). A `peaks` block follows with GPU and memory maxima read from outside the process (shorter without a supported GPU).

## 5. Read one metric

```bash
tt metrics latest val/accuracy
```

```
val/accuracy: 8 of 8 points (8 in run)
  19  0.68
  39  0.76
  59  0.805
  79  0.84
  99  0.855
  119  0.875
  139  0.89
  159  0.9
```

Each line is a step and value: the demo evaluates after each of its 8 epochs (every 20 steps). `tt metrics latest` alone summarises all metrics.

## 6. Run it again with another setting, and compare

```bash
tt demo lr=0.5
```

```
[tt] launching in the current environment
[tt] run 20261117-113436-ewug finished (exit code 0)
  val/accuracy: best 0.915 at step 19, last 0.905
  next: tt show 20261117-113436-ewug, tt metrics 20261117-113436-ewug, tt serve
```

`lr=0.5` overrides the script's configuration, just like `tt run -- python train.py lr=0.5`. Compare both runs by their ids from `tt ls`:

```bash
tt compare 20261117-113436-ewug 20261117-113431-ia98
```

```
best val/accuracy (max): 20261117-113436-ewug at 0.915 (margin 0.015 ahead of 20261117-113431-ia98)
what differs: config

cautions
  20261117-113436-ewug, 20261117-113431-ia98 (seeds): Each side is a single run; a difference between them may be within seed noise, and `tt sweep noise` measures it.

         3436-ewug                    3431-ia98
-------  ---------------------------  ---------------------------
state    finished                     finished
backend  cpu (reported, not checked)  cpu (reported, not checked)
time     1s                           1s
...

config differences
key  3436-ewug  3431-ia98
---  ---------  ---------
lr   0.5        0.05
```

The header names the best run on the shared primary metric (`val/accuracy`), its margin, and what differs (only `config`). `cautions` depends on recorded differences and state; here it notes that each side is a single run (so a difference may be within seed noise). Summary (`state`, `backend` as `cpu (reported, not checked)`, `time`, and GPU energy when measured) and `config differences` (`lr`) follow, then `metrics (last value)`, `declared metrics (best value and step)`, and step time.

## 7. See it in the dashboard

```bash
tt serve
```

```
[tt] dashboard at http://127.0.0.1:8765  (store: ~/.training-tracker)
```

Open that URL in a browser to view the run list, curves, step time, and comparison view from the same local files. It is served from your machine only. Stop with Ctrl+C. (`tt serve` needs the `server` extra from step 1 and says how to install it if missing; `--no-browser` skips opening a tab, and `--port` changes the port.)

## 8. Your own script

The minimal tracked script, adapted from the demo:

```python
import training_tracker as tt

run = tt.init(project="mine", config={"lr": 0.05, "epochs": 8})
cfg = run.config  # key=value words on the command line override the defaults

run.declare_metric("val/loss", "min", split="val", primary=True)  # which direction is better

for epoch in range(1, cfg.epochs + 1):
    for batch in run.timed(my_batches()):  # times the wait for each batch
        with run.phase("compute"):  # times this part of the step
            loss = train_step(batch)
        run.log({"train/loss": loss})  # one point per call
        if run.should_stop():  # true after `tt stop`
            break
    if run.should_stop():  # `break` above left the inner loop only
        break
    run.log({"val/loss": evaluate()})
run.finish()
```

Provide `my_batches`, `train_step`, and `evaluate`, save as `train.py`, and run under supervision:

```bash
tt run -- python train.py lr=0.1
```

`tt run` prints the launch and finish lines (plus `next:` on a terminal) with the new run id for `tt show latest`. Running `python train.py` directly still records the run, without supervision. See [`demo.py`](../src/training_tracker/demo.py) for `declare_task`, epoch validation, and epoch-level stop checks, [api.md](api.md) for the full SDK, and the [README](../README.md#one-script-two-environments) for a PyTorch example with the backend check and GPU step-time breakdown.

## Where next

- [Commands and features](commands.md): CLI commands, `tt run --detach`, queues, sweeps, staged search, remote runs.
- [The SDK and the local API](api.md): script logging, declarations, and dashboard API.
- [Environments](environments.md): per-training Python environments.
- [Configuration](configuration.md): per-project and per-machine settings.
- [Training library callbacks](integrations.md): Transformers and Lightning callbacks, without changing their loops.
- [JSON output](json.md): `--json` for scripts and agents.
- [What has been tested](limits.md): what ran on real hardware and what ran against fakes.
- [Privacy](privacy.md): what is recorded and what is never sent.
