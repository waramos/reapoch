# The first ten minutes

This path takes you from an install to a recorded, compared run and a dashboard, and then to your own script. It needs Python 3.11 or later and nothing else: no GPU, no download, no account. Run the steps in order. The output below is what a run on Linux printed; ids, times and the small differences in the last digits will be yours.

## 1. Install

Reapoch is not on a package index yet, so install it from a checkout of this repository, in its top directory:

```bash
pixi install                 # then put `pixi run` in front of every tt below
```

or, in a Python 3.11 or later environment of your own:

```bash
pip install -e ".[server]"   # the server extra is what `tt serve` needs
```

Check that the command is there:

```bash
tt
```

You should see the overview of the commands, starting with `tt records, compares and explains training runs, on this machine only.` and the group `Start here`. Everything below is also listed there.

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

That trained a tiny model, a logistic regression on generated points, written in plain Python (`src/training_tracker/demo.py`), in about two seconds. `tt` ran it as a supervised run in a project called `demo`: it watched the process, kept its output and recorded the result in plain files under `~/.training-tracker`. The last line names what to try next, with the run's id filled in.

## 3. List your runs

```bash
tt ls
```

```
ID                    NAME       PROJECT  STATE     BACKEND                      STEPS  METRIC                 ...
--------------------  ---------  -------  --------  ---------------------------  -----  ---------------------  ...
20261117-113431-ia98  demo-ia98  demo     finished  cpu (reported, not checked)  160    best val/accuracy=0.9  ...
```

The table is wider than most terminals and ends with the time and some flags; the part shown here is the part to read. There is one run, `finished`, with 160 steps. `cpu (reported, not checked)` under `BACKEND` is expected: the demo explicitly reports `cpu` with no device check, and `METRIC` shows the best value of its declared primary metric, `val/accuracy`.

## 4. Look at the run

```bash
tt show latest
```

`latest` means the newest run. An id, a unique start of one, or the run's name work as well. The output is long; its main parts, shortened:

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

Read it from the top. The `config` is what the script ran with, and `code` and `environment` are what it ran on, so that the run can be repeated. The training loss fell from about 1 to 0.18 and the validation accuracy rose from 0.68 to 0.9. The `step time` block says where each step went: here almost all of it was `compute`, because the demo has no data loading to wait for. A `peaks` block that follows lists the highest GPU and memory readings taken from outside the process; on a machine without a supported GPU it is shorter.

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

Each line is a step and a value: the demo checks the validation set after each of its 8 epochs, every 20 steps. `tt metrics latest` with no name gives the summary of all of them.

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

`lr=0.5` is a `key=value` override of the script's configuration, the same as `tt run -- python train.py lr=0.5` would give. Now compare the two runs by their ids, which `tt ls` shows:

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

The first lines name the best run on the shared primary metric (`val/accuracy`) and its margin, then say what differs between the runs: only the configuration. `cautions` follows the headline and change summary; what it prints depends on the recorded differences and state, and here it notes that each side is a single run (so a difference may be within seed noise). Next come the summary table (with `state`, `backend` as `cpu (reported, not checked)`, `time`, and GPU energy when measured) and `config differences` showing `lr`. Tables for `metrics (last value)`, `declared metrics (best value and step)` and step time follow.

## 7. See it in the dashboard

```bash
tt serve
```

```
[tt] dashboard at http://127.0.0.1:8765  (store: ~/.training-tracker)
```

Open that address in your browser. The dashboard reads the same files: the list of runs, each run's curves and step time, and a comparison view. It is served from your machine only. Stop it with Ctrl+C. (`tt serve` needs the server dependencies of step 1; if they are missing it says how to install them. `--no-browser` stops it opening a tab, and `--port` changes the port.)

## 8. Your own script

The demo is a template. This is the smallest script that records a run, taken from it:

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
    run.log({"val/loss": evaluate()})
run.finish()
```

`my_batches`, `train_step` and `evaluate` are yours. Save it as `train.py` and run it under supervision:

```bash
tt run -- python train.py lr=0.1
```

`tt run` prints the launching and finished lines (plus the `next:` hint on a terminal) when it ends, with the new run's id, so you can go straight to `tt show latest`. Without `tt`, `python train.py` records the run all the same, only without the supervision. [`demo.py`](../src/training_tracker/demo.py) is the same idea in full, with `declare_task`, a validation pass each epoch and an epoch-level stop check; [api.md](api.md) lists everything the SDK does. For PyTorch, with the backend check and the step-time breakdown on a GPU, see the example in the [README](../README.md#one-script-two-environments).

## Where next

- [Commands and features](commands.md): every command, `tt run --detach`, queues and sweeps, searches with cuts, remote runs.
- [The SDK and the local API](api.md): what a script can log and declare, and what the dashboard serves.
- [Environments](environments.md): run each training in the Python environment it needs.
- [Configuration](configuration.md): settings, per project and per machine.
- [Training library callbacks](integrations.md): Transformers and Lightning without changing their loops.
- [JSON output](json.md): `--json` for scripts and agents.
- [What has been tested](limits.md): what ran on real hardware and what ran against fakes.
- [Privacy](privacy.md): what is recorded and what is never sent anywhere.
