# What to check by hand on Windows

CI runs the test suites on `windows-latest` for every pull request into `main`, and when started by hand. That shows the code runs on Windows against temporary directories and fakes. It does not show how the commands behave on a desktop, where a console sends Ctrl+C, the dashboard holds files open and a real CPU and GPU sit underneath.

This page lists what has changed since Reapoch was last used by hand on a Windows machine, and how to check each item. It covers the review fixes of 2026-11-16 and the trash (`tt rm`, `tt restore`). When an item has been checked, write the result into [limits.md](limits.md) and take the item off this page.

## Before you start

- Nothing here needs a GPU, except the last section before the closing one. That section needs the owner's go-ahead in the session that runs it (rule 2 of [AGENTS.md](../AGENTS.md)).
- Use a store of its own, so that no real run is touched. In PowerShell: `$env:TT_HOME = "$env:TEMP\tt-windows-check"`.
- Several checks use this script. Save it as `slow.py`. It needs no PyTorch.

```python
import time

import training_tracker as tt

run = tt.init(project="windows-check", config={"steps": 600})
for step in range(600):
    run.log({"loss": 1 / (step + 1)}, step=step)
    if run.should_stop():
        break
    time.sleep(0.5)
run.finish()
```

## 1. The suites, on this machine

```
pixi run --frozen check
pixi run --frozen -e torch test-torch
pixi run --frozen -e py311 test-sdk
```

All three should pass. CI passes them on GitHub's Windows runners; this is the first run on a desktop since the review fixes.

One thing to watch. On some of GitHub's Windows runners, PyTorch's bfloat16 mixed-precision path on the CPU ends the interpreter with an illegal instruction (`0xc000001d`). The test that ran it in the test process was narrowed. If `test-torch` dies here without a failure report, that is the same crash on this CPU: note the CPU model and the PyTorch version.

## 2. The capability probe when a check crashes

```
tt doctor --smoke --backend cpu
```

`tt` runs the capability checks in a child process, so a check that ends the child should be reported as a failed check and `tt` itself should finish. Expected: the command ends with a result line for `cpu`. A crash of `tt` itself, or a hang, is a bug.

## 3. Stopping a run from the console

Changed: the code that stops a run and its child processes was rewritten. On Windows the signals are different from Linux (there is no SIGTERM or SIGHUP), so this path has its own branch.

```
tt run --backend cpu -- python slow.py
```

- **One Ctrl+C.** Expected: `[tt] stop requested; waiting for the run to finish its step`, then the run ends within a second or two. `tt ls` shows it as `stopped`, and `tt show latest` lists a `stop_signal` event.
- **Two Ctrl+C, the second at once.** Expected: the run ends immediately and is recorded as ended, not left as `running`.
- **No process is left behind.** After each, `Get-Process python -ErrorAction SilentlyContinue` should show no `python` that belongs to the run.
- **From another console.** Start the run again and, from a second console with the same `TT_HOME`, run `tt stop latest`. Expected: `stopped`, as above.

## 4. Commands the tool starts itself

Changed: the smoke test and the analyses now use the interpreter that runs `tt` when it has PyTorch, and `python` from PATH otherwise. Before, they always asked for `python`.

- In the training environment: `tt doctor --smoke --backend cpu` should run with that environment's interpreter.
- Changed too: variables that point into `tt`'s own environment are removed from a run's environment only when `tt` runs in a venv, conda or pixi environment. Check that a run started with `tt run -- python -c "import sys; print(sys.executable)"` prints the interpreter you expect, once from the pixi environment and once with `-e` naming another environment.

## 5. Moving runs while something has them open

This is the part CI cannot reach. Windows refuses to rename a directory while any program has a file in it open, and every move below is a rename of the run's directory.

Make two short runs first (`tt run --backend cpu -- python slow.py`, stopped after a few seconds each), then:

1. **With nothing else open.**
   - `tt rm latest`, then `tt restore`: the run is listed with `removed with tt rm` and `30 days`.
   - `tt restore <name>`: expected `restored ... its record is as it was when it went there`, and `tt ls` shows the run again.
   - `tt show <run>` lists a `restored` event.
2. **With the dashboard open.** Start `tt serve` in a second console and open the run's page in a browser. Then `tt rm <run>`.
   - Either it moves, or it fails with `was not moved` and the hint that a program has one of its files open. Both are acceptable. A traceback, or a run that is half moved (present in both `runs` and `trash`, or in neither), is a bug.
   - Do the same for `tt restore <name>`.
3. **A forced import over a run.** `tt export <run>`, then `tt import <bundle> --force`. Expected: `imported ...` and `the copy ... is in the trash as ...`. Then `tt compare <run> trash:<name>` shows the two side by side, and `tt restore <name> --force` swaps them back.
4. **The lock.** In one console run a forced import of a large bundle, or `tt gc --apply` on a store with a large run in the trash, and during it `tt rm` another run from a second console. Expected: the second waits, or after ten seconds says another command is moving runs. It must not fail in any other way. The lock is `msvcrt.locking` on `journal.lock`; before this check it has run in the automated tests only.
5. **A killed command leaves no lock.** End a `tt` command from Task Manager during a move if you can catch one, then run `tt rm` or `tt restore`: it must not wait.
6. **The journal.** Open `journal.jsonl` in the store: one JSON object on each line, lines ending in `\n` and not `\r\n`.

## 6. Smaller things from the review

- **Queue with host details off.** With `capture.host_details = false` in the settings, `tt queue add --backend cpu -- python slow.py` and `tt queue run`: the job should end `done`. It failed with `KeyError: 'cwd'` before the fix.
- **A second worker.** While `tt queue run` is busy, a second `tt queue run` in another console should refuse to start.
- **`tt pull` from Windows.** If a remote is to hand: `tt pull <remote>` twice. The second pull should copy only what is new. The test for this failed on Windows because the test wrote `\r\n`; the command itself has not run from a Windows machine against a real host.
- **Stopping the dashboard.** With the dashboard open in a browser tab, press Ctrl+C in the console that runs `tt serve`. Expected: it ends within about three seconds. Before the fix it waited for the tab to close.
- **`tt home --path`.** Expected: the full path of the store with backslashes, and nothing else on the line.
- **The hardware fingerprint.** `tt doctor` before and after updating: the fingerprint should not have changed. The change to it (the NVIDIA driver's version in place of the kernel release) is for Linux only.
- **Checkpoint retention.** In a project with `[checkpoints] keep_last = 1` and `keep_every = 3` in `tt.toml`, train any script that saves a checkpoint each epoch for 7 epochs on the CPU. Expected: `tt show <run>` lists the checkpoints of epochs 3, 6 and 7, and the others are gone from the run's `checkpoints` folder. Deleting a file another program holds open fails on Windows, so do it once with the dashboard open on the run.
- **`tt storage`.** `tt storage <run>` and `tt storage <run> --saves 100 --keep-every 10`: the parts should add up to the folder's size in Explorer (which counts in powers of 1024, where the command counts in powers of 1000), and the forecast should keep 13 or 14 checkpoints.
- **The activation recorder.** Run the PyTorch suite (`pixi run --frozen -e torch test-torch`): `tests/test_analysis_m_phate.py` replaces a recorded file with a later one for the same step, which on Windows fails if anything holds the file open. Then `tt analyze <run> --what m_phate` on a run that recorded activations, if one is to hand.

## 7. A search with cuts

`tt sweep --cuts` stops each candidate at the end of an epoch and resumes it later, so it leans on what sections 3 and 4 check, many times over, and adds a timer and a lock of its own. Save this as `search.py`; it needs no PyTorch.

```python
import pickle
import time

import training_tracker as tt

run = tt.init(project="windows-check", config={"lr": 0.1, "seed": 0, "epochs": 6})
cfg = run.config
start = 0
if run.resumed and run.checkpoints.latest() is not None:
    with open(run.checkpoints.latest(), "rb") as handle:
        start = pickle.load(handle)["epoch"]
run.record_seed(int(cfg.seed), ["python"])
for epoch in range(start, int(cfg.epochs)):
    done = epoch + 1
    time.sleep(2)
    score = (1 - abs(float(cfg.lr) - 0.3)) * (1 - 0.5**done) + 0.001 * int(cfg.seed)
    run.log({"val/score": score}, step=done * 10)
    run.checkpoints.save({"epoch": done}, done * 10, metrics={"val/score": score})
    if run.should_stop(at="epoch", epoch=done):
        break
run.finish()
```

1. **A whole search.** `tt sweep --grid lr=0.1,0.2,0.3,0.4 --cuts 2,4 --metric val/score --mode max --confirm-seeds 1 --group w1 -- python search.py`. Expected: exit code 0; the table shows candidate 3 (`lr=0.3`) kept at both cuts and finished, candidates 1 and 4 cut at epoch 2 and candidate 2 at epoch 4; `tt ls` shows five runs in the group `w1`, the cut ones `stopped`. Each resume starts the script again in the same run: a failure here is most likely the old checkpoint file still being open, or the working directory.
2. **The time allowance.** The same with `--group w2 --within 5s`. Expected: exit code 2, the state `out_of_time`, and the first candidate stopped before epoch 2. Then `tt sweep continue w2` finishes it with exit code 0. This is the timer writing a stop request into a run another process has open.
3. **Ctrl+C.** Start it again with `--group w3` and press Ctrl+C once while a candidate trains. Expected: that run stops at the end of its epoch, the search ends in the state `stopped` with exit code 2 and no traceback, and `tt sweep continue w3` goes on. Compare with section 3: one Ctrl+C in a console reaches the whole process group on Windows.
4. **One training at a time.** While a search runs, `tt queue run` in a second console should refuse with `a queue worker is already running`, and so should a second search.
5. **The record.** Open `sweeps\w1.json` in the store: lines end in `\n`, there is no `cwd` key, and the command holds no local path beyond the script's own name as it was typed.
6. **Noise.** `tt sweep noise --seeds 3 --metric val/score --as n1 -- python search.py`: three runs, and a spread of 0.001 at every epoch.

## 8. Read commands, energy and XPU planning

1. **Metric histories (`tt metrics`).** On a finished run from section 7 (`w1`), run `tt metrics <run>`, `tt metrics <run> val/score --tail 3`, and `tt metrics <run> --json`. Expected: summary table, bounded points, and valid UTF-8 JSON on stdout.
2. **Captured output (`tt logs`).** On a run started with `tt run`, run `tt logs <run>`. On a failing script, run `tt logs <run> --traceback` and check that the innermost user frame names the Windows script path. While `slow.py` is running in another console, run `tt logs <run> --follow`: expected is live lines as they arrive, exiting with the wait code (`0` on finish, `6` on stop, `5` on failure).
3. **Waiting (`tt wait`).** Start `slow.py` in one console and run `tt wait <run> --timeout 3` in a second console (expected exit code `7`), then stop `slow.py` while `tt wait <run>` is waiting (expected exit code `6`).
4. **Active work (`tt status`).** While `slow.py` is running (and with a queued job if any), run `tt status` and `tt status --json`. Expected: the active run with elapsed time, `pid`, `alive`, and queue worker/waiting status.
5. **Energy (`tt energy`).** On a finished run without `gpu/power_w`, run `tt energy <run>`: expected `not measured` rather than zero. On a recorded run with `gpu/power_w` telemetry, run `tt energy <run> --other-watts 120 --price 0.25 --currency GBP --country GBR` and `--json`.
6. **Intel XPU plan (`tt env create --torch xpu`).** Run `tt env create intel --tool uv --python 3.12 --torch xpu --dry-run`. Check that the plan it prints is right; do not install it unless the machine has an Intel GPU.

## 9. On the GPU, only when asked

These start work on the GPU. Do not run them unless the owner asked for it in the same session.

- **AMD's stable ROCm build and batch normalisation.** On Linux, an environment made from AMD's stable channel for gfx1010 (`torch 2.14.0+rocm10.1.0`) cannot run batch normalisation on images of 64 by 64 pixels or more on a Radeon RX 5700 XT: the GPU library fails to compile that kernel (`miopenStatusUnknownError`). The smoke test now trains a small convolutional model and fails there. Windows installs the same release. In the environment `tt env create --torch rocm` made on Windows, run `tt doctor --smoke --backend rocm` and note whether `convnet_parity` passes. On Linux the command now takes the nightly channel for this series by itself; on Windows it still takes the stable one. If the check fails on Windows, the nightly channel (`--index-url https://nightly.repo.amd.com/rocm/whl-next/`) is the one to try, the entry for gfx1010 in `envs/gpu_targets.py` should cover Windows too, and [limits.md](limits.md) and [environments.md](environments.md#rocm-on-windows) need the result.

- `tt doctor --smoke` on the backend this machine uses (`directml`, or `rocm` in the environment made for it): should pass as it did before the review.
- A short training run on that backend, stopped with one Ctrl+C: the stop should behave as in section 3, with the GPU's process gone afterwards.
- The time limit of the smoke test (`--smoke-timeout`) now stops the whole process tree. It can only be seen when a backend hangs, so it stays unchecked unless that happens.

## Writing down the result

For each section: the date, the Windows version, the Python and PyTorch versions, and what happened. No host name, user name or home path (rule 6 of AGENTS.md). Then move the item into [limits.md](limits.md), under what has run on real hardware.
