# What to check by hand on Windows

CI runs the test suites on `windows-latest` for every pull request into `main`, and when started by hand. That shows the code runs on Windows against temporary directories, fakes and real child processes. It does not show how the commands behave on a desktop, where a console sends Ctrl+C, a browser holds files open, Task Manager can end a process, and a real GPU sits underneath.

This page lists what only a desktop can show, with what to expect. Sections marked **(agent)** need no one at the keyboard, so a coding agent in this repository can run them; the others need a person. When an item has been checked, write the result into [limits.md](limits.md) and take it off this page.

## What CI already covers on Windows

Do not repeat these by hand: `tt stop --kill` against real processes in five ways (supervised, detached, under the SDK alone, an orphan, a plain process); detached starts; the trash, `tt rm` and `tt restore`; the queue, and a search waiting behind a queue worker; the read commands against recorded runs; `tt pull` from a `local://` remote, repeated and with `--follow`; start times of processes; a clean install of the wheel followed by `tt demo`.

## Before you start

- Nothing here starts work on a GPU except the last section, which needs the owner's go-ahead in the session that runs it (rule 2 of [AGENTS.md](../AGENTS.md)).
- Note the shell: `$PSVersionTable.PSVersion`. Windows PowerShell 5.1 and PowerShell 7 pass arguments and write files differently.
- Use a store and settings of their own, so that no real run or setting is touched, and leave agent mode off:

  ```powershell
  $env:TT_HOME = "$env:TEMP\tt-windows-check"
  $env:TT_CONFIG_DIR = "$env:TEMP\tt-windows-check-config"
  Remove-Item Env:TT_AGENT -ErrorAction SilentlyContinue
  ```

  With the settings isolated, environments registered before are not known: name one with `-e venv:PATH`.
- Save the scripts below in a folder outside the checkout, such as `$env:TEMP\tt-windows-check-files`, and run them from there. Inside the checkout, `pixi run --frozen check` would lint them. They need no PyTorch.

  `slow.py`, which stops when asked:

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

  `ignore.py`, which never asks:

  ```python
  import time

  import training_tracker as tt

  run = tt.init(project="windows-check")
  for step in range(600):
      run.log({"loss": 1 / (step + 1)}, step=step)
      time.sleep(0.5)
  run.finish()
  ```

  `ckpt.py`, which saves a checkpoint each epoch:

  ```python
  import time

  import training_tracker as tt

  run = tt.init(project="windows-check")
  for epoch in range(1, 8):
      time.sleep(1)
      run.log({"val/loss": 1 / epoch}, step=epoch)
      run.checkpoints.save({"epoch": epoch}, epoch, metrics={"val/loss": 1 / epoch})
  run.finish()
  ```

- Record for each section: the date, the Windows version, the shell's version, the Python and PyTorch versions, and what happened. No host name, user name or home path (rule 6 of AGENTS.md).

## 1. The suites on this machine (agent)

Only while no GPU work runs or is about to start.

```
pixi run --frozen check
pixi run --frozen -e torch test-torch
pixi run --frozen -e py311 test-sdk
```

All three should pass, as they do on GitHub's runners. On some of those runners PyTorch's bfloat16 mixed-precision path on the CPU ends the interpreter with an illegal instruction (`0xc000001d`); the test that ran it in the test process was narrowed. If `test-torch` dies here without a failure report, note the CPU model and the PyTorch version.

## 2. Stopping a run from the console

```
tt run --backend cpu -- python slow.py
```

- **One Ctrl+C.** Expected: `[tt] stop requested; waiting for the run to finish its step`, then the run ends within a second or two. `tt ls` shows it `stopped`, and `tt show latest` lists a `stop_signal` event.
- **Two Ctrl+C, the second at once.** Expected: the run ends at once and is recorded as ended, never left `running`.
- **Closing the console window** while it trains. Expected: from another console, `tt ls` shows the run ended, not `running`.
- After each: `Get-Process python -ErrorAction SilentlyContinue` shows no `python` that belongs to the run.

## 3. A run that never asks to stop (agent)

Start `tt run --backend cpu -- python ignore.py` in one console; from a second, `tt stop latest` (a request the script never reads), then `tt stop latest --kill`. Expected: `<id> stopped`, a `forced_stop` event in `tt show latest`, and no `python` left. CI kills real processes on Windows this way; what is new here is a desktop console and a run started by hand.

## 4. A detached run (agent, and a person to close a window)

```
tt run --detach --backend cpu -- python slow.py
```

Close the console that started it. Then, from another: `tt logs <run> --follow` shows lines as they arrive; press Ctrl+C on it, because it waits until the run ends. Then `tt wait <run> --timeout 3` exits with code 7; `tt stop <run>` stops it, and a `tt wait <run>` started before that exits with code 6. Expected too: the run outlives its console, and no console window flashes open. CI detaches runs on Windows; closing the console that started one is what it cannot do.

## 5. Refusals while a run trains, and the trash (agent)

While `slow.py` trains: `tt rm latest`, `tt export latest -o b.zip` followed by `tt import b.zip --force`, and `tt resume latest`. Expected: the export succeeds and the other three are refused, `tt rm` naming `tt stop`. After it ends: `tt rm latest` moves it at once; `tt restore` lists it with `removed with tt rm` and `30 days`; `tt restore <name>` brings it back, and `tt show <run>` lists a `restored` event. While `tt queue run` is busy with `slow.py`, a second `tt queue run` in another console should refuse to start.

## 6. Moving runs while a browser has them open

Windows refuses to rename a directory while any program has a file in it open, and every move below is a rename.

1. Start `tt serve` in a second console and open a run's page. Then `tt rm <run>`. Either it moves, or it fails with `was not moved` and the hint that a program has one of its files open. A traceback, or a run half moved (in both `runs` and `trash`, or in neither), is a bug. Do the same with `tt restore <name>`, and with `tt export <run>` then `tt import <bundle> --force`.
2. **Checkpoint retention.** In the scripts' folder, write a `tt.toml` with `[checkpoints]`, `keep_last = 1` and `keep_every = 3`, then `tt run --backend cpu -- python ckpt.py` with the dashboard open on the run. Expected: `tt show <run>` lists the checkpoints of epochs 3, 6 and 7 and the others are gone, or a deletion fails cleanly while the file is held.
3. **A killed command leaves no lock.** End a `tt` command from Task Manager during a move if you can catch one, then run `tt rm` or `tt restore`: it must not wait.

## 7. The dashboard in a browser

- **Stopping it.** With a tab open, press Ctrl+C in the console that runs `tt serve`. Expected: it ends within about three seconds.
- **Every page.** In Edge or Chrome open the run list, a run and each of its tabs, Compare, Queue, Models, Hardware, Environments and Energy. Pages other than the run list load their code when first opened: a page that stays blank is the thing to report. The run list's Started column should sort.

## 8. `tt pull` over SSH (agent, if a host is at hand)

`tt remote add lab ssh://USER@HOST/~/.training-tracker`, `tt pull lab` twice, then `tt pull lab --follow` and one Ctrl+C. Expected: the second pull copies only what is new, and no `ssh.exe` is left behind. No `ssh://` pull has reached a real host from Windows yet.

## 9. A search stopped with Ctrl+C

Save as `search.py` beside the other scripts:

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

`tt sweep --grid lr=0.1,0.2,0.3,0.4 --cuts 2,4 --metric val/score --mode max --confirm-seeds 1 --group w3 -- python search.py`, and one Ctrl+C while a candidate trains. Expected: that run stops at the end of its epoch, the search ends `stopped` with exit code 2 and no traceback, and `tt sweep continue w3` goes on to exit code 0.

## 10. Smaller things (agent)

- **The PowerShell scripts parse.** For `scripts/remote_check/intel.ps1` and `colab.ps1`: `$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path F), [ref]$null, [ref]$e); $e` prints nothing. Run from an empty folder, `intel.ps1` exits with code 2 and says what is missing. Neither has run under PowerShell before.
- **Programs looked up on PATH.** In a git checkout, a short `tt run` records the commit (`tt show latest`), and `tt doctor` names the GPU. Both look programs up on PATH only, and start PowerShell by its full path.
- **The hardware fingerprint.** `tt doctor` before and after updating the branch: the fingerprint should not change.
- **The demo, a diagnosis and agent mode.** `tt demo`, then `tt diagnose latest`; then `$env:TT_AGENT = "1"; tt rm latest` is refused; then `Remove-Item Env:TT_AGENT`, or the suites of section 1 fail where they remove or kill runs.
- **The interpreter the tool starts.** `tt doctor --smoke --backend cpu` ends with a result line for `cpu`, and uses the interpreter that runs `tt` when it has PyTorch, `python` from PATH otherwise; `tt run -- python -c "import sys; print(sys.executable)"` prints the one expected, once in the pixi environment and once with `-e` naming another.
- **Read commands by hand.** On a finished run: `tt metrics <run>`, `tt metrics <run> --json`, `tt status`, and `tt energy <run>`, which says `not measured` for a run with no power readings. On a script that fails, `tt logs <run> --traceback` names the Windows path of the script in its innermost frame.
- **`tt storage`.** `tt storage <run>`: the parts add up to the folder's size in Explorer, which counts in powers of 1024 where the command counts in powers of 1000. `tt storage <run> --saves 100 --keep-every 10` forecasts 13 or 14 checkpoints kept.

## 11. On the GPU, only when asked

These start work on the GPU. Do not run them unless the owner asked for it in the same session, with the owner watching. On a card that also drives the display:

- Nothing heavy beside a GPU job: no test suite, build, large download or unpacking while it runs.
- At most three minutes of full load at a time, then a pause until the card's junction temperature is under 60 °C. Task Manager shows one temperature; Reapoch's own probe records the junction and memory temperatures as `gpu/temp_hotspot_c` and `gpu/temp_mem_c`.
- Stop at the first stutter, artefact, fan at full speed, or driver reset (a black screen that comes back).
- Never set `HSA_OVERRIDE_GFX_VERSION`.

On the project's Radeon RX 5700 XT, DirectML first:

1. **DirectML.** `tt doctor --smoke --backend directml -e venv:PATH`. Expected to pass, though no smoke test with the convolutional check has been recorded under DirectML.
2. **AMD's stable build.** In the environment `tt env create --torch rocm` made: `tt doctor --smoke --backend rocm -e venv:PATH`. Likely, not known: `convnet_parity` fails with `miopenStatusUnknownError`. On Windows the fault was seen on 256-pixel images, and the check uses 64-pixel ones, the size at which it starts on Linux.
3. **AMD's nightly build.** `tt env create amd-nightly --tool uv --python 3.12 --torch rocm --gpu-target gfx1010 --index-url https://nightly.repo.amd.com/rocm/whl-next/`, then the smoke test with `-e amd-nightly`. A pass is plausible: a nightly build for Windows trained on this card before the project began. If it passes, add `("win32", "gfx1010")` to `_STABLE_FAILS` in `envs/gpu_targets.py` with a test, and update [environments.md](environments.md#rocm-on-windows), [limits.md](limits.md) and the hardware table in ARCHITECTURE.md.
4. **A short training, stopped.** In `examples/nuclei_unet`, on a backend that passed (`train_native_bn.py` on the stable build): `tt run --backend B -- python train_native_bn.py epochs=2 limit=96 base=8`, then one Ctrl+C. Expected: `stopped`, and the GPU's process gone. Then `tt energy latest`: the first energy figure from an AMD card on Windows, and the first reading of its sensors under load. The figure is low by whatever the board draws beyond the chip, which is all the driver reports.
5. Optional: `train_conv.py epochs=2` in `examples/mnist_vae` on DirectML. It has trained only in a test: one epoch on the CPU, on 64 synthetic images.

The smoke test's time limit (`--smoke-timeout`) stops the whole process tree; it shows only when a backend hangs, so it stays unchecked unless that happens.

## Writing down the result

For each section: the date, the Windows version, the shell's version, the Python and PyTorch versions, and what happened. No host name, user name or home path. Then move the item into [limits.md](limits.md), under what has run on real hardware.
