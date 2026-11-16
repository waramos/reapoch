# First run on Linux: findings and fixes

Ubuntu, kernel 7.0.0-42, Ryzen 7 3700X, Radeon RX 5700 XT (gfx1010, Navi 10), 2026-11-15.

This is a fix list for the people and coding agents who will make the fixes. Each item says what was seen, where the code is, and what "fixed" means. Items are grouped into four workstreams whose files do not overlap, so they can be worked on in parallel.

## What was run

| Run | What | Result |
|---|---|---|
| `20261115-231442-7ufe` | MNIST VAE, `--backend rocm`, PyTorch's own `rocm10.0` wheel | Failed: `hipErrorInvalidImage` on the first `Linear` |
| `20261115-232306-cu07` | Same script, `--backend cpu`, 2 epochs, real MNIST | Finished, all files recorded |
| `20261115-233932-yp48` | CPU run with `HIP_VISIBLE_DEVICES=-1` | Aborted by the HIP runtime (exit -6) |
| `20261115-233946-sj9y` | CPU run, `epochs=1000`, stopped from the dashboard at epoch 498 | Stopped cleanly; then `tt analyze` with every analysis (33 results) |

`tt doctor --smoke` failed the `rocm` backend, correctly.

Separately, a manual test with `HSA_OVERRIDE_GFX_VERSION=10.3.0` (outside Reapoch) made the GPU hang. The display ran on the same GPU, so the desktop froze and needed a SysRq reboot. Kernel log: repeated `ring sdma0 timeout` / `ring gfx_0.0.0 timeout`, then a GPU page fault in Xwayland.

## What works on Linux

The CPU training path works from end to end: the launcher, SDK, metrics, step timing, checkpoints with `keep_last` pruning and the best checkpoint kept, artifacts, stop from the dashboard, and stdout/stderr capture. The Linux AMD sensor probe (`gpu_linux_amd`) read temperature, power, VRAM and utilisation from real sysfs; until now it had only been tested against fakes. `tt serve` worked, and so did the Metrics, Logs and Analysis tabs. All 33 analyses ran on the CPU and rendered.

---

## Workstream A: analysis backend (Python)

Files: `src/training_tracker/analysis/units.py`, `patching.py`, `blocks.py`, plus the matching `tests/test_analysis_*.py`. Run the tests with `pixi run -e torch test-torch`; that environment has a CPU-only PyTorch.

### A1. Dead units are picked by default, so whole sections show nothing

When no units are given, `_chosen` (`units.py:53`) takes `range(count)[:max_units]`, the first units by index. In this run, units 0 to 3 of `encoder.2` never activate (180 of its 400 units are dead). So:

- *Top examples: encoder.2* ranks units 0 to 3 and lists examples 0 to 4 with activation 0, which is meaningless.
- *Input attribution: encoder.2* uses `unit=0` (`units.py:334`) and shows a table of 200 zeros.
- *Optimized inputs* (`feature_visualization`, default `units=(0,)`, `units.py:426`) optimises unit 0 of `encoder.2`. The final activation is 0 and the image is blank.
- *Ablation: encoder.2* reports units 0 to 3 with a change of 0.

Fixed means:
- With no `units` given, top examples, ablation, unit attribution and feature visualisation pick units by activity on the analysis batches: the most active units first, by mean absolute activation, and never a unit with zero activity.
- The summary sentence says how many dead units were skipped, for example "Chose the 8 most active units; skipped 180 that never activated."
- Units given explicitly in the spec or options are still used as given. If one of them is dead, the report says so.
- If every unit of a layer is dead, the report says so in a text block, and no table of zeros appears.

### A2. *Inactive units* lists 200 rows that say the same thing

`dead_units` (`units.py:154`) shows bars for the 200 least-active units. For `encoder.2` that is 180 identical zero bars, and the bars are scaled to the largest value shown (see B1), so 0.035 draws as a full bar.

Fixed means:
- Dead units appear as a count, plus a compact list of index ranges in a text block (`0–3, 9–10, 16–17, …`).
- Bars appear only for units that are rare but alive (frequency > 0), at most 50 of them, least active first.
- Bars use a fixed scale of 0 to 1, through the new `max` field (contract below).

### A3. Input attribution is a table of flat pixel indices

`unit_attribution` (`units.py:329`) always emits a two-column table of up to 200 flattened feature indices. For 1×28×28 images it is a long list of numbers that cannot be read as an image. Most of the Analysis page's height comes from these tables.

Fixed means:
- When the inputs are images (`[N, C, H, W]` with C of 1 or 3, or `[N, H, W]`), the report shows a signed heatmap of the mean contribution per pixel, averaged over channels: `blocks.heatmap(..., signed=True)`, H×W ≤ 200×200.
- It also shows a table of the top 10 pixels as `(row, col)`.
- Inputs that are not images keep the table, capped at 50 rows by default.

### A4. Patching results that need a sentence of explanation

- *Restoring clean activations*: every layer shows recovery 1 (100%). The model is sequential, so patching any whole layer restores everything after it. The result is correct, but it reads like a finding when it is not one. When every patch recovers ≥ 0.999, add a text block saying that whole-layer patching in a sequential model always restores the output, and that per-unit or per-position patching is needed to localise anything.
- *Estimating activation changes with gradients*: for `decoder.1` the estimate is −0.15 against an actual 1.0 (error 1.15). Only the mean error (0.41) is shown as a headline. Rows whose absolute error is > 0.25 should be marked in the table, for example a note column reading "linear estimate unreliable here", and the summary should name them.
- *Steering*: "Added the difference between two groups" does not say which groups. Name them in the summary, from whatever the spec defines.

### A5. Contract with workstream B: fixed bar scale

`blocks.bars(...)` gains an optional `max: float`, which must be finite and > 0. When it is present, a bar's width is `|value| / max`, clamped to 100%. For signed bars, `max` is the symmetric bound. `blocks.validate` checks the field. Without it, behaviour is unchanged (scaled to the peak).

---

## Workstream B: dashboard (web, TypeScript)

Files: `web/src/Blocks.tsx`, `Analysis.tsx`, `RunDetail.tsx`, `style.css`, `colors.ts` if needed. Then rebuild into `src/training_tracker/server/static` with `pixi run -e web web-install` (first time only) and `pixi run -e web web-build`. The built assets are committed, so they must be rebuilt.

### B1. Bars ignore a fixed scale

`BarsBlock` (`Blocks.tsx:480`) always scales to the largest value shown. Support the optional `max` field from A5. Older results without it keep today's behaviour.

### B2. Small images are drawn at their native size

MNIST thumbnails in galleries (top examples, steering, sparse features, optimised inputs) render at 28 px inside cards about 270 px wide, too small to read. In `GalleryBlock` (`Blocks.tsx:557`), upscale images whose natural width is under 96 px by a whole-number factor to about 96 to 112 px, with `image-rendering: pixelated`. Larger images are unchanged.

### B3. Long tables and a page too long to capture

The Analysis tab for one run was more than 50,000 px tall. A full-page screenshot stopped at 32,766 px, the browser's limit.

- `TableBlock` (`Blocks.tsx:700`) shows the first 25 rows and a "Show all N rows" toggle.
- Each analysis report can collapse (`<details>`, open by default). There is an "Expand all / Collapse all" control at the top of the Analysis tab.
- The top of the tab has a compact index of the reports, linking to each section.

### B4. Class colours repeat in the embedding scatter

The scatter (`Analysis.tsx:154`) colours classes with `seriesColor(index)`. `okabe-ito` has 8 colours, so 10 MNIST classes wrap: classes 0 and 8 share blue, and 1 and 9 share orange. When the number of classes is larger than the palette, use a categorical palette with enough distinct colours for up to 20 classes, for example by appending distinct colours from the other palettes in `colors.ts`. Beyond 20 classes, add a note that colours repeat. The legend must match the points.

### B5. The empty log reads like an error

The Logs tab shows `(empty)` for a stream with nothing in it (`RunDetail.tsx:832`). Show "Nothing written to stdout yet." or "Nothing written to stderr yet." instead, in muted text.

### B6. "– steps" in the header of a running run

The header of a running run shows "– steps". Check whether the web code or the API is at fault. If the API does not give a step count for running runs, leave it to C3 and only make sure the header shows the value once the API has it.

---

## Workstream C: command line, hardware probe, docs

Files: `src/training_tracker/launcher/cli.py`, `launcher/trace_cli.py`, `probes/hardware.py`, the store or index code behind `tt ls` (`store/`, `server/indexer.py`), `docs/commands.md`, `docs/limits.md`, `README.md`, and their tests. Run them with `pixi run test` (and `pixi run -e torch test-torch` if needed).

### C1. `tt show` prints every artifact and every checkpoint event

`_show_text` (`cli.py:379`) printed all 498 `reconstructions-epoch-*.png` lines. The `events` section showed 14 `checkpoint` lines in a row.

Fixed means:
- Artifacts are summarised by kind, for example "image  498 files, latest reconstructions-epoch-498.png", with at most the last 5 names listed.
- Consecutive events of the same type collapse into one line, for example "checkpoint ×14, steps 227465–233562".

### C2. A stale "stop pending" on a stopped run

`cli.py:386` prints `stop pending step` whenever `stop_requested` is set, even after the run has stopped. Print it only while the run is in a non-terminal state. For a run that stopped on request, say that instead, for example `stopped on request (after a step)`.

### C3. `tt ls` shows `-` under STEPS and TIME while a run is going

During run `sj9y`, `tt ls` showed `-` under both columns. `train/loss` was already shown, and both values appeared once the run ended. While a run is going, show its latest logged step and the elapsed time since it started. Find where the summary or index computes these values. `tt ls` and the dashboard header (B6) should both get them from that one place.

### C4. `tt analyze --spec` resolves the path only from the current directory

`trace_cli.py:197` checks `Path(args.spec)` against the shell's current directory. `tt analyze 3946-sj9y --spec analysis_spec.py`, run from the repository root, failed with "no spec file at analysis_spec.py". The file was in the run's recorded `cwd` (`examples/mnist_vae`).

Fixed means:
- If the path is not found and the run is local (not imported), also try it relative to the run's recorded launch `cwd`, and print which file was used.
- Never fall back to a path recorded by an imported run: the spec is code that will be executed.
- When neither exists, the error names both paths that were tried.
- `docs/commands.md:94` says the path is relative to the current directory, with one example from the repository root.

### C5. The Linux hardware probe records PCI IDs and the kernel version

`_linux_info` (`probes/hardware.py:80`) sets `gpu` to `0x1002:0x731f` and `gpu_driver` to `platform.release()` (the kernel version).

Fixed means:
- `gpu` is a readable name: `device/product_name` if sysfs has one, otherwise the vendor and device looked up in `pci.ids` (`/usr/share/hwdata/pci.ids` or `/usr/share/misc/pci.ids`; standard library only). If neither exists, the PCI ID stays.
- The PCI ID is kept in its own field (`gpu_pci_id`).
- `gpu_driver` names the driver module: `/sys/module/<driver>/version` when present, otherwise `"<module> (kernel <release>)"`.
- **The hardware fingerprint must not change for the same machine.** Check what the fingerprint hashes. If it uses `gpu`, it must keep using the PCI ID, so that runs before and after this change still compare as the same hardware.
- Tests use a fake sysfs tree and a fake `pci.ids`.

### C6. Documentation that this run makes out of date

- `docs/limits.md` and `README.md`: the Linux AMD sensor path has now run on real hardware (RX 5700 XT, Ubuntu with kernel 7.0, GPU idle during a CPU training run). Linux CPU training has run end to end. Linux GPU training has **not**. Keep the wording exact: one machine, one card.
- `docs/commands.md`: C4.

---

## Workstream D: ROCm safety (backend status, doctor, run)

Files: `src/training_tracker/store/compare.py`, `torch/capabilities.py`, `torch/smoke.py`, the doctor part of `launcher/cli.py` (around `cli.py:700–760`; coordinate with C, which edits other parts of `cli.py`), `torch/__init__.py`.

### D1. A device that failed its capability probe still shows as "reported, not checked"

Run `7ufe` recorded `fp32=no amp=no fp16=no bf16=no`, yet its status was `rocm (reported, not checked)` (`_backend_status`, `compare.py:26`). When the probe ran and `fp32` is explicitly `False`, the status should be a new `failed` value, labelled `failed its device check`. That status shows in `tt ls`, `tt show`, `tt compare` and the dashboard.

### D2. No warning when the torch build has no kernels for the GPU

The `rocm10.0` wheel's `torch.cuda.get_arch_list()` starts at `gfx1030`, while the card is `gfx1010:xnack-`. Every non-BLAS kernel then fails with `hipErrorInvalidImage`. `tt doctor`, `tt env check` and `select_device` should compare the device's `gcnArchName` (the part before `:`) with `get_arch_list()`. On a mismatch they should warn plainly: this torch build has no GPU code for gfx1010, operations will fail, use a build that includes it. This must be read-only: no kernel launches.

### D3. Warn about `HSA_OVERRIDE_GFX_VERSION`

If `HSA_OVERRIDE_GFX_VERSION` is set and the real architecture is not in `get_arch_list()`, `tt doctor` and `tt run --backend rocm` warn: this override makes ROCm run code built for another GPU; on this machine it hung the GPU and froze the desktop.

### D4. The smoke test's time limit is too long

`tt doctor --smoke` runs each backend with `timeout=900` (`cli.py:722`). A hung GPU should end as `FAIL (timed out after N s)` well before that. Use about 120 s per backend. The 900 s limit can stay as an option for slow machines.

### D5. Explain the HIP abort on `HIP_VISIBLE_DEVICES=-1`

ROCm 10's HIP runtime aborts on `HIP_VISIBLE_DEVICES=-1` ("Sequence '-1' … not recognized"), and the run fails with only exit code -6. When a failed run's stderr contains that message, the failure should carry a hint: hide the GPU by other means, or use `--backend cpu`, which does not touch it.

---

## Deferred: a Linux GPU build for gfx1010

The Linux `rocm` preset (`envs/presets.py`, index `download.pytorch.org/whl/rocm10.0`) cannot train on RDNA1 cards. `--gpu-target` is refused on Linux.

Training on this card under Linux did work before, in an environment built from AMD's TheRock multi-arch nightly packages. Its package list (`pip freeze`) has `torch==2.14.0+rocm10.3.0a20261029`, `amd-torch-device-gfx1010`, `amd-torchvision-device-gfx1010` and `rocm-sdk-device-gfx1010`. These are the same `torch[device-TARGET]` extras that the Windows preset already installs. So the fix is to allow `--gpu-target` with `--torch rocm` on Linux and install TheRock's packages with the device extra, as on Windows, using the nightly channel until the stable channel carries gfx1010 for Linux.

That needs an install test on this machine, so it is not part of this round, and it needs the owner's go-ahead because a failed test can freeze the desktop. **Until then, GPU work on this machine uses only the tested nightly venv (see the follow-up below).**

## Follow-up: GPU training on the TheRock nightly (2026-11-16)

With the owner's go-ahead, the nightly venv that had worked before (`~/venvs/rocm-gfx1010`, `torch 2.14.0+rocm10.3.0a20261029`) was tested in steps, checking the kernel log after each. No new GPU errors appeared.

1. Read-only query: `gcnArchName` is `gfx1010:xnack-`, and `get_arch_list()` includes `gfx1010`. TheRock's multi-architecture build lists the per-card packages that are installed, so the new check (`rocm_arch_support`) reports `arch_in_build: True` with no warnings.
2. A small matmul, a linear layer and a convolution matched the CPU within 1e-5. MIOpen warned that there is no CK grouped-convolution library and no tuning database for gfx1010. That is expected and harmless.
3. `tt doctor --smoke --backend rocm -e venv:~/venvs/rocm-gfx1010`: PASS in 28 s. Training parity: final loss 0.5220, the same as the CPU's. Mixed precision ran at 0.29× the speed of FP32.
4. `tt run --backend rocm -e venv:~/venvs/rocm-gfx1010 -- python train.py epochs=2` (run `20261116-074153-83vu`): finished, backend confirmed, val/loss 33.115 against 33.109 for the CPU run `cu07`. Compute was 1.39 ms per step against 3.09 ms on the CPU, and throughput 74k samples/s against 36k. The GPU peaked at 99 W and 54 °C.

`tt compare` of the two runs then reported a hardware difference that was not real. Older records hold the PCI ID in `gpu`, and C5 puts a readable name there. Comparison now decides by the fingerprinted fields (`gpu_pci_id`, `gpu_driver_fingerprint`).

The deferred preset work is now confirmed: `tt env create --torch rocm --gpu-target gfx1010` on Linux should install TheRock's packages with the device extra, the way the Windows preset does.

## Follow-up: an NVIDIA T4 on Google Colab (2026-11-16)

`scripts/remote_check/colab.sh` ran the full check on a Colab T4 (driver 580.82.07, torch 2.14.1+cu130), with a wheel built from this branch. 9 of 10 steps passed. The runtime was released afterwards, and the four run bundles were imported with `tt import`.

- **Training:** the nuclei U-Net, 3 seeds of 20 epochs, reached validation Dice of 0.899, 0.903 and 0.905, at about 3.5 min per run. The smoke test passed, and mixed precision ran 1.77× faster than FP32. The earlier 2-epoch quick pass ended at Dice 0, which only says that 2 epochs on 96 images is too little.
- **The failed step: the NVML probe counted reserved memory as in use.** It reported 447 MB on an idle card, while `nvidia-smi` reported 0. NVML's v1 memory call counts what the driver reserves as used. The probe now calls `nvmlDeviceGetMemoryInfo_v2` when the driver has it, and falls back to v1.
- **NVIDIA hardware fields on Linux.** C5 got the driver right (`580.82.07` from `/sys/module/nvidia/version`). The name stayed a PCI ID, because the Colab image has no `pci.ids`, and VRAM was recorded as `0.0`, because NVIDIA publishes no size in sysfs. Both now come from NVML for NVIDIA cards. A size that cannot be read is recorded as unknown rather than 0, and the fingerprint is unchanged.
- **Profiled step times were wrong on GPU-bound models.** On the T4, "other" was 49% of each profiled step, and the profiled total (541 ms) was twice the unprofiled wall time (262 ms). Unprofiled steps never synchronise, so a profiled step's first phase waited for the previous step's queued GPU work, outside every phase. A profiled step now synchronises before its clock starts. This changes step-time breakdowns recorded from now on, not earlier ones.

After the fixes, `colab.sh --quick` on a T4 passed 10 of 10 steps. `tt doctor` gives `gpu Tesla T4`, `gpu_driver 580.82.07` and `gpu_vram_mb 15360.0`, with the fingerprint unchanged (`782e420eaad7`). The probe's VRAM in use now agrees with `nvidia-smi` (0 against 0), as do utilisation, total memory, temperature and power. The quick check's runs are too short to reach a profiled step (one every 50 steps).

**The timing fix on the RX 5700 XT.** The nuclei U-Net was trained twice in the nightly environment, 10 epochs with seed 0 (group `timing-fix`). The first run used the SDK from `d6da3ae`, from before the fix (run `vtl4`); the second used the fixed SDK (run `grdg`). Each had 6 profiled steps.

| | Before | After |
|---|---|---|
| "other" per profiled step | 540 ms | 0.3 ms |
| Profiled step total | 1,073 ms | 541 ms |
| Unprofiled wall time per step | 551 ms | 512 ms |

Before the fix, "other" was one step's compute and the profiled total was twice the real step time. After it, the profiled total matches the wall time. Both runs reached a validation Dice of 0.89.

The full Colab check was then run again, with every fix in place, on the same T4 and configuration as the morning's run (3 seeds × 20 epochs, 13 profiled steps each). It passed 10 of 10 steps. "Other" fell from 264–284 ms to 0.42 ms per profiled step, and the compute share rose from 50.7% to 99.0%. The profiled total, 300–304 ms, now sits just above the unprofiled wall time of 283–288 ms, the cost of the added synchronisation. The best validation Dice was 0.906, 0.909 and 0.906.

Throughput on this card was about 30 images/s, against about 54 on the T4. TheRock ships no CK convolution library or tuning database for gfx1010, so MIOpen falls back to slower kernels.

**TheRock's nightly torchvision cannot read PNG files.** It reports "torchvision not compiled with libPNG support", so `examples/nuclei_unet/prepare.py` fails in that environment. The data was prepared in a throwaway CPU-only environment with PyTorch's CPU wheels. `train.py` reads the prepared tensor file and is not affected.

## Status (branch `fix/linux-first-run`)

| Item | Status | Notes |
|---|---|---|
| A1–A5 | Done | Checked on run `sj9y`: units are chosen by activity (180 dead units skipped), input attribution is a 28×28 heatmap, unreliable estimates are marked, and steering names its groups. The note gives the number of examples activity was measured on. |
| B1–B5 | Done | The dashboard was rebuilt. Render tests: `pixi run -e web web-test`. |
| B6 / C3 | Done | `tt ls` and the API share one live summary (`store/summary.py`). While a run is going, it reads the run's scalars file, which may be slow for very long runs. |
| C1, C2, C4, C6 | Done | |
| C5 | Done | `gpu` is a readable name, `gpu_pci_id` and `gpu_driver_fingerprint` are new fields, and the fingerprint is unchanged on this machine (`0abf7138e17b`). |
| D1 | Done | This reverses the earlier decision to report failed probes as `reported`. Summaries now carry `summary_version` (2), and the index builds rows from older summaries again, so an upgrade needs no `tt reindex`. |
| D2–D4 | Done | A read-only architecture check runs in `select_device` and the smoke test, which skip GPU work when the build has no code for the card. `--smoke-timeout` defaults to 180 s. |
| D5 | Not done | It is a hint text only, and depends on how the supervisor records failures. |
| Linux gfx1010 preset | Deferred | See above. |

## Rules for anyone working on this machine

- The GPU also drives the display, so a hang freezes the desktop. Never set `HSA_OVERRIDE_GFX_VERSION`, and never run GPU work in `~/.training-tracker/envs/env` (PyTorch's rocm10.0 build, which has no gfx1010 code). GPU work belongs only in `~/venvs/rocm-gfx1010`, and only with the owner's go-ahead.
- The test environments use a CPU-only PyTorch (`pixi run -e torch ...`). That is the only torch to use.
- Do not commit. Leave changes in the working tree for review.
