# What works and what does not

This page says, in full, what has been tested and what has not. The [README](../README.md#what-does-not-work-yet) has the short list.

Working, with tests:

- The SDK, the run directory format, provenance capture, checkpoints with retention, resume, and graceful stop.
- The launcher with pixi, venv and plain-interpreter environments.
- ROCm, DirectML, CUDA and CPU backends, with capability probing and the smoke test.
- Windows telemetry for CPU, RAM, GPU utilisation and per-process VRAM.
- Layered settings with `tt config`: a global file, a committed project file and an uncommitted local one, with machine settings kept out of committed files and project approval.
- Creating environments with `tt env` and projects with `tt project new`. The commands for every tool are checked by tests on every platform; creating one for real is tested with venv, and with uv and the first step of pixi where they are installed.
- Switches for what a run records, and `tt gc` for freeing disk space, with a dry run by default.
- The index database, the HTTP API with a live event stream, and the dashboard (runs, run detail, compare, queue, models, hardware, settings).
- Portable run bundles, static HTML reports, and experiment-log drafts.
- The trash: `tt rm`, and `tt restore` with a seal on the run's record, a journal of every move and a lock. `tt compare --same`, which picks the runs that share the fields you name.
- The job queue and sweeps, the model registry, the Trainer, and ONNX export with a fidelity check.
- Loss-landscape, attribution and representation analyses, and lineage tracing with verification and reproduction checks.
- Analyses of hidden units, ablation, activation and attribution patching, steering, sparse autoencoders, and a timeline across checkpoints.

Known limits:

- **Linux has run on one local machine and one hosted T4:** locally on Ubuntu with kernel 7.0 and a Radeon RX 5700 XT. CPU training ran end to end. ROCm GPU training ran a 2-epoch MNIST VAE (`val/loss` 33.115 against 33.109 on CPU) and two 10-epoch nuclei U-Net runs (validation Dice 0.89, about 30 images/s) on AMD's TheRock nightly build (`torch 2.14.0+rocm10.3.0a20261029` with its gfx1010 device packages) in a venv made by hand. `tt doctor --smoke` passed in 28 s on it (mixed precision at 0.29× the speed of FP32), and the run's backend was confirmed. `tt env create` cannot make that environment yet on Linux. PyTorch's own Linux ROCm build has no code for gfx1010 and fails every operation.
- **CUDA has run on one card only:** a Google Colab Tesla T4 (driver 580.82.07, torch 2.14.1+cu130). On that card `tt doctor --smoke` passed (with mixed precision 1.77× faster than FP32) and the nuclei U-Net trained for 3 seeds × 20 epochs (best validation Dice 0.906, 0.909 and 0.906, about 54 images/s; `colab.sh` passed 10 of 10 steps). CUDA on Windows and on other NVIDIA cards remains untested.
- **`tt env create` has run one real install.** ROCm on Windows, with uv and Python 3.12, on a Radeon RX 5700 XT: AMD's stable build installed, `tt env check` passed and `tt doctor --smoke` passed on it. Every other build and tool is planned from the install line its project publishes and has not been run, and the automated tests never download packages. conda and mamba were not installed on the development machine, so their commands follow their documentation only.
- **GPU sensors are tested on one AMD card and one Linux NVIDIA card.** On Windows, an AMD card's temperature, power, fan speed and clocks are read through the driver's library; that ran on a Radeon RX 5700 XT at idle, not under load. The Linux AMD sensor path read temperature, power, VRAM and utilisation on one Radeon RX 5700 XT, on Ubuntu with kernel 7.0, with the GPU idle during CPU training, and recorded peaks of 99 W and 54 °C during the 2-epoch ROCm MNIST VAE run. On Linux, the NVIDIA NVML probe ran on one Colab Tesla T4 (driver 580.82.07): after fixing it to call `nvmlDeviceGetMemoryInfo_v2` where available (v1 had reported 447 MB reserved on an idle card where `nvidia-smi` reported 0), its idle `tt doctor` readings for VRAM in use (0 against 0), total memory (15360.0 MB), utilisation, temperature and power agreed with `nvidia-smi`. The NVIDIA probe on Windows remains tested against fake libraries only. With two cards in one machine the sensors may come from a different card than the one training; the probe records which adapter it chose.
- **ONNX export is tested on CPU only**, with ONNX Runtime's CPU provider. It needs the `onnx` and `onnxruntime` packages in the training environment.
- **Mixed precision in the Trainer is untested on a GPU.** The code path is exercised on CPU only.
- **Sweeps are grid or random.** There is no Bayesian search.
- **Analyses are exercised on one small model.** All of them have unit tests against problems with known answers, and the landscape, sharpness, attribution, representation and latent analyses ran on the MNIST VAE under ROCm and DirectML. Grad-CAM, attention rollout, token attribution and the contrastive-learning metrics have only run in tests on toy models, not on a real CNN, transformer or SSL encoder. The unit, patching, steering, sparse-autoencoder and timeline analyses have run in tests on toy models, and on the MNIST VAE under ROCm and DirectML.
- **Analysis cost scales with model and data size.** A 21 x 21 loss surface is 441 evaluations; the Hessian estimates need double backward passes. Use `--option max_batches=N` and `--option points=N` on larger models.
- **`tt repro` does not check the training environment.** It would have to start it to list its packages. The environment is reported as not inspected, with a note on how to compare the package list by hand.
- **One GPU, one machine to start runs from.** No multi-GPU orchestration, no remote access to the dashboard, no authentication. The dashboard binds to 127.0.0.1. Runs on another machine can be pulled home, live, with `tt pull` over SSH or `colab ssh`. Starting them there from here is planned: see [docs/remote.md](remote.md). `tt pull` has followed live runs from a second store on the same machine and from a Colab T4 session; its `ssh://` transport has not yet reached a real host.
- **The trash has run on Linux only.** `tt rm` and `tt restore` were used by hand on Ubuntu. On Windows the code has run in the automated tests on CI's `windows-latest` and nowhere else: the lock there is a different system call (`msvcrt.locking`), and Windows refuses to rename a run directory while a program such as the dashboard has one of its files open. [windows-check.md](windows-check.md) lists this and the other things from the review of 2026-11-16 that still need a check by hand on a Windows desktop.
- **The seal covers a run's record, not the contents of its checkpoints.** Checkpoint and artifact files are sealed by name and size. A change inside one that keeps its size is not seen by `tt restore`; `tt verify` checks those files against the hashes in their manifests.
- **`tt compare --same` reads every run.** It opens the config and provenance of each run in the store, without the index. That is quick for hundreds of runs and has not been timed on thousands. On the dashboard, runs are still chosen by ticking them; it has no control for choosing them by shared fields.

- **MPS and macOS have not run on a Mac.** The MPS backend, macOS CPU/RAM/process
  probe, hardware description and remote-check failure paths are tested on Linux
  against fakes only. No real MPS computation, AMP, RNG round trip, native macOS
  call or Mac kit installation has been verified. The default order tries MPS
  after the existing accelerators and before CPU, preserving their precedence
  while selecting MPS automatically on a Mac.
- **macOS telemetry is limited.** There are no GPU sensors: Apple Silicon power
  readings require root, and the probe never requests privileges. RAM used is
  physical memory minus free and inactive pages, not Activity Monitor's memory
  pressure or application-memory measure. Process RSS uses `PROC_PIDTASKINFO`;
  inaccessible processes and failed readings omit the affected keys. Native
  assumptions awaiting a Mac test are libSystem's sysctl encodings, host CPU
  tick ordering, the 38-word VM statistics layout, the 96-byte process task-info
  layout and host-port ownership. MPS assumptions awaiting that test are the
  chip's integrated-GPU name, macOS version as driver identity, shared-memory
  counter meanings, float32 parity tolerances, warning wording and version-specific
  autocast/GradScaler support. The kit assumes native arm64 PyPI wheels, Python's
  venv support, and POSIX process-group stop behaviour; its installation and
  end-to-end training have not run here.
