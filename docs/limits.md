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
- The job queue and sweeps, the model registry, the Trainer, and ONNX export with a fidelity check.
- Loss-landscape, attribution and representation analyses, and lineage tracing with verification and reproduction checks.
- Analyses of hidden units, ablation, activation and attribution patching, steering, sparse autoencoders, and a timeline across checkpoints.

Known limits:

- **Linux has run on one machine:** Ubuntu with kernel 7.0 and a Radeon RX 5700 XT. CPU training ran end to end. GPU training ran once, a 2-epoch MNIST VAE, on AMD's TheRock nightly build (`torch 2.14.0+rocm10.3.0a20261029` with its gfx1010 device packages) in a venv made by hand. `tt doctor --smoke` passed on it, and the run's backend was confirmed. `tt env create` cannot make that environment yet on Linux. PyTorch's own Linux ROCm build has no code for gfx1010 and fails every operation.
- **CUDA is untested.** It shares its implementation with ROCm, which is tested.
- **`tt env create` has run one real install.** ROCm on Windows, with uv and Python 3.12, on a Radeon RX 5700 XT: AMD's stable build installed, `tt env check` passed and `tt doctor --smoke` passed on it. Every other build and tool is planned from the install line its project publishes and has not been run, and the automated tests never download packages. conda and mamba were not installed on the development machine, so their commands follow their documentation only.
- **GPU sensors are tested on one card.** On Windows, an AMD card's temperature, power, fan speed and clocks are read through the driver's library; that ran on a Radeon RX 5700 XT at idle, not under load. The Linux AMD sensor path read temperature, power, VRAM and utilisation on one Radeon RX 5700 XT, on Ubuntu with kernel 7.0, with the GPU idle during CPU training. The NVIDIA probe (Windows and Linux) is tested against fake libraries only. With two cards in one machine the sensors may come from a different card than the one training; the probe records which adapter it chose.
- **ONNX export is tested on CPU only**, with ONNX Runtime's CPU provider. It needs the `onnx` and `onnxruntime` packages in the training environment.
- **Mixed precision in the Trainer is untested on a GPU.** The code path is exercised on CPU only.
- **Sweeps are grid or random.** There is no Bayesian search.
- **Analyses are exercised on one small model.** All of them have unit tests against problems with known answers, and the landscape, sharpness, attribution, representation and latent analyses ran on the MNIST VAE under ROCm and DirectML. Grad-CAM, attention rollout, token attribution and the contrastive-learning metrics have only run in tests on toy models, not on a real CNN, transformer or SSL encoder. The unit, patching, steering, sparse-autoencoder and timeline analyses have run in tests on toy models, and on the MNIST VAE under ROCm and DirectML.
- **Analysis cost scales with model and data size.** A 21 x 21 loss surface is 441 evaluations; the Hessian estimates need double backward passes. Use `--option max_batches=N` and `--option points=N` on larger models.
- **`tt repro` does not check the training environment.** It would have to start it to list its packages. The environment is reported as not inspected, with a note on how to compare the package list by hand.
- **One GPU, one machine to start runs from.** No multi-GPU orchestration, no remote access to the dashboard, no authentication. The dashboard binds to 127.0.0.1. Runs on another machine can be pulled home, live, with `tt pull` over SSH or `colab ssh`. Starting them there from here is planned: see [docs/remote.md](remote.md). `tt pull` has followed live runs from a second store on the same machine and from a Colab T4 session; its `ssh://` transport has not yet reached a real host.
