# Compatibility: what has run where

One row for each card and build that Reapoch has been run on, from evidence that was brought back: the remote check ([remote-check.md](remote-check.md)), `tt doctor --smoke`, and recorded trainings. A row says what happened on one machine on one date. It is not a promise about another card of the same family. [limits.md](limits.md) has the full account, and the rows that are missing here are missing because nobody has run them.

## Cards that have trained

| Card | System | PyTorch build | Check | Mixed precision against float32 | Nuclei U-Net, seconds an epoch | Date |
|---|---|---|---|---|---|---|
| NVIDIA Tesla T4, 16 GB (hosted) | Linux | 2.14.1+cu130 | remote check, 10 of 10 steps | 1.67 times faster | 11.2 | 2026-11-18 |
| NVIDIA L4, 24 GB (hosted) | Linux | 2.14.1+cu130 | remote check, 10 of 10 steps | 1.88 times faster | 6.4 | 2026-11-18 |
| NVIDIA A100, 40 GB (hosted) | Linux | 2.14.1+cu130 | remote check, 10 of 10 steps | no gain on this small model (0.93) | 2.2 | 2026-11-18 |
| AMD Radeon RX 5700 XT, 8 GB | Linux (Ubuntu, kernel 7.0) | 2.15.0+rocm10.3.0a20261116, AMD's nightly channel | `tt doctor --smoke` passed; trained | slower than float32 on an earlier nightly (0.29) | 18.5 | 2026-11-16 and 17 |
| AMD Radeon RX 5700 XT, 8 GB | Windows | AMD's stable ROCm build for Windows; DirectML | `tt doctor --smoke` passed on the ROCm build, as the test was before it trained a convolutional model; the MNIST VAE and its analyses ran under ROCm and under DirectML | not recorded here | not this benchmark | the machine the tool was first built on; see [limits.md](limits.md) |
| No GPU | Linux, Windows | CPU builds 2.14 and 2.15 | the test suites on both systems; trainings on Linux | not applicable | about 60 (8 cores, narrower model) | throughout |

The U-Net figure is the remote check's benchmark: base width 32, batch 16, float32, 256 by 256 images, validation included, mean of three seeds on the hosted cards; the Dice of each seed on each card is in [the example's results](../examples/nuclei_unet/README.md#results). The Radeon's figure is one run of 30 epochs with a different schedule. The CPU figure is a model of half the width, so it flatters the CPU.

## Builds that do not work, and what to use instead

| Card | Build | What happens | Use |
|---|---|---|---|
| AMD Radeon RX 5700 XT (gfx1010), Linux | PyTorch's own ROCm wheels | every operation fails: the build has no code for this card | `tt env create --torch rocm --gpu-target gfx1010`, which takes AMD's nightly channel |
| AMD Radeon RX 5700 XT (gfx1010), Linux | AMD's stable ROCm 10.1.0 build | batch normalisation fails on images of 64 by 64 or more, with a clean error | the same |
| AMD Radeon RX 5700 XT (gfx1010), Windows | AMD's stable ROCm 10.1.0 build, the release `tt env create --torch rocm` installs on Windows | batch normalisation fails on the nuclei U-Net's 256 by 256 images (`miopenStatusUnknownError`); the current smoke test, at 64 by 64, has not been run there | PyTorch's own batch normalisation, as [`train_native_bn.py`](../examples/nuclei_unet/README.md#when-batch-normalisation-fails-on-the-gpu) computes it; it trained there for seven epochs, not a full run |

## Things to know before a long run on a desktop card

- On 2026-11-17 a desktop whose Radeon RX 5700 XT also drives its display froze nine minutes into a training at full load, and had to be restarted by force. The logs could not say whether heat, the driver or a step in load was the cause. Since then Reapoch records the junction and memory temperature and the fan speed on Linux as well as the edge temperature, forces checkpoints to disk, and tells a resume apart from a damaged checkpoint.
- The same training peaks at different amounts of memory on different cards: 3,252 MiB on the T4 and 2,771 MiB on the L4 for the U-Net above. The pre-flight check ([preflight.md](preflight.md)) estimates it before the card is touched.

## Not run on real hardware

| Backend | State |
|---|---|
| Apple MPS | built and tested against stand-ins; a check kit exists; no Mac has run it |
| Intel XPU | built and tested against stand-ins; a check kit exists; no Intel GPU has run it |
| NVIDIA on Windows, or a local NVIDIA card | tested against stand-ins only |
| Any other AMD card, on either system | not run; the default for gfx1010 rests on one card |
| More than one GPU | not supported |

If you run the check on a card that is not here, the results archive is the evidence for a new row: [remote-check.md](remote-check.md) says how.
