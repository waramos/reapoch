# Nuclei U-Net backend benchmark

This example trains a small 2D U-Net for cell nuclei segmentation with the same training script across PyTorch backends on one machine. It reports validation Dice beside training throughput to verify that the faster backend also learned.

The data is image set BBBC038v1 (the 2018 Data Science Bowl nuclei set), licence CC0: 670 images split by image id into 533 training and 137 validation. Citation: "We used image set BBBC038v1, available from the Broad Bioimage Benchmark Collection [Caicedo et al., Nature Methods, 2019]."

## Prepare the data

Download the archive (83 MB), pack it into one tensor file, and register the `bbbc038` alias. `prepare.py` needs `torch` and `torchvision` and takes a few minutes to read about 30,000 mask files; `train.py` needs `torch` only. On Ubuntu, use `python3` for scripts run directly outside an active virtual environment; on Windows, a path such as `D:/data/bbbc038` works the same way.

```bash
python prepare.py ~/data/bbbc038 ~/data/bbbc038/bbbc038_256.pt --download
tt config set datasets.bbbc038 ~/data/bbbc038/bbbc038_256.pt --global
```

## Run on each backend

Configure each backend environment once ([docs/environments.md](../../docs/environments.md)), then run three seeds per backend (`directml` is Windows only; on Linux, compare against `cuda`, `rocm` or `cpu`):

```bash
tt run --backend rocm -- python train.py seed=0
tt run --backend rocm -- python train.py seed=1
tt run --backend rocm -- python train.py seed=2

tt run --backend cpu -- python train.py seed=0      # or cuda on Linux, directml on Windows
tt run --backend cpu -- python train.py seed=1
tt run --backend cpu -- python train.py seed=2
```

For a quick wiring check, `python train.py epochs=2 limit=96 base=8` runs in under a minute on a CPU.

## When batch normalisation fails on the GPU

Some ROCm builds fail to compile the vendor batch-normalisation kernel for a card and stop on the first forward pass with `miopenStatusUnknownError` ([docs/environments.md](../../docs/environments.md)). `train_native_bn.py` runs the same training using PyTorch's own batch-normalisation kernel while convolutions stay in the vendor library:

```bash
tt run --backend rocm -- python train_native_bn.py seed=0
```

On a Radeon RX 5700 XT under Windows (ROCm 10.1.0), `train.py` failed this way on 256-pixel images while `train_native_bn.py` trained: its forward pass matched the CPU within 2e-6 on a small network, and one run reached validation Dice 0.89 after seven epochs at 23 images per second before cut-off. No full run has finished on that setup.

## Analyse a run

`analysis_spec.py` tells `tt analyze` how to rebuild the model: the segmentation factory plus the two image kinds, layer names, what patching undoes, and steering direction ([docs/analysis-spec.md](../../docs/analysis-spec.md)).

```bash
tt analyze RUN --check                              # which analyses it provides for, and what it chose
tt analyze RUN --what probe,dead_units,attribution  # from this folder
```

## Search for a learning rate

The script honours an epoch budget and has a schedule that can be cut, so it supports staged search ([docs/search.md](../../docs/search.md)):

```bash
tt sweep noise --seeds 3 --metric val/dice -- python train.py schedule=constant_cooldown epochs=6
tt sweep --grid lr=3e-4,1e-3,3e-3,1e-2 --cuts 2,4 --keep 2,1 --metric val/dice --mode max \
         --noise NAME -- python train.py schedule=constant_cooldown epochs=6
```

`schedule=constant_cooldown` holds the learning rate then lowers it over the final `cooldown` share of steps; `data_share=0.25` samples a fresh random quarter of training images each epoch; `polarity=dark_background` inverts bright-background images; `record_activations=64` saves per-block activations on 64 validation images each epoch for M-PHATE. All four defaults leave the benchmark unchanged.

## Read the result

Print the Markdown summary and provenance comparison:

```bash
python summarize.py RUN1 RUN2 ...
tt compare RUN1 RUN2 ...
```

## The protocol

1. Hold fixed the prepared data file and content fingerprint, deterministic id-hash split, training configuration, per-run seed, and one git commit with a clean working tree.
2. Run three seeds per backend (`0`, `1`, and `2`).
3. Exclude the first epoch from throughput; report median `train/images_per_s` over later epochs.
4. Require `summarize.py` and `tt compare` to show no cautions unless explicitly named and accepted.
5. State the GPU card, driver version, framework build, and OS beside any reported number.
6. When environments differ in PyTorch version, state that the comparison covers two whole setups, not two backends alone.

## Results

Card: `...` | Driver: `...` | Framework build: `...` | OS: `...`

| Run | Backend | Framework | Device | Epochs | Final val/dice | Best val/dice | Median train/images_per_s | Profiled step (ms) | Compute share | Wall step (ms) | Peak GPU memory | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | | | | | |
| | | | | | | | | | | | | |

No result is published until it has been reproduced on a second machine.

## What this does not show

This benchmark covers one model, one dataset, and one image size. Throughput on other workloads will differ.
