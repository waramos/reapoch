# Nuclei U-Net backend benchmark

This example trains a small 2D U-Net for cell nuclei segmentation using the same training script across multiple PyTorch backends on one machine. It reports validation Dice beside training throughput so a reader can verify that the faster backend also learned.

The data is image set BBBC038v1 (the 2018 Data Science Bowl nuclei set), licence CC0: 670 images, split by image id into 533 for training and 137 for validation. Its recommended citation: "We used image set BBBC038v1, available from the Broad Bioimage Benchmark Collection [Caicedo et al., Nature Methods, 2019]."

## Prepare the data

Download the archive (83 MB) and pack it into one tensor file, then register the `bbbc038` alias. `prepare.py` needs `torch` and `torchvision`; it reads about 30,000 mask files, which takes a few minutes. `train.py` needs `torch` only. On Ubuntu, run `python3` instead of `python` when running scripts directly outside an active virtual environment. On Windows, a path such as `D:/data/bbbc038` works the same way.

```bash
python prepare.py ~/data/bbbc038 ~/data/bbbc038/bbbc038_256.pt --download
tt config set datasets.bbbc038 ~/data/bbbc038/bbbc038_256.pt --global
```

## Run on each backend

Configure each backend's environment once before running benchmarks (see [docs/environments.md](../../docs/environments.md)). Then run three seeds per backend (`directml` is Windows only; on Linux, compare against `cuda`, `rocm` or `cpu`):

```bash
tt run --backend rocm -- python train.py seed=0
tt run --backend rocm -- python train.py seed=1
tt run --backend rocm -- python train.py seed=2

tt run --backend cpu -- python train.py seed=0      # or cuda on Linux, directml on Windows
tt run --backend cpu -- python train.py seed=1
tt run --backend cpu -- python train.py seed=2
```

For a quick check that everything is wired up, `python train.py epochs=2 limit=96 base=8` runs in under a minute on a CPU.

## When batch normalisation fails on the GPU

Some ROCm builds cannot compile the vendor library's batch-normalisation kernel for a card, and the first forward pass then stops with `miopenStatusUnknownError` ([docs/environments.md](../../docs/environments.md)). `train_native_bn.py` runs the same training with that one layer computed by PyTorch's own kernel, and convolutions still go through the vendor library:

```bash
tt run --backend rocm -- python train_native_bn.py seed=0
```

On a Radeon RX 5700 XT under Windows, with a ROCm 10.1.0 build, the plain script failed this way on 256-pixel images and the wrapper trained: its forward pass matched the CPU to within 2e-6 on a small network, and one run reached a validation Dice of 0.89 after seven epochs at 23 images per second before it was cut off. No full run has finished on that setup.

## Analyse a run

`analysis_spec.py` in this folder tells `tt analyze` how to rebuild the model. It is the segmentation factory with the four things only this project knows: the two kinds of image, the layers, what patching undoes and which way steering goes ([docs/analysis-spec.md](../../docs/analysis-spec.md)).

```bash
tt analyze RUN --check                              # which analyses it provides for, and what it chose
tt analyze RUN --what probe,dead_units,attribution  # from this folder
```

## Search for a learning rate

The script honours an epoch budget and has a schedule that can be cut, so it can be searched in stages ([docs/search.md](../../docs/search.md)):

```bash
tt sweep noise --seeds 3 --metric val/dice -- python train.py schedule=constant_cooldown epochs=6
tt sweep --grid lr=3e-4,1e-3,3e-3,1e-2 --cuts 2,4 --keep 2,1 --metric val/dice --mode max \
         --noise NAME -- python train.py schedule=constant_cooldown epochs=6
```

`schedule=constant_cooldown` holds the learning rate and lowers it over the last `cooldown` share of the steps; `data_share=0.25` makes an epoch a fresh random quarter of the training images; `polarity=dark_background` inverts images with a bright background; `record_activations=64` saves what 64 validation images do to each block every epoch, for M-PHATE. The defaults of all four leave the benchmark below as it was.

## Read the result

Print the Markdown summary and inspect the full provenance comparison:

```bash
python summarize.py RUN1 RUN2 ...
tt compare RUN1 RUN2 ...
```

## The protocol

1. Hold fixed the prepared data file and its content fingerprint, the deterministic id-hash split, all training configuration values, the per-run seed, and a single git commit with a clean working tree.
2. Run three seeds per backend (`0`, `1`, and `2`).
3. Exclude the first epoch from throughput; report the median `train/images_per_s` over epochs after the first.
4. Require `summarize.py` and `tt compare` to show no cautions other than ones the reader explicitly names and accepts.
5. State the GPU card, driver version, framework build, and operating system beside any reported number.
6. When the two environments hold different PyTorch versions, state that the comparison is between two whole setups, not two backends alone.

## Results

Card: `...` | Driver: `...` | Framework build: `...` | OS: `...`

| Run | Backend | Framework | Device | Epochs | Final val/dice | Best val/dice | Median train/images_per_s | Profiled step (ms) | Compute share | Wall step (ms) | Peak GPU memory | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | | | | | |
| | | | | | | | | | | | | |

No result is published until it has been reproduced on a second machine.

## What this does not show

This benchmark covers one model, one dataset, and one image size. Throughput on other workloads will differ.
