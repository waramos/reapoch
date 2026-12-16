# Vessel segments in 3D: a pretrained start against random weights

This example asks, on a small public dataset, whether a 3D classifier improves when started from a 2D ImageNet checkpoint rather than random weights. The model is a ResNet-18 whose 2D kernels are applied across the three volume planes (ACS convolutions, Yang et al., 2021), so 2D weights load unchanged.

The data is VesselMNIST3D (licence CC BY 4.0) from MedMNIST v2: 1,909 voxelised vessel segments from IntrA, 215 with an aneurysm, split 1,335 / 191 / 382. Cite: Yang et al., "MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification", Scientific Data, 2023. Files are on Zenodo record 10519652: `vesselmnist3d.npz` (28 voxels a side, 0.4 MB) and `vesselmnist3d_64.npz` (64 voxels, 2.7 MB).

## Run it

`train.py` needs `torch` and `numpy`. `weights=` takes a safetensors file of a 2D ResNet-18 using torchvision's layer names (for example `model.safetensors` of `timm/resnet18.a1_in1k`, Apache-2.0); `train.py` reads it directly with no extra package.

```bash
tt run --backend cpu -- python train.py data=DATA/vesselmnist3d.npz seed=0
tt run --backend cpu -- python train.py data=DATA/vesselmnist3d.npz seed=0 weights=WEIGHTS/model.safetensors source=timm/resnet18.a1_in1k
```

`threads=4` caps CPU threads; `checkpoint_every=10` saves checkpoints (about 135 MB each) every tenth epoch and at the end instead of every epoch. At 28 voxels, 30 epochs take about ten minutes on four desktop CPU threads.

The declared metric is `val/auc`. The reported epoch is chosen on validation AUC alone, carrying its test figures along without using them to choose. The run records the starting checkpoint in lineage and keeps test scores as an artefact.

## Read the result

```bash
python summarize.py STORE_DIR figure.png            # a table, and one figure with three panels
tt compare RUN1 RUN2 ...
```

`summarize.py` needs `matplotlib`; it reads finished runs of one group read-only from the store.

## What the first runs showed

One seed per arm, 28 voxels, 30 epochs, on a CPU:

| Start | Chosen epoch | Validation AUC | Test AUC | Test accuracy |
| --- | --- | --- | --- | --- |
| Random weights | 19 | 0.936 | 0.917 | 0.908 |
| `timm/resnet18.a1_in1k` | 30 | 0.884 | 0.840 | 0.872 |

The prediction written before the runs was that the pretrained start would lead; it did not. One seed shows only a direction; two further seeds per arm remain to run. The published test AUC for a ResNet-18 with ACS convolutions on this dataset is 0.930, from 100 epochs with a stem that preserves more 28-voxel resolution than the ImageNet stem used here.

## What this does not show

- Each sample is a vessel segment shape, not a scan, so results say nothing about detecting aneurysms in angiography.
- The test split holds 43 positives, so test AUC varies by a few hundredths across seeds.
- The dataset paper uses a random split without stating whether segments from one vessel model stay on one side, so scores may be flattered.
- Both arms share one learning rate; a pretrained start often wants a lower one, which has not been tried.
