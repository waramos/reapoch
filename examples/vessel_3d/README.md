# Vessel segments in 3D: a pretrained start against random weights

This example asks one question on a small public dataset: does a 3D classifier do better when it starts from a 2D ImageNet checkpoint than when it starts from random weights? The model is a ResNet-18 whose 2D kernels are applied in the three planes of a volume (ACS convolutions, Yang et al., 2021), so a 2D checkpoint's weights fit it unchanged.

The data is VesselMNIST3D from MedMNIST v2: 1,909 voxelised vessel segments from the IntrA collection, 215 of them with an aneurysm, split 1,335 / 191 / 382, licence CC BY 4.0. Cite it as: Yang et al., "MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification", Scientific Data, 2023. The files are on Zenodo, record 10519652: `vesselmnist3d.npz` (28 voxels a side, 0.4 MB) and `vesselmnist3d_64.npz` (64 voxels, 2.7 MB).

## Run it

`train.py` needs `torch` and `numpy`. `weights=` takes a safetensors file of a 2D ResNet-18 with torchvision's layer names, for example the `model.safetensors` of `timm/resnet18.a1_in1k` (Apache-2.0). The script reads that file itself and needs no extra package.

```bash
tt run --backend cpu -- python train.py data=DATA/vesselmnist3d.npz seed=0
tt run --backend cpu -- python train.py data=DATA/vesselmnist3d.npz seed=0 weights=WEIGHTS/model.safetensors source=timm/resnet18.a1_in1k
```

`threads=4` caps the processor threads of a run, and `checkpoint_every=10` saves a checkpoint (about 135 MB) every tenth epoch and at the end instead of every epoch. At 28 voxels a run of 30 epochs takes about ten minutes on four threads of a desktop processor.

The run declares `val/auc` as its metric. The epoch it reports is chosen on validation AUC alone, and the test figures of that epoch are carried along, never used to choose. It records the starting checkpoint in the run's lineage and keeps the test scores as an artefact.

## Read the result

```bash
python summarize.py STORE_DIR figure.png            # a table, and one figure with three panels
tt compare RUN1 RUN2 ...
```

`summarize.py` needs `matplotlib`. It reads finished runs of one group straight from the store and changes nothing.

## What the first runs showed

One seed per arm, 28 voxels, 30 epochs, on a CPU:

| Start | Chosen epoch | Validation AUC | Test AUC | Test accuracy |
| --- | --- | --- | --- | --- |
| Random weights | 19 | 0.936 | 0.917 | 0.908 |
| `timm/resnet18.a1_in1k` | 30 | 0.884 | 0.840 | 0.872 |

The prediction written before the runs said the pretrained start would lead, and it did not. One seed shows a direction and no more: two further seeds per arm are still to run. The published test AUC for a ResNet-18 with ACS convolutions on this dataset is 0.930, from 100 epochs with a stem that keeps more of the 28-voxel resolution than the ImageNet stem used here.

## What this does not show

- Each sample is the shape of a vessel segment, not a scan. A result here says nothing about detecting aneurysms in angiography.
- The test split holds 43 positives, so a test AUC moves by a few hundredths from seed to seed.
- The dataset's paper gives a random split and does not say that segments cut from one vessel model stay on one side of it, so scores may be flattered.
- Both arms use one learning rate. A pretrained start often wants a lower one, and that has not been tried.
