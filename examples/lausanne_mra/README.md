# Aneurysms in TOF-MRA: a tracked 3D U-Net on the Lausanne cohort

This example trains a small 3D U-Net to find unruptured intracranial aneurysms in time-of-flight MR angiography, launches it on a Google Colab GPU from a Linux machine, and follows it from home with `tt pull`. It is the volumetric companion of [`nuclei_unet`](../nuclei_unet/) (a 2D U-Net) and [`vessel_3d`](../vessel_3d/) (3D classification of small vessel crops).

**Nothing here has been run on Colab yet.** The scripts are tested offline, on the CPU, against small synthetic scans and a stand-in for the bucket (see `tests/test_example_lausanne.py`). The first real run is still to come, and the figures under "What to expect" are estimates. Not yet run at all: the real bucket and its files, a real scan or mask, training on a GPU, mixed precision on CUDA, Google's Colab tool, `colab ssh`, the live pull (with or without `--identity`) and `tt export` of these runs.

## The data

The Lausanne TOF-MRA Aneurysm Cohort, OpenNeuro `ds003949`, version 1.0.0, DOI 10.18112/openneuro.ds003949.v1.0.0. Licence: CC0. That is the release described here; `prepare.py` fetches whatever the bucket holds under `ds003949/` when it runs, records the DOI it finds in `meta.json`, and warns if it is not this one. 284 subjects in 296 scanning sessions: 157 patients with 198 unruptured aneurysms, and 127 controls, scanned at 3 T and 1.5 T on several Siemens and Philips machines. Each scan has a raw angiogram; each aneurysm has a mask of its own under `derivatives/manual_masks` (`desc-Lesion_N_mask`, up to four per scan), on the angiogram's grid.

Cite it as: Di Noto T., Marie G., Tourbier S., Alemán-Gómez Y., Esteban O., Saliou G., Bach Cuadra M., Hagmann P., Richiardi J. "Towards automated brain aneurysm detection in TOF-MRA: open data, weak labels, and anatomical knowledge". Neuroinformatics, 2022, doi 10.1007/s12021-022-09597-0 (preprint arXiv:2103.06168).

Things the data does not say, which the scripts check at run time instead of assuming:

- Whether a mask is a sphere drawn around the aneurysm (a weak label; the paper says 246 of the 284 subjects were labelled so) or an outline traced voxel by voxel (38 subjects). No file says which. `prepare.py` compares each mask with the solid ellipsoid of the same centre and spread and records how many look like spheres (`sphere_like_masks` in `meta.json`). Masks of a few voxels cannot be told apart this way.
- Voxel sizes, matrix sizes and intensity ranges. They differ between scanners and are read from each NIfTI header (never from the JSON sidecars, whose `SpacingBetweenSlices` is not a spacing). A mask whose grid differs from its angiogram's stops the run before anything is cut, and so do a voxel size outside 0.05 to 10 mm and a grid of more than 2^29 voxels, as read or once resampled. A file is decompressed only as far as its header says the image goes.
- That every patient has a mask (one does not) and that no control has one. A patient scan without a mask is left out and listed in `meta.json`; a control with a mask, a subject missing from `participants.tsv`, or a subject listed as both patient and control stops the run with a message.
- The licence: if `dataset_description.json` says anything other than CC0, `prepare.py` prints a warning and records what it says.

## What the example does

`prepare.py` lists the bucket (`https://s3.amazonaws.com/openneuro.org`, prefix `ds003949/`) and fetches only the raw angiograms, the lesion masks, `participants.tsv` and `dataset_description.json`: never the T1 scans or the other derivatives (about 200 GB in all). Four downloads run at a time (`--connections`), a file already on disk at its listed size is skipped, a short or failed download is tried again, and a file whose MD5 does not match the listing's ETag is refused where the ETag is a plain MD5 (a multipart upload's is not, and such a file is checked by its size only). A response is never read past the size the listing gives, and a redirect is followed only to the bucket's own host over https. Every key must lie under the prefix and must not contain `..`. It then:

1. splits by **subject**, from a hash of the subject id (`--split 0.7,0.15,0.15`, `--salt`), so the scans of a person who was scanned twice stay on one side, and checks that no subject is on two sides;
2. resamples every scan to one voxel size, by default the median of the scans' own (`--spacing median`, or `x,y,z` in mm);
3. scales each scan's intensities between its 0.5th and 99.9th percentiles to 0..255;
4. cuts 64-voxel patches (`--patch`) from training and validation scans: 4 around each lesion (`--positives`), offset by up to a quarter of a patch, and 8 per scan away from every lesion (`--negatives`, `--margin`), half of them centred on the brightest voxels (the vessels, where a false alarm is likeliest), from patients and controls alike;
5. keeps the test scans whole, for the final detection;
6. writes `patches.npz` (bytes, masks packed to bits, the subject and scan of every patch), `meta.json` (counts per split, the subjects on each side, what was left out and why) and `test/`, and prints the counts.

`--limit N` keeps N subjects, taken in turn from each split and group, for a quick pass.

`train.py` trains a 3D U-Net (three poolings, `base=16`, group normalisation so that nothing depends on the batch size) with Dice plus cross-entropy, random flips on every axis, and mixed precision when asked for with `amp=true` (off by default; `job.py` asks for it on CUDA, where a T4 gets float16 with a gradient scaler; a run records `amp_unavailable` when the backend cannot give it). It makes the tracker calls the nuclei example makes: settings on the command line, `seed_everything`, `select_device`, the pre-flight memory check, declared task and metrics, `timed` and `phase`, a checkpoint each epoch keeping only the last and the best (`keep_last=1`), `tt stop` honoured at a step and at the end of an epoch, and a resume that restores the shuffle and flip generators.

Each epoch it scores the validation patches: `val/dice` on the patches with a lesion, `val/false_alarm_rate` on those without (a patch holding a connected region of `min_voxels` or more voxels above the threshold, what the final detection would call a candidate), and `val/score`, the mean Dice times the share of lesion-free patches left quiet, which chooses the epoch. A model that finds nothing scores 0 on it, so an empty epoch is never chosen over one that finds something. At the end it reloads the weights of the best `val/score`, runs a sliding window over the whole test scans (windows of air are skipped), finds connected regions without scipy, and records:

- `test/lesion_sensitivity`: the share of lesions with a region whose centre lies within the lesion's largest extent of the lesion's centre (the paper's rule);
- `test/subject_sensitivity`: the share of patients with at least one lesion found;
- `test/fp_per_subject`: regions that found no lesion, per test subject;
- `test/subject_auc`: ROC AUC of each subject's highest probability anywhere, patients against controls;
- `test/patients_below_threshold` and `test/controls_below_threshold`: the patients and controls with no voxel above `threshold`, of `test/patients` patients and `test/subjects` subjects. The AUC still ranks them, on probabilities the detection never acts on, so when they are many, much of the AUC is the order of values that may differ only in the third decimal.

The per-subject results, each region with its centre, size and probability, are kept as the run's `test_subjects.json` artefact. A run that stops before its last epoch (by `tt stop`, or at a search's epoch budget) skips the test and says so.

## Run it on Colab from Ubuntu

Google's Colab command-line tool runs on Linux and macOS. Once, on that machine:

```bash
git clone REPOSITORY_URL reapoch && cd reapoch     # this repository
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv, if it is not installed
uv tool install google-colab-cli
colab sessions                  # prints a link: sign in with your Google account, paste the code back
uv tool install .               # tt on this machine, for the live pull (or pip install -e .)
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519   # the key `colab ssh` uses for the pull
```

For another key, pass `--identity PATH` to the driver or set `REAPOCH_COLAB_KEY=PATH`; only the path is handed on, to `tt pull`.

Then a quick pass (six subjects, two epochs, a smaller model), and the run itself:

```bash
bash examples/lausanne_mra/colab.sh --quick
bash examples/lausanne_mra/colab.sh                    # every subject, 40 epochs, seed 0, on a T4
bash examples/lausanne_mra/colab.sh --seeds 0,1,2      # three seeds, one after another
bash examples/lausanne_mra/colab.sh --gpu L4 --epochs 60
```

The driver builds a wheel of this checkout, creates the session `reapoch-lausanne`, uploads the wheel, this folder's `.py`, `.md` and `.sh` files and a settings file, and runs `job.py` there: `prepare.py` with `--download`, then `tt run --backend cuda --name lausanne-seedN -- python train.py ...` for each seed, then `tt export` of each run. While it trains, `tt pull --follow` copies the runs into your local store over `colab ssh` (`--no-follow` turns that off); afterwards a last pull, which also brings the checkpoints home (the last epoch's and the best), and `lausanne-results-<date>.zip` with the bundles (checkpoints included), `prepared-meta.json` and a step summary. The session is **always stopped at the end**, also when a step fails, on Ctrl+C, or when the job has sent no line for five minutes (the Colab tool can lose its connection and then wait for ever; `REAPOCH_JOB_SILENCE` sets the seconds); if the driver is killed outright, run `colab stop -s reapoch-lausanne`. The driver reads, stores and sends no credential: the Colab tool keeps its own sign-in and `colab ssh` its own key (or the one named with `--identity`, whose path alone the driver passes on).

Before building the wheel, the driver reads the checkout's full Git commit hash and whether its
working tree has uncommitted changes or non-ignored untracked files. Only the hash and dirty flag
are sent as code provenance. The run records them with `provenance.code.source` set to `launcher`
when the training machine has no checkout. The driver omits both settings when Git or the checkout
is unavailable.

At home:

```bash
tt ls                                   # the runs, marked @colab
tt show lausanne-seed0
tt compare lausanne-seed0 lausanne-seed1 lausanne-seed2
tt serve                                # the dashboard
```

Without the live pull, unzip the results and `tt import` each `bundles/*.ttrun.zip`.

## Run it elsewhere

```bash
python prepare.py DATA/raw DATA/prepared --download --limit 6
tt run --backend cuda -- python train.py data=DATA/prepared amp=true
tt run --backend cpu -- python train.py data=DATA/prepared epochs=2 base=4 threads=4
```

`prepare.py` needs numpy; `train.py` needs torch and numpy. `test=false` skips the final detection (for a search), `limit=N` trains on N patches, and `threshold`, `min_voxels`, `connectivity`, `overlap` and `skip_below` set the detection.

## What to expect (estimates, not measurements)

All of these are estimates from the dataset's listing and from the size of the model; none has been measured. The GPU figures come from the activations the model keeps for the backward pass (about 0.9 to 1.2 GB in float32 at `base=8`, batch 8, and twice that at `base=16`), plus the CUDA context; the pre-flight comparison of the first run will record the real figure.

| | Quick pass (`--quick`) | Full run, one seed |
| --- | --- | --- |
| Download | about 0.2 GB | about 10 GB (296 angiograms, median 31 MB; `prepare.py` prints the exact figure first) |
| Disk on Colab | under 1 GB | about 12 to 15 GB of the session's ~80 GB |
| System memory | under 2 GB | peaks of 3 to 4 GB while cutting the largest scans, ~1 GB of patches while training |
| GPU memory | about 1 to 1.5 GB | 2 to 4 GB on a T4 with mixed precision |
| Time | about 10 to 15 minutes | 1.5 to 3 hours: download 5 to 20 min, cutting 25 to 75 min, training 20 to 40 min, test 10 to 45 min |

Each further seed adds the training and the test, not the download or the cutting. A free Colab session can end before a long job does; the runs pulled so far stay in your store, and the job can be started again (files already downloaded are skipped only within the same session, since the session's disk goes with it).

## What this does not show

- **No clinical claim.** This is an example of tracked training on a public dataset, not a tool for reading scans.
- **Weak labels.** Most masks are probably spheres around the aneurysm, so Dice against them measures agreement with a sphere, not with the aneurysm's wall. The detection metrics depend less on this than Dice does.
- **One split, not the paper's cross-validation.** The paper used five folds of the weakly labelled subjects, always added the voxel-wise ones to training, pre-trained on another dataset and restricted inference to anatomically plausible places. Here there is one hash split by subject and a sliding window over the whole scan; the numbers are not comparable with the paper's (about 80 per cent sensitivity at about one false positive per patient).
- **Small test set.** About 15 per cent of the subjects, some 20 patients: a sensitivity moves by several points from seed to seed or split to split.
- **Raw intensities.** No skull stripping and no bias-field correction (the dataset ships both as derivatives; they are not used), so the model sees the scanner's inhomogeneity.
- One threshold. There is no FROC curve, only the operating point of `threshold`.

## Files

- `prepare.py`: download, split, resampling, patches.
- `nifti1.py`: a NIfTI-1 reader and writer with the standard library and numpy only.
- `train.py`: model, training, validation, final detection.
- `job.py`: the steps run on Colab (standard library only).
- `colab.sh`: the driver, run on Linux or macOS.
