# Aneurysms in TOF-MRA: a tracked 3D U-Net on the Lausanne cohort

This example trains a small 3D U-Net for unruptured intracranial aneurysms in time-of-flight MR angiography on a Google Colab GPU, launched from Linux and followed from home with `tt pull`. It is the volumetric companion to [`nuclei_unet`](../nuclei_unet/) (2D U-Net) and [`vessel_3d`](../vessel_3d/) (3D vessel-crop classification).

**Two full runs exist**, both on a Colab T4, seed 0, 40 epochs: the first run, and a retrained run with random per-epoch lesion crops, more lesion-free patches, and a low starting output bias ("What the example does").

- **First run and rescoring**: saved weights were rescored in a second T4 session with both aggregates ("The two aggregates"). On test scans, `mean` found 1 of 28 lesions; `centre` (now the default) found 20 of 28 with about 14 false positives a subject, not a usable detector.
- **Retrained run**: on whole validation scans it found 28 of 35 lesions at 7.64 false positives a subject (down from 15.09), still not a usable detector at default settings ("The retrained run").
- **Tests and untested paths**: beyond the three Colab sessions above, the scripts are tested offline on the CPU (`tests/test_example_lausanne.py`), against small synthetic scans and a bucket stand-in. In the full run, CUDA mixed precision, live `tt pull` via `colab ssh` with `--identity`, and `tt export` ran; live pull without `--identity` has not been tried. In the scoring session, CUDA mixed precision and live pull ran, but Colab refused the last pull; the driver's retry and cleanup logic ("Run it on Colab from Ubuntu") is tested only against a stand-in for `colab`. Under "What to expect", only the `--score` row holds measured figures; the others are pre-run estimates.

## The data

The Lausanne TOF-MRA Aneurysm Cohort, OpenNeuro `ds003949`, version 1.0.0, DOI 10.18112/openneuro.ds003949.v1.0.0, licence CC0, the release described here (`prepare.py` fetches whatever `ds003949/` holds when it runs, records the DOI it finds in `meta.json`, and warns if it differs). 284 subjects across 296 scanning sessions: 157 patients with 198 unruptured aneurysms, and 127 controls, scanned at 3 T and 1.5 T on Siemens and Philips scanners. Each scan has a raw angiogram and per-aneurysm masks under `derivatives/manual_masks` (`desc-Lesion_N_mask`, up to four per scan) on the angiogram's grid.

Cite it as: Di Noto T., Marie G., Tourbier S., Alemán-Gómez Y., Esteban O., Saliou G., Bach Cuadra M., Hagmann P., Richiardi J. "Towards automated brain aneurysm detection in TOF-MRA: open data, weak labels, and anatomical knowledge". Neuroinformatics, 2022, doi 10.1007/s12021-022-09597-0 (preprint arXiv:2103.06168).

Run-time checks instead of assumptions:

- **Mask type**: masks are either spheres around the aneurysm (a weak label; 246 of 284 subjects in the paper) or voxel-wise outlines (38 subjects). No file states which, so `prepare.py` compares each mask to the solid ellipsoid of equal centre and spread and logs sphere-like counts (`sphere_like_masks` in `meta.json`). Masks of a few voxels cannot be told apart this way.
- **Headers and geometry**: voxel sizes, matrix sizes, and intensity ranges differ between scanners and are read from each NIfTI header (never JSON sidecars, whose `SpacingBetweenSlices` is not a spacing). A mismatched mask grid, voxel size outside 0.05 to 10 mm, or grid over 2^29 voxels (as read or after resampling) stops the run before anything is cut. Decompression stops where the header says the image ends.
- **Cohort consistency**: one patient has no mask; any patient scan without one is excluded and listed in `meta.json`. A control with a mask, missing subject in `participants.tsv`, or subject listed as both patient and control stops the run with a message.
- **Licence**: anything other than CC0 in `dataset_description.json` prints a warning and is recorded.

## What the example does

`prepare.py` lists `https://s3.amazonaws.com/openneuro.org` under `ds003949/` and fetches only raw angiograms, lesion masks, `participants.tsv`, and `dataset_description.json`, skipping T1 scans and other derivatives (about 200 GB in all). Four downloads run at a time (`--connections`), existing files of the listed size are skipped, short or failed downloads retry, plain MD5 ETags are verified (multipart ETags check size only), responses stop at listed sizes, redirects stay on the bucket host over https, and keys outside the prefix or with `..` are rejected. It then:

1. splits by **subject** via a hash of subject id (`--split 0.7,0.15,0.15`, `--salt`), keeping repeat scans on one side and verifying disjoint splits;
2. resamples scans to one voxel size, by default the median across scans (`--spacing median`, or `x,y,z` in mm);
3. scales each scan's intensities between its 0.5th and 99.9th percentiles to 0..255;
4. takes from each training scan one **block** per lesion, a cube of twice the patch size (128 voxels for the default `--patch 64`) centred on the lesion's anchor voxel (lesion voxel nearest its centre), zero-padded at edges, with its mask; and up to 24 lesion-free 64-voxel patches (`--negatives`), `--margin` voxels clear of lesions, half centred on brightest voxels (vessels, where false alarms are likeliest), from patients and controls alike (`train.py` cuts lesion patches from blocks each epoch);
5. cuts fixed 64-voxel validation patches (identical each epoch for model selection): 4 around each lesion (`--positives`), anchor voxel anywhere outside a border of 4 voxels (`--edge`), and up to 8 lesion-free ones (`--val-negatives`);
6. keeps test scans whole for final detection;
7. writes `patches.npz` (uint8 blocks and patches, bit-packed masks, the subject and scan of each), `meta.json` (settings, split counts, subjects on each side, what was left out and why), and `test/`, and prints counts.

`--limit N` keeps N subjects across splits and groups for a quick pass. `--val-scans` also saves whole validation scans under `val/` (`val_files` in `meta.json`). `--scans-only` writes whole validation and test scans only for `score.py`, skipping patch cutting and training scans (still reading all headers for the median spacing); `train.py` refuses `--scans-only` folders. Both `train.py` and `score.py` refuse format 1 folders (without blocks) and say to prepare the data again.

`train.py` trains a 3D U-Net (three poolings, `base=16`, group normalisation so batch size does not affect normalisation) with Dice plus cross-entropy, random 3-axis flips, and optional mixed precision (`amp=true`, off by default; `job.py` enables it on CUDA where a T4 uses float16 with a gradient scaler; a run records `amp_unavailable` if unsupported). It follows the nuclei example's tracker calls: CLI settings, `seed_everything`, `select_device`, pre-flight memory check, declared task and metrics, `timed` and `phase`, per-epoch checkpoints keeping only last and best (`keep_last=1`), `tt stop` checks per step and epoch, and resume restoring shuffle, flip, and crop RNG states.

Each epoch cuts `positives=4` random crops from each training lesion block, anchor voxel anywhere but the 4-voxel border, by the rule the validation patches use (`anchor_span` in `prepare.py`; masks come from the block so nearby lesions appear too), plus `negatives_per_positive=3` times as many unique lesion-free patches from the pool (or the whole pool if smaller).

On the full cohort (135 training lesions in 206 training scans), that is 540 crops and 1,620 of up to 4,944 lesion-free patches: an epoch of 2,160 patches, about what it was, while a run sees three times as many lesion-free patches as before. The crops and the draw use a generator of their own, saved in every checkpoint, so a resumed run cuts what an uninterrupted one would. Output bias starts at log-odds of `prior=0.01` (`prior=0.5` is zero; `score.py` has no `prior`: saved weights bring their own bias).

Why these changes: the first full run trained on 4 fixed patches a lesion, always within a quarter-patch of centre, so the model learnt to answer only near patch centres ("The two aggregates"). Its "yes" was one value, 0.7536, exactly the sigmoid of its learnt output bias, 1.118: with all sixteen last features off it said "lesion", so anything not learnt as normal read as a lesion, and no threshold could rank its answers.

A low starting bias makes inactive features mean "no lesion" initially; keeping that through training was a hypothesis. In the one run trained this way, `model/head_bias` (logged each epoch) went from -4.60 to -4.95 and never back up, and false positives roughly halved ("The retrained run"). Because three changes ran together on one seed, that run does not show which of them did it.

Each epoch scores validation patches: `val/dice` on lesion patches, `val/false_alarm_rate` on lesion-free patches (any connected region of `min_voxels` or more above threshold), and `val/score` (mean Dice times quiet lesion-free share), which picks the best epoch without rewarding empty outputs. It also logs `val/lesion_peak` (mean peak probability inside validation lesions, which shows whether lesions answer before anything passes the threshold) and `model/head_bias` (the output layer's bias). When no epoch scores above 0, the final detection uses the last epoch's weights, not the first epoch's, which a tie would otherwise pick and which have hardly trained (printed and recorded in the `result` event).

After training, the best `val/score` checkpoint runs sliding-window detection (skipping air windows, finding connected regions without scipy) over whole validation scans when present (`prepare.py --val-scans`, used by `job.py`, logged as `val/lesion_sensitivity`, `val/fp_per_subject`, etc.) and then test scans. It is the code `score.py` runs, so one training run gives the validation figures a detection choice needs. Epoch selection still uses `val/score` (the patches) alone, and it stays the run's primary metric. For test (and validation) scans it records:

- `test/lesion_sensitivity`: share of lesions with a region whose centre lies within the lesion's largest extent of the lesion's centre (the paper's rule);
- `test/subject_sensitivity`: share of patients with at least one found lesion;
- `test/fp_per_subject`: non-lesion regions per test subject;
- `test/subject_auc`: ROC AUC of each subject's highest probability, patients against controls;
- `test/patients_below_threshold` and `test/controls_below_threshold`: subjects with no voxel above `threshold`, out of `test/patients` and `test/subjects` (AUC still ranks them on probabilities the detection never acts on, so when they are many, much of the AUC orders values that may differ only in the third decimal).

Per-subject results (each scan's shape in voxels and each region's centre, size, and probability) are kept as the run's `test_subjects.json` artefact (and `val_subjects.json`), with `aggregate`, `threshold`, `min_voxels`, `connectivity`, and `overlap` ("Score saved weights again"). Runs stopped early (`tt stop` or search epoch budget) skip testing and say so.

## Run it on Colab from Ubuntu

Google's Colab CLI runs on Linux and macOS. Once, on that machine:

```bash
git clone REPOSITORY_URL reapoch && cd reapoch     # this repository
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv, if it is not installed
uv tool install google-colab-cli
colab sessions                  # prints a link: sign in with your Google account, paste the code back
uv tool install .               # tt on this machine, for the live pull (or pip install -e .)
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519   # the key `colab ssh` uses for the pull
```

For another key, pass `--identity PATH` or set `REAPOCH_COLAB_KEY=PATH` (only the path goes to `tt pull`).

Quick pass (six subjects, two epochs, smaller model) and full runs:

```bash
bash examples/lausanne_mra/colab.sh --quick
bash examples/lausanne_mra/colab.sh                    # every subject, 40 epochs, seed 0, on a T4
bash examples/lausanne_mra/colab.sh --seeds 0,1,2      # three seeds, one after another
bash examples/lausanne_mra/colab.sh --gpu L4 --epochs 60
```

The driver builds a wheel of this checkout, creates `reapoch-lausanne`, uploads the wheel, this folder's `.py`, `.md`, and `.sh` files, and settings, then runs `job.py` there: `prepare.py` with `--download` and `--val-scans`, `tt run --backend cuda --name lausanne-seedN -- python train.py ...` per seed, and `tt export`. Meanwhile `tt pull --follow` copies runs home over `colab ssh` (`--no-follow` disables), followed by a final pull with checkpoints (last and best) and `lausanne-results-<date>.zip` (bundles with checkpoints, `prepared-meta.json`, step summary).

The session is **always stopped at the end**, on failure, on Ctrl+C, or after five minutes of silence (the Colab tool can lose its connection and then wait for ever; `REAPOCH_JOB_SILENCE` sets seconds; if the driver is killed outright, run `colab stop -s reapoch-lausanne`). The driver reads, stores and sends no credentials: `colab` keeps its own sign-in and `colab ssh` uses its own key (or `--identity` path).

The final pull is tried up to five times, 15 seconds apart (`REAPOCH_PULL_ATTEMPTS`, `REAPOCH_PULL_PAUSE`), reporting each prior failure. Slow timeouts do not retry, capping retries at attempts times pause (75 seconds default) so the runtime stays bounded. Colab allows one `colab ssh` session at a time, and refused the scoring session's final pull with "Already-active SSH session" although the follower had been stopped; whether something it started was still connected, or Colab had not yet let go, is not known. So the driver now stops the follower and what it started before the final pull (killing what refuses to stop), logging forced stops in `lausanne-results-<date>-follow.log`. If every attempt fails, partial runs remain in your store (`tt ls` may mark them stale), and the driver prints `tt import --force` commands that put the bundles in their place (a plain `tt import` refuses a run whose id is already in the store; replaced copies go to the trash).

Before building the wheel, the driver reads the full Git commit hash and dirty flag (uncommitted changes or non-ignored untracked files) and sends only those as code provenance; the run records them with `provenance.code.source` set to `launcher` when the training machine has no checkout. Both are omitted when Git or the checkout is unavailable.

At home:

```bash
tt ls                                   # the runs, marked @colab
tt show lausanne-seed0
tt compare lausanne-seed0 lausanne-seed1 lausanne-seed2
tt serve                                # the dashboard
```

Without live pull, unzip the results and `tt import` each `bundles/*.ttrun.zip`.

## Score saved weights again

`score.py` reruns final detection on saved weights without training (session length is under "What to expect"):

```bash
bash examples/lausanne_mra/colab.sh --score RUN_DIR/checkpoints/FILE.pt
bash examples/lausanne_mra/colab.sh --quick --score FILE.pt     # a few subjects, to see the path work
```

`--score` takes a pulled checkpoint and cannot be combined with `--seeds` or `--epochs`. The driver checks readability before starting, uploads it as `weights.pt` with its SHA-256, and sends only a `YYYYMMDD-HHMMSS-xxxx` run-id parent of `checkpoints/` (other folder names are withheld).

On Colab, `job.py` first runs a `weights` step: the file is there, its SHA-256 is the one sent, and `python score.py --probe` loads it and prints its epoch, so a wrong or damaged file stops the job before downloading or resampling data. It then runs `prepare.py --scans-only`, `tt run --name lausanne-score-<aggregate> -- python score.py ...` per aggregate (`lausanne-score-quick-<aggregate>` with `--quick` to keep names separate), and exports as for training.

A run keeps two checkpoints, the last epoch's and the best one's, named only by step. The epoch tested at the end is in the run's `result` event; compare it with the epoch printed by the `weights` step and `weights` event.

`score.py` infers model width and depth from the weights and records file SHA-256, source run id, checkpoint epoch, and stored validation figures. It scores whole validation scans (`val/lesion_sensitivity`, `val/fp_per_subject`, etc., `val_subjects.json`) when present, then test scans (`test/`, `test_subjects.json`).

With the source run's settings (such as `aggregate=mean` for the first full run), device, and chosen checkpoint, `score.py` reproduces the run's test figures; the other checkpoint differs. This is tested on the CPU with synthetic scans, and held the one time it was tried on a GPU, a Colab T4 under mixed precision, where `aggregate=mean` matched all 39 test subject records from the first full run exactly.

### The two aggregates

Half-window strides cover interior voxels with eight windows. `aggregate` combines them:

- `mean`: average across covering windows (skipped air windows count as 0).
- `centre` (the default): answer of the single window whose centre is nearest the voxel (0 if skipped as air).

`centre` exists because the first run placed every training lesion within a quarter-patch of centre, so a model could learn to fire only near patch centres: one of eight windows over a lesion may say yes and seven no, keeping `mean` below threshold however sure the one is.

Aggregate choice uses validation scans alone because first-run test figures (1 of 28 under `mean`) had been read before `centre` was written, and a choice made on them would make their figures an estimate chosen to look good; `score.py` therefore declares `val/lesion_sensitivity` its primary metric and reports test figures only as outcomes.

#### What was measured

One run, one seed, one Colab T4 scoring session: epoch 37 of the first full run (`20261127-083408-6sgo`, seed 0, best `val/score`), scored on whole scans with each aggregate (`lausanne-score-mean`, `20261127-215116-xzq2`, and `lausanne-score-centre`, `20261127-220007-o2ai`), validation first:

| Scans | Aggregate | Lesions found | False positives per subject | Subject AUC |
| --- | --- | --- | --- | --- |
| Validation (44 subjects, 35 lesions) | `mean` | 2 of 35 | 0.64 | 0.452 |
| Validation | `centre` | 27 of 35 | 15.09 | 0.503 |
| Test (39 subjects, 28 lesions) | `mean` | 1 of 28 | 0.38 | 0.582 |
| Test | `centre` | 20 of 28 | 13.79 | 0.522 |

Pre-session rule: `centre` becomes default if it beats `mean` on validation lesions, and above 5 false positives per validation subject means the scoring change alone is not a usable detector and the next step is training. Both held: 27 vs 2 lesions, and 15.09 false positives per validation subject.

- `centre` finds most lesions with about 14 to 15 false positives a subject; it is the default because `mean` hides model behaviour, not because the detector is good.
- Under `centre`, 43 of 44 validation subjects peak between 0.7536 and 0.7713: the answer is nearly two-valued, so the probability cannot rank subjects and no threshold can trade sensitivity for false positives.
- Next step: training with lesions anywhere in the patch (below).

### The retrained run

One run, seed 0, with the three changes above; epoch 23 of 40 chosen on `val/score`. Both models use `centre` at the default threshold 0.5 and minimum region 8 voxels:

| Scans | Model | Lesions found | False positives per subject | Subject AUC |
|---|---|---|---|---|
| Validation (44 subjects, 35 lesions) | first | 27 of 35 | 15.09 | 0.503 |
| Validation | retrained | 28 of 35 | 7.64 | 0.713 |
| Test (39 subjects, 28 lesions) | first | 20 of 28 | 13.79 | 0.522 |
| Test | retrained | 19 of 28 | 6.46 | 0.588 |

Pre-run bar on whole validation scans at default settings: "fixed" at 27 or more lesions with at most 5 false positives a subject; "progress" at no more than 7.5 with at most 3 lesions lost. Neither was met: 7.64 is 6 regions of 336 above the second bar.

- False positives fell in 40 of 44 validation subjects and 37 of 39 test subjects, equally in controls (12.6 to 6.2 per validation control).
- Drop came from large regions (200 voxels and more: 456 to 115 on validation). Regions under 100 voxels rose (141 to 175) and regions within 10 mm of the lower scan face rose (3 to 47), for unknown reasons.
- Lesions found did not change detectably (validation: 1 lost, 2 gained; test: 1 lost, none gained); with so few, a loss of several could not have been seen.
- Answers are no longer constant: first model peaked at 0.7536 in 649 of 691 validation regions; retrained peaks run from 0.67 to 1, crowded near 1 and uncalibrated (14 of 27 regions rounding to 1.0000 are false).
- Region size is the plainer handle: with `min_voxels=100` (chosen on validation), the retrained model finds 26 of 35 at 3.66 false positives per validation subject (and on test, as a report, 19 of 28 at 3.10). Default `min_voxels` is unchanged.
- Misses are outright: 6 of 7 validation misses and 7 of 9 test misses peak under 0.01 inside the lesion. Two validation scans have zero marks inside the head under either model (possible reading or windowing fault, uninvestigated).
- Subject AUC is not evidence of better ranking: 43 of 44 validation subjects peak between 0.9885 and 1, and on test its interval includes 0.5.
- The 35 validation records come from 20 patients (11 from one patient's three sessions), so they are not 35 independent lesions.

This is one seed and one run: seed variance is unmeasured, and test scans had been looked at before.

## Run it elsewhere

```bash
python prepare.py DATA/raw DATA/prepared --download --limit 6 --val-scans
tt run --backend cuda -- python train.py data=DATA/prepared amp=true
tt run --backend cpu -- python train.py data=DATA/prepared epochs=2 base=4 threads=4
python prepare.py DATA/raw DATA/scans --scans-only
tt run --backend cuda -- python score.py weights=FILE.pt data=DATA/scans aggregate=centre amp=true
```

`prepare.py` needs `numpy`; `train.py` and `score.py` need `torch` and `numpy`, with `prepare.py` and `nifti1.py` beside them. Without `--val-scans`, training scores only test scans at the end. For `train.py`: `test=false` (skips final detection, for a search), `limit=N` (about N patches an epoch, by training on only some lesion blocks), and `positives`, `negatives_per_positive` and `prior` (sampling and starting bias). For detection, in `train.py` and `score.py` alike: `threshold`, `min_voxels`, `connectivity`, `overlap`, `skip_below` and `aggregate`.

## What to expect

Apart from the last row, these are pre-first-run estimates from the dataset listing and model size, unmeasured and not updated from that run; adjustments for new sampling and whole validation scans are also estimates from arithmetic or last-row rates. GPU figures cover backward-pass activations (about 0.9 to 1.2 GB in float32 at `base=8`, batch 8; twice that at `base=16`) plus CUDA context; the first run's pre-flight comparison records the real figure.

| | Quick pass (`--quick`) | Full run, one seed |
| --- | --- | --- |
| Download | about 0.2 GB | about 10 GB (296 angiograms, median 31 MB; `prepare.py` prints exact figure) |
| Disk on Colab | under 1 GB | about 12 to 15 GB of ~80 GB; estimate some 2 GB more now for blocks, larger negative pool, and whole validation scans |
| System memory | under 2 GB | peaks of 3 to 4 GB cutting largest scans; estimates: blocks and patches reach 1.9 GB (about 0.8 GB before) plus the scan being cut, and their largest array, 1.4 GB, is held twice briefly on write; about 2 GB of blocks and patches while training, plus 0.3 GB for an epoch's crops |
| GPU memory | about 1 to 1.5 GB | 2 to 4 GB on a T4 with mixed precision |
| Time | about 10 to 15 minutes | 1.5 to 3 hours: download 5 to 20 min, cutting 25 to 75 min, training 20 to 40 min, test 10 to 45 min. Estimates for what has changed, from T4 rates below: keeping 50 whole validation scans adds a few minutes at most to the cutting (reading, resampling and writing all 89 whole scans took about 6), and final detection, now over 89 scans (50 validation and 39 test), takes about 9 minutes at 39 scans in about 4 |
| Scoring (`--score`) | not measured | measured once, on a T4: about 28 minutes install to results, 0.57 compute units (`weights` 2.5 s; `prepare.py --scans-only` for download and 89 validation/test scans 634 s; `mean` 532 s; `centre` 511 s). First full run (also measured once, T4): 493 files (11.25 GB) downloaded in about 3 minutes, 89 validation/test scans resampled in about 6 (206 training scans skipped by `--scans-only` took 11), and 39 test scans scored in about 4 minutes |

These times were measured before `nifti1.py` returned voxels in C order. On a desktop CPU under Linux that change cut reading, resampling and normalising a synthetic 512 by 512 by 160 scan from about 15 s to 1.2 s; on Colab it was not timed. Each further seed adds training and detection time only. Free Colab sessions can end before long jobs finish; pulled runs remain locally, and restarted sessions lose ephemeral disk so downloads start fresh.

## What this does not show

- **No clinical claim.** Example of tracked training on a public dataset, not a clinical tool.
- **Weak labels.** Most masks are likely spheres, so Dice measures agreement with a sphere, not the aneurysm wall (detection metrics depend less on this).
- **One split, not the paper's cross-validation.** The paper used five folds of weakly labelled subjects, always added voxel-wise subjects to training, pre-trained on another dataset, and restricted inference anatomically. Here there is one hash split and a whole-scan sliding window; numbers are not comparable with the paper's (about 80 per cent sensitivity at about one false positive per patient).
- **Small test set.** About 15 per cent of subjects (some 20 patients), so sensitivity moves several points across seeds or splits.
- **Raw intensities.** No skull stripping or bias-field correction (the dataset's derivatives for both are unused), so the model sees scanner inhomogeneity.
- **One threshold.** Only the operating point of `threshold`; no FROC curve.

## Files

- `prepare.py`: download, split, resampling, blocks, and patches.
- `nifti1.py`: NIfTI-1 reader and writer using only the standard library and numpy.
- `train.py`: model, sampling, training, validation, and final detection (uses `prepare.py` for lesion patch placement).
- `score.py`: final detection on saved weights (uses `train.py`).
- `cases.py`: reads one run's `test_subjects.json`, or two runs' over the same subjects, and prints proportions with Wilson intervals, tied scores, lesion sizes, and what flipped between the runs, with an exact sign test (standard library only, read-only).
- `job.py`: Colab job steps (standard library only).
- `colab.sh`: driver for Linux or macOS.
