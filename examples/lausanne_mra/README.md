# Aneurysms in TOF-MRA: a tracked 3D U-Net on the Lausanne cohort

This example trains a small 3D U-Net to find unruptured intracranial aneurysms in time-of-flight MR angiography, launches it on a Google Colab GPU from a Linux machine, and follows it from home with `tt pull`. It is the volumetric companion of [`nuclei_unet`](../nuclei_unet/) (a 2D U-Net) and [`vessel_3d`](../vessel_3d/) (3D classification of small vessel crops).

**Two full runs exist**, both on a Colab T4, seed 0, 40 epochs: the first, and a second that trained with the changes described under "What the example does". Of the first: Its saved weights were then scored once more, in a second session on a T4, with each of the two aggregates; the figures are under "The two aggregates". With `mean` the model found 1 of the 28 test lesions. With `centre`, now the default, it found 20 of the 28 and marked about 14 false positives a subject: what was trained is not a usable detector. The second run trained with three changes (lesion patches cut at random places each epoch, more lesion-free patches, and a low starting output bias: see "What the example does"). On whole validation scans it found 28 of 35 lesions and marked 7.64 false positives a subject, where the first model marked 15.09; it is still not a usable detector at its default settings, and "The retrained run" below says what it does and does not show. Beyond those three sessions, the scripts are tested offline, on the CPU, against small synthetic scans and a stand-in for the bucket (see `tests/test_example_lausanne.py`). Under "What to expect", only the row on `--score` holds measured figures; the others are estimates made before the first run. In the full run the job trained with mixed precision on CUDA, the live pull went through `colab ssh` with `--identity`, and `tt export` wrote the bundle; the live pull without `--identity` has not been tried. In the scoring session the job scored with mixed precision on CUDA and the live pull followed it, but Colab refused the last pull; what the driver now does about that (under "Run it on Colab from Ubuntu") has been tried only against a stand-in for the Colab tool.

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
4. takes from each training scan one **block** for every lesion, a cube of twice the patch size (128 voxels for the default `--patch 64`) centred on the lesion's anchor voxel (the lesion voxel nearest the lesion's centre) and filled with zeros past the scan's edge, with its mask; and up to 24 lesion-free 64-voxel patches (`--negatives`), `--margin` voxels clear of every lesion, half of them centred on the brightest voxels (the vessels, where a false alarm is likeliest), from patients and controls alike. No patch is cut around a training lesion here: `train.py` cuts new ones from the block each epoch;
5. cuts fixed 64-voxel patches from each validation scan, because they choose the epoch and so must be the same ones every epoch: 4 around each lesion (`--positives`), with the lesion's anchor voxel anywhere in the patch but a border of 4 voxels (`--edge`), and up to 8 lesion-free ones (`--val-negatives`);
6. keeps the test scans whole, for the final detection;
7. writes `patches.npz` (the blocks and the patches as bytes, masks packed to bits, with the subject and scan of each), `meta.json` (the settings, the blocks and patches counted per split, the subjects on each side, what was left out and why) and `test/`, and prints the counts.

`--limit N` keeps N subjects, taken in turn from each split and group, for a quick pass. `--val-scans` also keeps the validation scans whole, under `val/` and listed as `val_files` in `meta.json`, beside their patches. `--scans-only` writes the whole validation and test scans and nothing else, for `score.py`: no patch is cut and no training scan is opened, though every header is still read, because the common voxel size is the median over every scan. `train.py` refuses such a folder. A folder prepared before the blocks existed (format 1 in its `meta.json`) is refused by `train.py` and `score.py` alike, with a message that says to prepare the data again.

`train.py` trains a 3D U-Net (three poolings, `base=16`, group normalisation so that nothing depends on the batch size) with Dice plus cross-entropy, random flips on every axis, and mixed precision when asked for with `amp=true` (off by default; `job.py` asks for it on CUDA, where a T4 gets float16 with a gradient scaler; a run records `amp_unavailable` when the backend cannot give it). It makes the tracker calls the nuclei example makes: settings on the command line, `seed_everything`, `select_device`, the pre-flight memory check, declared task and metrics, `timed` and `phase`, a checkpoint each epoch keeping only the last and the best (`keep_last=1`), `tt stop` honoured at a step and at the end of an epoch, and a resume that restores the shuffle, flip and crop generators.

Each epoch it cuts its lesion patches afresh: `positives=4` crops from each training lesion's block, with the lesion's anchor voxel at a random place in the crop, anywhere but the 4-voxel border. That is the rule the validation patches are cut by, from the same function (`anchor_span` in `prepare.py`), and the crop's mask is cut from the block's, so another lesion that reaches into the crop is marked too. With the crops it draws `negatives_per_positive=3` times as many lesion-free patches from the pool, none of them twice in an epoch (the whole pool when it is smaller than that). On the full cohort, with 135 training lesions in 206 training scans, that is 540 crops and 1,620 of up to 4,944 lesion-free patches: an epoch of 2,160 patches, about what it was, while the lesion-free patches seen over a run are three times as many. The crops and the draw come from a generator of their own whose state is in every checkpoint, so a resumed run cuts what an uninterrupted one would. The output layer's bias starts at the log-odds of `prior=0.01` (`prior=0.5` is a bias of zero); `score.py` has no such setting, because saved weights bring their own bias.

Why: the first full run trained on 4 fixed patches a lesion, each with the lesion within a quarter of a patch of the middle, and the model learnt to answer for a lesion only near the middle of what it is shown (see "The two aggregates"). And its "yes" was one value, 0.7536, which is exactly the sigmoid of its learnt output bias, 1.118: it said "lesion" wherever all sixteen of its last features were off, so anything it had not learnt to recognise as normal read as a lesion, and no probability threshold could rank its answers. A low starting bias makes "every feature off" mean "no lesion" when training starts. That it still means so when training ends was a hypothesis. In the one run that has trained this way the bias, logged each epoch as `model/head_bias`, went from -4.60 to -4.95 and never back up, and the false positives roughly halved (see "The retrained run"). Three changes were made at once, on one seed, so that run does not show which of them did it.

Each epoch it scores the validation patches: `val/dice` on the patches with a lesion, `val/false_alarm_rate` on those without (a patch holding a connected region of `min_voxels` or more voxels above the threshold, what the final detection would call a candidate), and `val/score`, the mean Dice times the share of lesion-free patches left quiet, which chooses the epoch. A model that finds nothing scores 0 on it, so an empty epoch is never chosen over one that finds something. Each epoch also logs `val/lesion_peak`, the mean over the validation lesion patches of the highest probability inside the lesion, which shows whether the lesions are answering while nothing passes the threshold yet, and `model/head_bias`, the output layer's bias. When no epoch scores above 0, none is better than another, so the weights scored at the end are the last epoch's (the first epoch's, which a tie would otherwise pick, have hardly trained); the run prints a line that says so and records it in its `result` event. At the end it reloads the weights of the best `val/score` and runs a sliding window over whole scans (windows of air are skipped), finding connected regions without scipy: first over the validation scans, where `prepare.py --val-scans` kept them (`job.py` asks for that), logged as `val/lesion_sensitivity`, `val/fp_per_subject` and the rest, then over the test scans. It is the code `score.py` runs, so one training run gives the figures on validation scans that a choice about the detection needs. The epoch is still chosen on `val/score`, the patches, and on nothing else, and `val/score` stays the run's primary metric. For the test scans (and under `val/` likewise) it records:

- `test/lesion_sensitivity`: the share of lesions with a region whose centre lies within the lesion's largest extent of the lesion's centre (the paper's rule);
- `test/subject_sensitivity`: the share of patients with at least one lesion found;
- `test/fp_per_subject`: regions that found no lesion, per test subject;
- `test/subject_auc`: ROC AUC of each subject's highest probability anywhere, patients against controls;
- `test/patients_below_threshold` and `test/controls_below_threshold`: the patients and controls with no voxel above `threshold`, of `test/patients` patients and `test/subjects` subjects. The AUC still ranks them, on probabilities the detection never acts on, so when they are many, much of the AUC is the order of values that may differ only in the third decimal.

The per-subject results, each scan with its shape in voxels and each region with its centre, size and probability, are kept as the run's `test_subjects.json` artefact (and `val_subjects.json` for the validation scans), with the `aggregate`, `threshold`, `min_voxels`, `connectivity` and `overlap` that produced them (see "Score saved weights again"). A run that stops before its last epoch (by `tt stop`, or at a search's epoch budget) skips the test and says so.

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

The driver builds a wheel of this checkout, creates the session `reapoch-lausanne`, uploads the wheel, this folder's `.py`, `.md` and `.sh` files and a settings file, and runs `job.py` there: `prepare.py` with `--download` and `--val-scans`, then `tt run --backend cuda --name lausanne-seedN -- python train.py ...` for each seed, then `tt export` of each run. While it trains, `tt pull --follow` copies the runs into your local store over `colab ssh` (`--no-follow` turns that off); afterwards a last pull, which also brings the checkpoints home (the last epoch's and the best), and `lausanne-results-<date>.zip` with the bundles (checkpoints included), `prepared-meta.json` and a step summary. The session is **always stopped at the end**, also when a step fails, on Ctrl+C, or when the job has sent no line for five minutes (the Colab tool can lose its connection and then wait for ever; `REAPOCH_JOB_SILENCE` sets the seconds); if the driver is killed outright, run `colab stop -s reapoch-lausanne`. The driver reads, stores and sends no credential: the Colab tool keeps its own sign-in and `colab ssh` its own key (or the one named with `--identity`, whose path alone the driver passes on).

The last pull is tried up to five times, 15 seconds apart (`REAPOCH_PULL_ATTEMPTS` and `REAPOCH_PULL_PAUSE` set the two), and each time the driver says why the one before failed. A pull that is slow to fail is not tried again, since it has lost its connection and not been refused: the failed attempts together get as many seconds as attempts times the pause, 75 by default, so that the runtime is not kept open for them. Colab lets one `colab ssh` at a time into a session, and in the scoring session it refused the last pull with "Already-active SSH session" although the follower had been stopped; whether something the follower had started was still connected, or Colab had not yet let the connection go, is not known. So the driver now ends the follower together with whatever it started before the last pull (and kills what does not end when asked), and notes in the follower's log, `lausanne-results-<date>-follow.log`, what it had to stop. If every attempt fails, what the follower copied stays in your store as incomplete runs (`tt ls` can show one as stale), and the driver prints the commands that put the bundles in their place: with `tt import --force`, because a plain `tt import` refuses a run whose id is in the store already. The copy that is replaced goes to the trash.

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

## Score saved weights again

`score.py` runs the final detection again on weights a run has saved. It trains nothing, so a change to the detection is tried without training again (how long a session takes is under "What to expect"):

```bash
bash examples/lausanne_mra/colab.sh --score RUN_DIR/checkpoints/FILE.pt
bash examples/lausanne_mra/colab.sh --quick --score FILE.pt     # a few subjects, to see the path work
```

`--score` takes a checkpoint that a pull brought home and does not go with `--seeds` or `--epochs`. The driver checks that the file can be read before it builds or starts anything, and uploads it as `weights.pt`, with its SHA-256 in the settings. When the file lies in a `checkpoints` folder and the folder above is named as the tracker names its runs (`YYYYMMDD-HHMMSS-xxxx`), that id is sent with it, and nothing else of the path; a folder of any other name (the `run` of an unzipped bundle, a name of your own) is not sent. On Colab `job.py` first looks at the file, in a step named `weights`, before any data is fetched: it is there, its SHA-256 is the one sent, and `python score.py --probe` loads it and prints its epoch, so a wrong or damaged file stops the job before the download and the resampling. Then it runs `prepare.py --scans-only`, then `tt run --name lausanne-score-<aggregate> -- python score.py ...` once for each aggregate (`lausanne-score-quick-<aggregate>` with `--quick`, so that at home a quick pass's runs and a full pass's do not share a name), then the exports as for training.

Which checkpoint to pass: a run keeps two, the last epoch's and the best one's, and their files are named only by step, so a name does not say which is which. The one the run chose for its test is the one whose epoch is in the run's `result` event. The `weights` step, and the `weights` event of each scoring run, print the epoch of the file that was sent, so the two can be compared.

`score.py` reads the model's width and depth from the weights, so no setting can disagree with the checkpoint. It records the file's SHA-256, the source run's id, the checkpoint's epoch and the validation figures stored in it. Where the folder has whole validation scans it scores them first, as `val/lesion_sensitivity`, `val/fp_per_subject` and the rest, with `val_subjects.json`; then the test scans, under the same `test/` names as a training run, with `test_subjects.json`. With the settings of the run that saved the weights (its `aggregate` among them: `mean` for the first full run, which is older than the present default), on the same device, and with the checkpoint that run chose for its test, it gives the figures the run logged at its end; with the run's other checkpoint it gives other figures. That is tested on the processor with synthetic scans, and it held the one time it was tried on a GPU: on a T4, under mixed precision, `aggregate=mean` repeated the first full run's records of its 39 test subjects exactly, every record equal.

### The two aggregates

The sliding window moves by half a window, so away from the edges eight windows cover each voxel. `aggregate` says how they become one probability:

- `mean`: the average over every window that covers the voxel. A window skipped as air counts as 0.
- `centre` (the default): the answer of one window alone, the one whose centre is nearest the voxel. A window skipped as air gives 0 to the voxels it owns.

`centre` exists because of how the first run's training patches were cut: `prepare.py` then placed every lesion within a quarter of a patch of the patch's middle, so a model could learn to answer for a lesion only when it lies near the middle of what it is shown. Of the eight windows over a lesion then one may say yes and seven no, and their mean stays under the threshold however sure the one is. `centre` asks each window only about its middle.

The choice between the two belongs to the validation scans. The test scans had been looked at before `centre` was written (the first run's test figures, 1 of 28 lesions under `mean`, had been read), and a choice made on scans already looked at would make their figures an estimate chosen to look good. So `score.py` declares `val/lesion_sensitivity` its primary metric, and the test figures only report what the choice gave.

#### What was measured

One run, one seed, one scoring session on a Colab T4: the weights of epoch 37 of the full run (`20261127-083408-6sgo`, seed 0, the epoch chosen on `val/score`), scored on whole scans with each aggregate (runs `lausanne-score-mean`, `20261127-215116-xzq2`, and `lausanne-score-centre`, `20261127-220007-o2ai`). The validation scans come first, because the choice was made on them:

| Scans | Aggregate | Lesions found | False positives per subject | Subject AUC |
| --- | --- | --- | --- | --- |
| Validation (44 subjects, 35 lesions) | `mean` | 2 of 35 | 0.64 | 0.452 |
| Validation | `centre` | 27 of 35 | 15.09 | 0.503 |
| Test (39 subjects, 28 lesions) | `mean` | 1 of 28 | 0.38 | 0.582 |
| Test | `centre` | 20 of 28 | 13.79 | 0.522 |

The rule was stated before the session: `centre` becomes the default if it finds more validation lesions than `mean`; and above 5 false positives per validation subject the change of scoring alone is not a usable detector, and the next step is training. Both conditions were met: 27 lesions against 2, and 15.09 false positives per validation subject.

- `centre` finds most lesions and marks about 14 to 15 false positives a subject. It is the default because `mean` hides what the model does, not because the detector is good.
- Under `centre`, 43 of the 44 validation subjects have a highest probability between 0.7536 and 0.7713. The model's answer is close to two-valued, so the probability cannot rank subjects, and no probability threshold can trade lesions for false positives.
- The next step was training, with lesions placed anywhere in the patch and not only near its middle: the run below.

### The retrained run

One run, seed 0, with the three changes under "What the example does"; epoch 23 of 40 was chosen on `val/score`. Both models are scored with `centre`, at the default threshold of 0.5 and minimum region of 8 voxels.

| Scans | Model | Lesions found | False positives per subject | Subject AUC |
|---|---|---|---|---|
| Validation (44 subjects, 35 lesions) | first | 27 of 35 | 15.09 | 0.503 |
| Validation | retrained | 28 of 35 | 7.64 | 0.713 |
| Test (39 subjects, 28 lesions) | first | 20 of 28 | 13.79 | 0.522 |
| Test | retrained | 19 of 28 | 6.46 | 0.588 |

The bar was stated before the run, on whole validation scans at default settings: "fixed" at 27 or more lesions with at most 5 false positives a subject, "progress" at no more than 7.5 with at most 3 lesions lost. Neither was met: 7.64 is 6 regions of 336 over the second line.

- The false positives fell in 40 of the 44 validation subjects and 37 of the 39 test subjects, and as much in controls as in patients (12.6 to 6.2 a validation control).
- The fall is in the large regions: those of 200 voxels and more went from 456 to 115 on the validation scans. Regions under 100 voxels rose, from 141 to 175, and regions within 10 mm of a scan's lower face went from 3 to 47. Why is not known.
- The lesions found did not change detectably: on validation 1 lost and 2 gained, on test 1 lost and none gained. With so few, a loss of several could not have been seen.
- The answers are no longer one value. The first model gave 649 of its 691 validation regions the same peak, 0.7536; the retrained model's peaks run from 0.67 to 1. They are crowded near 1 and are not calibrated: of the 27 validation regions with a peak that rounds to 1.0000, 14 are false.
- The region's size is the plainer handle. With a minimum of 100 voxels, chosen on the validation scans, the retrained model finds 26 of 35 at 3.66 false positives a validation subject, and on the test scans, as a report, 19 of 28 at 3.10. The default `min_voxels` is unchanged.
- What is missed is missed outright: 6 of the 7 validation misses and 7 of the 9 test misses have a peak under 0.01 inside the lesion. In two validation scans neither model marks anything inside the head; that looks like a fault in how those scans are read or windowed, and has not been looked into.
- The subject AUC is not evidence of better ranking of subjects: 43 of 44 validation subjects have a highest probability between 0.9885 and 1, and on the test scans its interval includes 0.5.
- The 35 validation records are not 35 independent lesions: they come from 20 patients, and one patient's three sessions supply 11.

This is one seed and one run: nothing here measures how much another seed would differ, and the test scans had been looked at before.

## Run it elsewhere

```bash
python prepare.py DATA/raw DATA/prepared --download --limit 6 --val-scans
tt run --backend cuda -- python train.py data=DATA/prepared amp=true
tt run --backend cpu -- python train.py data=DATA/prepared epochs=2 base=4 threads=4
python prepare.py DATA/raw DATA/scans --scans-only
tt run --backend cuda -- python score.py weights=FILE.pt data=DATA/scans aggregate=centre amp=true
```

`prepare.py` needs numpy; `train.py` and `score.py` need torch and numpy, and `prepare.py` and `nifti1.py` beside them. Without `--val-scans` a training run scores the test scans alone at its end. `test=false` skips the final detection (for a search), `limit=N` keeps an epoch to about N patches by training on only some of the lesion blocks, `positives`, `negatives_per_positive` and `prior` set the sampling and the starting bias described above, and `threshold`, `min_voxels`, `connectivity`, `overlap`, `skip_below` and `aggregate` set the detection, in `train.py` and `score.py` alike.

## What to expect

Apart from the last row, these are estimates made before the first full run, from the dataset's listing and from the size of the model; none of them has been measured, and that run has not been used to correct them. Where the new sampling or the validation scans kept whole change a figure, the new figure is given beside it and is an estimate too, from arithmetic or from the rates in the last row. The GPU figures come from the activations the model keeps for the backward pass (about 0.9 to 1.2 GB in float32 at `base=8`, batch 8, and twice that at `base=16`), plus the CUDA context; the pre-flight comparison of the first run will record the real figure.

| | Quick pass (`--quick`) | Full run, one seed |
| --- | --- | --- |
| Download | about 0.2 GB | about 10 GB (296 angiograms, median 31 MB; `prepare.py` prints the exact figure first) |
| Disk on Colab | under 1 GB | about 12 to 15 GB of the session's ~80 GB; estimate: some 2 GB more now, for the blocks, the larger pool of lesion-free patches and the validation scans kept whole |
| System memory | under 2 GB | peaks of 3 to 4 GB while cutting the largest scans; estimates, by arithmetic: the blocks and patches held while the scans are cut now grow to 1.9 GB (about 0.8 GB before), on top of the scan being cut, and the largest of their arrays, 1.4 GB, is held twice for a moment when they are written; about 2 GB of blocks and patches while training, with 0.3 GB more for an epoch's crops |
| GPU memory | about 1 to 1.5 GB | 2 to 4 GB on a T4 with mixed precision |
| Time | about 10 to 15 minutes | 1.5 to 3 hours: download 5 to 20 min, cutting 25 to 75 min, training 20 to 40 min, test 10 to 45 min. Estimates for what has changed, from the T4 rates in the last row: keeping the 50 validation scans whole adds a few minutes at most to the cutting (reading, resampling and writing all 89 whole scans took about 6), and the final detection, now over 89 scans (50 validation and 39 test), takes about 9 minutes at 39 scans in about 4 |
| Scoring (`--score`) | not measured | measured once, on a T4: about 28 minutes from install to results, for 0.57 compute units. The job's steps took: the look at the weights 2.5 s; `prepare.py --scans-only` (the download and the 89 validation and test scans) 634 s; scoring with `mean` 532 s; scoring with `centre` 511 s. On the first full run, also measured once on a T4, the 493 files (11.25 GB) were downloaded in about 3 minutes, the 89 validation and test scans read and resampled in about 6 (the 206 training scans, which `--scans-only` skips, took another 11), and one detection pass over the 39 test scans took about 4 minutes |

Each further seed adds the training and the final detection, not the download or the cutting. A free Colab session can end before a long job does; the runs pulled so far stay in your store, and the job can be started again (files already downloaded are skipped only within the same session, since the session's disk goes with it).

## What this does not show

- **No clinical claim.** This is an example of tracked training on a public dataset, not a tool for reading scans.
- **Weak labels.** Most masks are probably spheres around the aneurysm, so Dice against them measures agreement with a sphere, not with the aneurysm's wall. The detection metrics depend less on this than Dice does.
- **One split, not the paper's cross-validation.** The paper used five folds of the weakly labelled subjects, always added the voxel-wise ones to training, pre-trained on another dataset and restricted inference to anatomically plausible places. Here there is one hash split by subject and a sliding window over the whole scan; the numbers are not comparable with the paper's (about 80 per cent sensitivity at about one false positive per patient).
- **Small test set.** About 15 per cent of the subjects, some 20 patients: a sensitivity moves by several points from seed to seed or split to split.
- **Raw intensities.** No skull stripping and no bias-field correction (the dataset ships both as derivatives; they are not used), so the model sees the scanner's inhomogeneity.
- One threshold. There is no FROC curve, only the operating point of `threshold`.

## Files

- `prepare.py`: download, split, resampling, blocks and patches.
- `nifti1.py`: a NIfTI-1 reader and writer with the standard library and numpy only.
- `train.py`: model, sampling, training, validation, final detection (uses `prepare.py` for the rule that places a lesion in a patch).
- `score.py`: the final detection again, on saved weights (uses `train.py`).
- `cases.py`: reads one run's `test_subjects.json`, or two runs' over the same subjects, and prints proportions with Wilson intervals, tied scores, lesion sizes and what flipped between the runs (an exact sign test). Standard library only; it writes nothing.
- `job.py`: the steps run on Colab (standard library only).
- `colab.sh`: the driver, run on Linux or macOS.
