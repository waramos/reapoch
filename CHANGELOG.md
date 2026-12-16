# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - unreleased

- `examples/lausanne_mra/` trains a small 3D U-Net to find intracranial aneurysms in TOF-MRA (OpenNeuro ds003949), split by subject, with detection metrics per lesion and per subject on whole held-out scans, and a driver that runs it on a Colab GPU and follows it with `tt pull`. Tested offline on synthetic scans, and trained twice on a Colab T4 (seed 0) and scored once more; neither model is a usable detector.

- `examples/lausanne_mra/cases.py` reads one or two runs' per-subject results and prints proportions with Wilson intervals, tied scores and, between two runs, what flipped with an exact sign test. `examples/vessel_3d/` asks whether a 3D classifier gains from a 2D ImageNet checkpoint (one seed per arm so far: it did not). `examples/nuclei_unet/train_native_bn.py` and `examples/mnist_vae/train_conv.py` are variants of their examples, with PyTorch's own batch normalisation and a convolutional VAE.
- `tt show` of a running run with a whole number of `epochs` in its config and a logged `epoch` metric prints an `estimate` line, such as `about 39 min left (1 of 40 epochs took 1m03s; a rough guess)`.
- `tt pull` says how many checkpoint files, and how many bytes, stayed on the remote because `--checkpoints` was not given, and which are too large for any pull to bring. A Colab session that ended took a run's weights with it before this.
- `tt diagnose` reports a declared metric's longest stretch at one exact value (`constant` among the curve facts), as when a model answers one probability everywhere.
- A run launched on a machine without a checkout records the commit and dirty flag the launcher reports (`provenance.code.source` is `launcher`), so a run on a rented GPU still names its code.
- Faster reads: `tt metrics RUN` reads a run's series once, not twice (3.4 s to 2.0 s on a synthetic 200,000-step run). The dashboard loads a page's code when the page is first opened (the first download fell from 559 to 384 kB), a run's charts keep their sorted and smoothed inputs through live updates, and a burst of live records copies each series once, not once per record. A `--json` document that holds no NaN or infinity is written in one pass (the 200,000 points of `tt metrics RUN METRIC --all --json` in 183 ms instead of 551; one that holds such a number takes about a third longer), and `tt metrics --points N` picks its points without sorting them again for each one (5,000 of 100,000 points in 18 ms instead of 1.4 s).
- The dashboard's run list has a sortable Started column: the time for a run started today, the day and time for one this year, the date for one before.

- Removed the duplicate electricity-price mirror builder and its tests. The public mirror at `raw.githubusercontent.com/waramos/reapoch-energy-data/main` is now the default for Energinet DK1 and DK2 only, within existing price lookup gates. Explicit mirror URLs still apply to all sources; an empty string disables the default. Mirror failures retain the existing behaviour, including no direct Energinet fallback.

- A run whose sessions are recorded over the same time (a clock set back between them) has no energy total: its samples were summed as one stretch and the shared time counted once.
- `tt analyze` lets through a model that is on more than one kind of device, and refuses only one that is wholly elsewhere than its context says.
- On an Intel XPU device that reports float64, `Trainer(amp=True)` tries one scaled step first and trains in full precision, with `amp_unavailable` recorded, when the scaler is disabled or fails. `tt doctor --smoke` no longer calls mixed precision worth enabling where no gradient scaler works, and times it with a scaler on every float16 device.
- Recorded activations that do not say their probe, layers, widths and limit are left out of an M-PHATE history. A model with no weights is run where its buffers are.
- `tt analyze` refuses a negative device index, and a spec whose model is on another kind of device than its context says.
- `tt stop --kill` tells a supervisor by its own start time (`supervisor_started_at` in `status.json`), stops when the run is on another host or has been resumed, and after a run has reached an end it ends the run's own process instead of signalling the supervisor again.
- A supervisor that fails while ending its process keeps hold of the run until its writers are done.
- The tracker's own warnings are dropped, not raised into training, once nothing reads stderr (a killed supervisor leaves a broken pipe). `docs/commands.md` says what such a kill does to a script that goes on printing.
- A whole number too large for a float, such as 1 followed by 400 zeros, in a number setting is ignored with a warning like any number out of range, and `tt config set` refuses it. It used to throw away every settings file, so a cloned `tt.toml` could switch back on the `[capture]` recording a user had turned off. `PUT /api/settings/ui` answers such a number with 400, not 500.
- `POST /api/runs/{id}/annotations` requires a boolean `archived`, a string `note` and lists of strings for the tag fields, and answers 400 without writing anything otherwise. `{"archived": "false"}` used to archive the run, and a tag or note that was not text was stored as its Python spelling, such as `None`.
- A run whose files were crafted, as a bundle brought in with `tt import` can be, no longer stops the dashboard from starting or `tt ls` from listing. Provenance parts, tags and times of the wrong type are shown as not recorded, a state that is not text as `unknown`, a checkpoint whose step or time is not a number is left out, and a JSON file nested too deeply to parse counts as unreadable. A run that still cannot be read is left out, by the index and by `tt ls` with one line naming it, and the rest are listed.
- `tt sweep --space` refuses a `float` or `log` range whose end is not a finite number (`inf`, `nan`, or a number such as `1e400` that overflows), and names the key. Every candidate used to draw `inf` or `nan`, and each trial trained with it. A `float` range whose ends are too far apart for their difference to be a number, such as `float:-1e308:1e308`, is refused too.
- A queue job or a search record whose `created` is not a number is listed with an unknown time, and a search record whose id is not text matches no name. Either used to stop `tt queue ls`, `tt queue run` and the dashboard's queue, or every `tt sweep` command that finds a search by name.
- An `envs.json` nested too deeply to parse is ignored with a warning, as any unreadable registry is, and an environment whose `created` is NaN or infinite is ignored, as one whose `created` is text is: `tt env list` used to stop on either.
- The analysis spec factories take `background=` as a batch of inputs, or `None`, as well as a count; take `extra=None` and `about=None` as nothing to add; read `layers="enc1"` as one layer, not four one-letter ones; and refuse a name in `layers` or `cam_layer` that the model does not have, saying which.
- `tt analyses RUN NAME` prints what it can of a result whose `data`, blocks, tiles, columns or rows are of the wrong shape, as an imported run's can be: a block or tile that is not an object is skipped, a table row shorter or longer than its columns is padded with `-` or cut to fit them, and what is not a list is left out. It used to stop with an error.
- `tt pull` refuses a `status.json` or `launch.json` nested too deeply to rewrite, and ignores such a line or count from the remote, where it used to stop with a RecursionError.
- The dashboard's Code section and `tt repro` name `artifacts/dirty.patch` only when the run holds it. A run with uncommitted changes has none when the only changes were untracked files, the patch was over 5 MB, `capture.git_patch` was off, the run was imported without `--include-patch`, or the launcher reported the changes. Run detail (`GET /api/runs/{id}`) has a new key, `patch_saved`.
- `examples/mnist_vae/train_conv.py` holds out the last 5,000 training images for validation, or a twelfth of a smaller set. With 55,000 images or fewer, as with the 6,000 synthetic images it trains on without a `mnist` alias, nothing was held out and it stopped with ZeroDivisionError after the first epoch. Full MNIST is split as before.
- `examples/mnist_vae/train_conv.py` builds the SSIM term only when `recon` uses it: with the default `mse`, a training step on the CPU is 8.5 to 18 % faster, with the same losses. The GPU was not timed.
- `examples/lausanne_mra/nifti1.py` returns a scan's voxels in C order, so `prepare.py` no longer makes slow strided copies of the volume: reading, resampling and normalising a synthetic 512 by 512 by 160 scan took 15 s on a desktop CPU under Linux and takes 1.2 s, with the same values. Colab, Windows and macOS were not timed.
- `pixi run -e torch test-torch` runs `tests/test_analysis_landscape_varying.py` and `tests/test_trainer_declares.py`, whose 9 tests ran nowhere, and a test fails when a test file that needs PyTorch is left out of that task.
- `docs/api.md` shows every dashboard API endpoint in its table: the 22 rows from `POST /api/runs/{id}/annotations` on had run into a paragraph.
- `scripts/remote_check/colab.sh` and `colab.ps1` read the job's `summary.json` from the downloaded archive and exit with 1 when it says a step failed, or when there is no readable summary. `colab exec` ends with 0 for a job that failed, so a failed check was reported as saved results and ended with 0. When the live pull ran but its last pull failed, `colab.sh` now advises `tt import --force`, since a plain import refuses the runs the pull had already copied.
- A run whose `provenance.json` holds `backend_sessions` that are not a list, or a session that is not an object, is read as one whose session registered no backend, and a `backend_history` that is not a list as one that cannot say what the earlier sessions used. `tt show` used to stop on such a run, printing `-1` or writing a crash log, and the dashboard's `GET /api/runs/{id}/energy` answered 500.
- A line of a run's JSON-lines files nested too deeply to parse is skipped, as any line that does not parse is, and the rest of the run is read: `tt show`, `tt metrics` and the run's page used to stop with a RecursionError, and the index and `tt ls` left the run out.
- The step timings of a run whose `backend_sessions` or `backend_history` are not lists of objects, or whose timing records hold a session number, time or phase of another type, are read from what can be read: once such a run had timing records, `tt show` stopped on it and its page in the dashboard answered 500.
- `peaks` in a run's `status.json` that are not an object are shown as not recorded: `tt show` stopped on them, and for a run on the CPU so did the index and `tt ls`, which left the run out.
- From a run's `annotations.jsonl`, only lists of strings are read as tags and only `true` or `false` as the archive flag, as `tt tag` and the dashboard write them. `{"archived": "false"}` in an imported bundle or a hand-edited file used to archive the run, and `{"add_tags": 5}` stopped `tt show` and left the run out of the index and `tt ls`.
- Faster reports: `tt report` compares the runs once for the page and the Markdown, where each compared them and the timing table read every run again (about 6.3 s to 3.6 s for two synthetic 100,000-step runs), and `tt compare`'s timing table uses the comparison it has already made.
- Faster energy accounts with live grid data or a live price source: the interval that holds each stretch is found by bisection, where every interval of every day was scanned for each pair of power samples. For a synthetic 24-hour run with 15-minute intervals the grid account went from 1.7 s to 0.2 s and the pricing from 0.67 s to 0.27 s; for 72 hours, from 7.7 s to 0.5 s and from 2.0 s to 0.8 s.
- A time no date can be made of, such as `1e20`, a whole number of thirty digits or, on Windows, one before 1970, is shown as `-`. In a queue job or a search record it used to stop `tt queue ls` and `tt sweep ls`, as a run's start time `tt show`, and as an environment's `tt env list`.
- `tt show` lists no datasets for a run whose `provenance.json` holds `datasets` that is not an object, and `tt ls` lists a run whose `name` is not text with `-` for its name, as a crafted or imported run's can be. The first stopped `tt show`, and the second left the run out of `tt ls`.
- `tt` starts about 19 ms sooner (`tt --help` 140 to 121 ms, the median of 40 runs on a Linux desktop): the network code of `tt price`, `tt grid` and `tt region`, and the report package, are loaded only by the commands that use them.
- Energy is not integrated across sessions that overlap, the gap into a resumed session is joined only when it is no longer than one and a half sample intervals, and the last row of a day's cache stops at midnight.
- `tt pull` says a copy is not whole when a file was appended out of step, could not be read or changed while it was read, and the remote sends only directories named as runs.
- Stopping the telemetry sampler waits a bounded time: the last sample and the closing of the probes are done on the sampler's own thread, so a driver call that never returns no longer holds up the end of a run, and probes a slow sample was using are closed when it comes back.
- A run is not resumed while the supervisor of its last session is alive, whatever state the script recorded: that supervisor writes the result once more and would write it into the new session. A supervisor that finds another session in the status leaves the record alone. On Linux a process that ended and was not reaped no longer holds a run.
- CI runs for a pull request into `main` and when started by hand, no longer for every pull request: a stack of pull requests spent a free plan's minutes several times over.
- A resumed run starts again from `created` and drops the previous session's failure, end time and exit code: a script that died before reaching the SDK was recorded as the old session had ended, and `tt stop` called the live process already over. A run whose process is still alive is not resumed, by `tt resume` or by a continued search, and a missing environment is refused on resume before anything is written.
- `status.json` records `session_started_at` for each session, so a process id reused after a resume is recognised as another program.
- The launcher looks for a command's program on `PATH` only, never in the working directory, and starts PowerShell by its full path.
- `tt pull` names each file it did not copy because more than 256 MiB of it was to be sent, sends the new lines of a log that has grown past that size, and refuses a run, a checkpoint or a total it did not ask for.
- A queued job put back to wait keeps its directory and command; the worker's lock is taken over and released under a mutex, and a crashed worker's job is recovered when its process id now belongs to another program.
- The checkpoint manifest reaches the disk before an older checkpoint is removed. `log_artifact` keeps a name inside `artifacts/`.
- With `capture.host_details` off, a `Path`, a tuple or a path with a space in a config is cut to its last part, and a resume no longer records the full paths as a config change.
- The HTML report shows the Data table when the data differs.
- A loss landscape measured on `max_batches` batches uses the same batches at every point, so a shuffling loader no longer adds its sampling to the curve.
- `top_eigenvalue` reports `converged` only when the vector is an eigenvector as well as the quotient still; between two eigenvalues of equal size and opposite sign it used to report a value that is neither.
- Patching and steering call the model through the `call` adapter, as the other analyses do.
- A search takes back a run id whose launch was refused before the run existed, so the next attempt starts the run instead of resuming nothing.
- `tt diagnose` and the dashboard's queue page no longer take another program with a reused process id for the run or the worker.
- On Windows a program named without a directory is started only from `PATH`: one that `PATH` lacks is refused instead of being looked for in the working directory, and `tt analyze`, `tt preflight`, `tt pull` and the tracker's own calls to git follow the same rule.
- No older checkpoint is removed unless the new one and its manifest line are known to be on the disk (a filesystem that offers no sync at all is taken as it is), and a record written after a broken manifest line starts on a line of its own.
- `tt import --force`, `tt restore --force` and `tt rm` ask one question about a run in the store: they refuse it while its supervisor's process is alive, whatever state the script has recorded, and while its own process is alive and has not ended the run. A run recorded on another machine is not judged by this machine's processes.
- On an Intel XPU device that does not report float64 support, `Trainer(amp=True)` trains in full precision and records `amp_unavailable`: float16 was used there without a gradient scaler.
- `tt stop --kill` refuses, and marks nothing stopped, when the run was resumed while it waited for the last session to end; asked again, it ends the new session.
- `tt analyze` takes a bare device index in the spec's context for the device PyTorch takes it for, and refuses it when that is not the backend in use.
- M-PHATE uses only the recorded activations that can be compared with the last (same probe, layers, widths and unit limit), and falls back to the checkpoints when fewer than three can.
- A telemetry sampler whose stop failed is not taken for ended while its thread lives.
- `tt sweep continue` lets a cut that was already decided stand: a candidate the cut kept and that failed afterwards is no longer replaced by one it dropped.
- A name read from a manifest may not end in a dot or a space, and `tt gc` keeps every record of a file it keeps, so a second spelling of a kept checkpoint's name cannot remove it; applying a plan checks this again. A checkpoint suffix that would make such a name is refused when saving. Files already recorded under a name ending in a dot or a space are no longer listed: rename them and their manifest lines. A file that a manifest records is never removed as a leftover temporary file, whatever its name ends in. `tt gc` reads each run's `run.json`, `launch.json`, `status.json`, `provenance.json` and manifests once and strictly: a run with one that is a link, cannot be read, is not a JSON object, or (a manifest) holds a whole line that is not JSON is left alone and listed as skipped; delete the damaged line to have it cleaned again. While any directory under `runs/` has a `lineage.jsonl` that cannot be read in full, no checkpoint is removed from any run. A trashed run is removed only when the plan says how long it had waited. What a run in the trash started from is kept until that run is purged. Applying deals with each run and each trash entry under the store's lock: with it held the run is read again and the planner asked about it once more before anything of it is removed. `tt rm`, `tt restore`, a forced import, `tt pull`, a run starting or being resumed and `use_checkpoint` take the same lock (and go on without it after ten seconds), so none of them falls between the decision and the deletion; a run or entry for which the cleanup cannot get the lock is skipped. A run whose supervisor is still alive counts as active. A run directory kept outside any store (`TT_RUN_DIR`) takes no lock and gets no lock file beside it, and a folder that is merely named `runs` is not taken for a store's. Applying a plan measures ages from the machine's clock, not from a later time the plan gives. Applying a cleanup plan asks the planner again with the plan's own policy and time and removes only what both name; a run whose manifest cannot be read or names something not followed is left alone.
- The dashboard API redacts the keys of mappings as well as their values, cuts paths out of a run row's and an event's failure message, shows the environments of an `environment_changed` event by name, and shows a registered model's environment by name only.
- `SECURITY.md`, `docs/privacy.md` and `docs/api.md` name `PUT /api/settings/energy` among what `tt serve --allow-actions` turns on.
- The coverage of a run's energy is measured against the time it trained, so a pause between two sessions no longer shows as time the samples missed. A stamp that Energy-Charts leaves out of a day leaves that time without a price or a mix instead of stretching the one before it, and no longer loses the day when it is the one before last. A NYISO row off the five minutes no longer overlaps its neighbour or crosses midnight, either of which lost the day. `tt diagnose` shows every phase a run timed and the time left over, and `tt compare` shows no energy per improvement between runs that declare different splits or reductions for the metric.
- Step timing: a phase timed inside another is counted once, so the phases of a step no longer add up to more than the step; a timing record keeps the whole of a phase that had others inside it as `inclusive`, which the time outside compute is taken from; the wait for work that unprofiled steps left on the device is counted with those steps instead of with none; a synchronise that the Intel XPU backend reports as failed marks the timings as not synchronised; and a phase timed between steps is not synchronised.
- An energy account labels no price or cost that it does not have, and keeps `entered` in the cost's label when the rest of the machine was entered and the price fetched.
- A `tt.toml` above a sub-directory that holds only a `tt.local.toml` applies there, as the guide says: each file is looked for on its own.
- A script that catches a `sys.exit`, carries on logging and ends without `finish()` is recorded as finished. An exit handler that logs is not taken for carrying on.
- A run resumed after a crash that left half a line at the end of its checkpoint manifest cuts that piece off before writing, so `tt gc` can still read the manifest afterwards.
- A backend handed to the Trainer is recorded on its run, with its synchronise and memory calls, when it is not the one the run already has.
- A job that could not be started no longer stays held by the queue worker that tried it: `tt rm` and a forced import take it at once.
- A run started without the launcher records that a process is writing it before it can be found, so `tt rm` or a forced import no longer takes it while its provenance is gathered. A start that is interrupted records the run as failed instead of leaving it held by a notebook that lives on.
- `tt analyze` stops, and writes nothing more, when the run it analyses is removed or replaced meanwhile: a result is no longer written into a run that took its place, its checkpoint is read with the store held, `ActivationRecorder` given a directory does the same, and none is written while a command that moves runs holds the store for longer than a minute.
- `tt analyze` labels its results `cpu` when the spec built its context on the CPU while another backend was selected, and refuses a context on any other device than the selected one.
- Inside a git repository, when git cannot be asked whether `tt.local.toml` is committed, the file's machine settings are ignored with a warning and `tt config` refuses to write machine settings into it. Before, a file git could not be asked about counted as not committed.
- M-PHATE on activations recorded with a unit limit reports each unit by its own number in the layer and the layer by its own width, not by its place among the units that were kept.
- `tt.init` refuses to start or resume a run that another live process on the machine is recorded as writing (`TT_RESUME_FROM` or `TT_RUN_DIR` without the launcher): two writers saved over each other's checkpoints. A resume that is interrupted, or a start that fails after the run object exists, closes the run as failed.
- Two processes started on one run directory at the same moment no longer both become its writers: asking who holds the run and claiming it are one step. A resume that does not finish starting withdraws its `resume` event (`resume_aborted`), so the points of earlier sessions stay, and leaves the last step as it was.
- The supervisor takes its process id out of `status.json` with its last write. A job a queue worker has finished is no longer held until the worker ends, and `tt stop --kill` returns once the supervisor has finished writing. A job whose output a process it left behind still holds open stays held, as before.
- `tt resume` removes a stale stop request before it claims the run: a request that cannot be removed leaves the record untouched, and one made once the new session can be seen is obeyed.
- An analysis of a run that two stores reach through one `runs` directory holds both stores' locks while it writes.
- The dashboard's run list no longer adds a run from a live update while a search is active unless the server returns it for that search, asks the server again when a shown run changes under a search or the list is cut, and says under the table when it holds only the newest 500 of the matching runs.
- A resumed run no longer keeps the host name or the supervisor an earlier session recorded: with host details off the old name hid the live session from `tt rm`, `tt resume` and `tt stop --kill`.
- A launch that raises before its script starts no longer leaves the run held by a queue worker that lives on.
- `tt pull` refuses to write through a Windows junction in the local store, as it does a symbolic link, and the sending side leaves out what a junction leads to.
- A `tt.local.toml` in a project reached through a link is checked against the repository the link leads to, and a repository git names and cannot open counts as not checked: neither can now apply a committed file's machine settings.
- A day of Energy-Charts prices or generation that changes its step (hours to quarter hours) keeps every row its own length; before, every row was cut to the shortest step and most of such a day had no price or mix. Price stamps that go back are refused, as generation stamps were.
- The day's mean price, used where no interval covers a moment and shown as `mean_per_kwh`, is weighted by how long each price held, not by the number of rows.
- The ordinary sampling interval of GPU power is read from samples within one session: pauses between short sessions no longer pass for it and hide the gaps.
- M-PHATE from a recorded history of activations is labelled `cpu`, where it is computed, whatever backend `tt analyze` selected.
- The dashboard's run list applies every live update of a burst, where the last used to undo the ones before it, and a list already at its 500 rows asks the server again and says it is cut when another run arrives.
- `tt queue run` no longer takes a run its own script marked finished for a process that ended: when the worker died before it saw the exit, the script is checked for and the queue waits while it lives.
- `tt pull` says when it stopped at the 512 MiB one pull brings, and that the run it stopped at is not whole until it is pulled again; before, it ended as if the copy were complete.
- `tt stop --kill` reads the run's record again once its supervisor is gone, so a child that started in the meantime is ended and not left training behind a run marked stopped; on Windows a supervisor that vanishes as it is asked no longer ends the command with an error.
- `tt price` gives the day's mean by the time each price held, as an account does.
- A run renamed while a writer of its last session was still at work is let go by its launcher where it is next seen, and not left naming a process that no longer holds it.
- A live price is applied to the energy used while it held: a stretch of power that crosses a price change or UTC midnight is divided there, where before half of it was priced at each end.
- Pre-flight does not ask again for a dataset that was already in memory when it read the free memory; `data.resident_in_account` says which was done.
- The Trainer uses float16 mixed precision on MPS only with a gradient scaler that was seen to work, and trains in full precision (with an `amp_unavailable` event and a warning) where none does.
- Attribution patching scores its clean and corrupted ends with the same form of the metric, so identical inputs show no gap under Dice; a spec made with `spec.supervised` and judged by its loss gives that loss its targets; and recorded activations are reduced layer by layer as they are produced, not held whole on the device.
- `tt rm` asks again, with the store's lock held, whether a run is being written before it moves it.
- `tt pull` over ssh starts no connection that outlives it (`ControlMaster=no`, `ControlPersist=no`), stops what its transport started when it gives up on it, and copies nothing when the transport has ended but something it started still holds its output.
- A program named without a directory is refused when no absolute directory of `PATH` has it, on every system: an empty or relative entry of `PATH` is never searched.
- `tt pull` counts the transport's answer as it arrives and stops it past the limit, instead of holding all of it in memory first.
- A session resumed without the launcher forgets the previous session's exit code.
- GPU energy judges a gap by the sampling interval the run recorded, when there is one: two samples an hour apart are no longer integrated across.
- A resumed session forgets the previous session's process id and, without the launcher, its supervisor's. A checkpoint is counted only once the manifest names it. `log_artifact` refuses the manifest's name in any letter case or with a trailing dot or space. The queue worker removes only its own lock. `tt repro` gives no pasteable line on Windows for an argument with a comma or an `@`.
- Dashboard: going from one run's page to another's starts a new page, so the first run's name, integrity check and reproducibility result no longer stay over the second run while the buttons act on it. A chart's x axis follows a change between steps and elapsed time. A small result such as 0.0004 is shown with significant digits and not as 0.
- `tt ls --json` preserves its array and adds matching total, limit and truncation metadata to each row.
- Representation and SSL rank reports withhold collapse verdicts when too few examples can reach the threshold; the dashboard explains the sample limit.
- The text fine-tuning memory sample selects intact pairs by combined tokenised length, using the model's tokeniser.


- The dashboard run list defaults to a sortable Result column showing the declared primary metric and its best value; saved column choices remain valid.
- Token attribution hides trailing padding tokens and reports how many were omitted, retaining padding inside a row.
- Embedding scatter plots use their card's width up to 720 pixels, with a wrapping legend at narrow widths.
- The Metrics tab shows charts first, followed by closed logged-once tables whose summaries count their numbers.
- A number under a setting named with the plural `tokens` is recorded: `batch_tokens=3072` was written as `<redacted>` in a run's config and command line, so the batch size of a run was missing from its record and from comparisons. Text under such a name, and anything under `api_tokens` or `hf_token`, is hidden as before.
- A segmentation spec's kinds of image are no longer handed to attribution as class names: every attribution picture of the nuclei example was captioned "fluorescence", the stained images too. They reach the probes and the embedding picture as `group_names`.
- The README shows four pictures of the dashboard, taken from the repository's own nuclei example: a run's System tab, a comparison, a loss surface with the path training took, and the Energy tab (`assets/screenshots/`, each in a light and a dark version).

- A region for a machine's electricity: `tt region` lists, shows and sets one (`energy.region`), from the world down to a country and, where data exists, a zone inside it. Each figure uses the finest level that has data and says which level that is.
- Where the electricity came from: an energy account now splits a run's energy and emissions by source (coal, gas, nuclear, hydro, wind, solar and so on), from Ember's yearly mix of every country, which is bundled. With `energy.live` on, the hours a run really spanned come from a live source instead, fetched once a day: Great Britain and its fourteen distribution regions (NESO), 28 European countries (Energy-Charts), California (CAISO) and New York (NYISO). `tt grid` shows a day. A reported operational intensity and an estimated life-cycle one are labelled apart and never mixed silently.
- A run records, when it starts, its region and which source answers for price, mix and carbon at which level, with the provenance of each (`grid.json`), and its account follows that record when settings change later.
- The dashboard has an Energy tab on a run (energy, cost, carbon, the sources as a bar and a table, the price and the mix through the run, where every figure comes from) and a region picker in Settings with a world map and a searchable list. The dashboard never fetches: it reads what a command has cached. Numbers a run logged once are listed in a table instead of one empty chart each.
- A backend's record now says whether bfloat16 is native on the card, beside whether it computes correctly: a declared fact (`capabilities.bf16_native`, and the CUDA compute capability), read without running anything. A Tesla T4 computes bfloat16 correctly and is not native; a model that fitted in float32 ran out of memory there in bfloat16. `BackendInfo.autocast_dtype()` gives a script the 16-bit type to use on the card it got.
- The memory check can be told the type a script's autocast uses (`autocast_dtype`) and warns when it is bfloat16 on a card without native support, where the estimate cannot count what emulation costs.
- Price providers now record separate licence, commercial reuse, service, key and direct-call terms. `tt price` shows them and provenance retains them. Optional `energy.mirror` reads validated static daily files; Energinet requires a mirror for enterprise installations rather than being marked personal-only. The builder now lives in [reapoch-energy-data](https://github.com/waramos/reapoch-energy-data).
- The analyses can run a model whose forward takes keyword arguments, as the Transformers library's models do: a spec gives `call=lambda model, batch: model(**batch)`. A loader may yield any mapping, and a layer name may end in `:KEY` to read one entry of a module's dictionary output (`1:sentence_embedding`). Before, every analysis that reads activations failed on such a model.
- `tt diagnose` gives the exception a failed run ended with when the run was started with `tt run` (it gave only the exit code), says when a run ran out of memory, and for a run pulled from another machine says that its checkpoints were not copied and when the copy last changed. `tt ls --json` says on stderr when the list was cut. `tt show` prints the memory comparison in GiB with its ratio.
- The embedding picture's legend names its groups (it said "class 0", "class 1" for every project: the names never reached the result). The comparison of runs leaves numbers that every run logged once to its table of last values, where it drew an empty chart for each, and says "not recorded" where no run recorded a section, with a caution for runs started outside a git repository, which were shown as running the same code.
- An account for a run that was recorded on another machine and has no region of its own says that it was given this machine's region and price.
- New York's day-ahead price (`nyiso:ZONE`), and `tt price` uses the price zone of the region in force when no source is named.
- The pre-flight check says at once that it cannot measure a model whose weights are already in half precision, instead of running for many minutes on the CPU.
- After a training, the pre-flight comparison says in a sentence when the run used more than 1.3 times the estimated GPU memory, and why that usually happens: the sample batch was smaller than the largest real one. The text fine-tuning example now builds its sample from the longest texts, and [docs/preflight.md](docs/preflight.md) has the runs that showed it, with one verdict of "fits" that ran out of memory.

- A live electricity price, off unless you name a source: `energy.price_source` takes a zone or tariff of Energy-Charts (European bidding zones), Energinet (Denmark and neighbours), Octopus Agile (Great Britain) or CAISO (California), none of which needs a key. It is fetched once a day, kept in the store, and applied to a run interval by interval; `energy.price_adder_per_kwh` adds your own figure for delivery, fees and taxes; `tt price` shows the day. A wholesale price is labelled as one wherever it appears.
- `examples/experiment_loop/`: a search that changes one setting at a time, decides across seeds, and stops when a budget in Wh or in money is used up, driven through the command line.
- A run's energy counts the part of a pair of power samples that lies inside a training stretch. Pairs that reached past the start or the end were left out, which measured a run of a few seconds as nothing.
- The dashboard's analysis tab opens with every result closed, as a list of headings; a result's charts are built when it is first opened.

- Name energy sensors, account for continued training stages, and report search energy, cost, carbon and estimated energy saved by cuts.

- Include a project AGENTS.md training contract, expose `tt agent template`, and check diagnosis facts against eight synthetic CPU runs.

First public release of Reapoch (package `reapoch`, import `training_tracker`, CLI `tt`).

### Recording a run

- `tt.init`, `run.log`, `run.log_artifact`, `run.event`, `run.timed`, `run.phase`, `run.checkpoints`, `run.dataset`, `run.data_selection`, `run.should_stop`, and `run.finish` record runs to local files using only the Python standard library, with an optional `Trainer` (`training_tracker.trainer`) and `export_onnx` fidelity check.
- `tt run` launches a script in its backend environment, overrides config with `key=value`, captures `stdout.log` and `stderr.log`, samples system and GPU telemetry, and records provenance, fallback events, and final state.
- `tt stop` (`--at epoch`, `--cancel`) asks a run to stop at a step or epoch boundary, which the `Trainer` and a script that checks `run.should_stop` honour, and `tt resume` continues it as one series; `SIGTERM` and `SIGHUP` stop runs on POSIX like Ctrl+C.
- A run records its seed, a question, a prediction and a baseline declared before it starts (`tt run --question --predict --baseline`), and the models, checkpoints and parent runs it was declared to start from.
- `tt run --detach` (`--json`) starts a run in a background session that outlives the terminal or SSH connection and writes supervisor messages to `supervisor.log`.
- `tt demo` runs a plain-Python logistic-regression training (`training_tracker.demo`) in project `demo` with `key=value` overrides, and [docs/tutorial.md](docs/tutorial.md) walks through a ten-minute introduction.
- `run.declare_metric` and `run.declare_task` record metric directions, splits, reductions, units and primary metrics in `declarations.json` so `tt ls`, `tt show`, `tt compare` and `tt diagnose` report best values without guessing from metric names.
- Optional `TrackerCallback` classes in `training_tracker.integrations.transformers` and `training_tracker.integrations.lightning` record config, metrics, checkpoint events, exceptions and stop requests without changing training loops.
- `examples/finetune_text/` fine-tunes a sentence-embedding model and a small language model on arXiv titles and abstracts through the Transformers callback, with a `--tiny` mode that needs no download.
- `tt ls`, `tt show`, `tt validate`, `tt tag`, `tt log-entry`, and `tt home` (`--path`, `--json`) list, inspect, validate, annotate, and draft experiment-log entries for runs.
- `tt metrics`, `tt logs` (`--traceback`, `--follow`), `tt wait`, and `tt status` read metric histories, bounded output/tracebacks, completion states and live work using shared exit codes (0–7, 130) and a strict `--json` contract ([docs/json.md](docs/json.md)).
- `tt diagnose` (`--json`) reports evidence-backed facts across completion, non-finite numbers, backend status, declared metrics, validation, curve changes and step time without guessing or running code.
- `tt ls` says how many runs it left out, `tt rm` refuses a run that is still running and takes `--dry-run`, every subcommand's help ends with an example, a mistyped option gets a "did you mean", and JSON error documents carry a `hint` or `candidates` where the tool knows them.
- `tt energy` (`--json`) integrates recorded `gpu/power_w` telemetry to estimate GPU energy, optional entered rest-of-machine power and electricity cost, and grid carbon from `[energy]` settings or the bundled Ember table ([docs/energy.md](docs/energy.md)).
- `tt show` and `tt compare` include a run's energy, labelled as the GPU's draw while the run was alive when the run itself ran on the CPU, and `tt compare` gives energy per unit of improvement when the runs share a declared primary metric.
- `tt queue add`, `tt queue ls`, `tt queue run`, `tt queue rm`, `tt queue stop`, and `tt queue clear` queue and execute jobs one at a time.
- `tt trace`, `tt verify`, `tt repro`, `tt promote`, `tt models`, and `tt models-rm` trace lineage, verify file hashes, check reproducibility, and manage registered models.
- A pre-flight memory check (`training_tracker.torch.preflight`: `check`, `estimate`, `compare`; and `tt preflight --spec`, with `--like RUN` and `--eval-batch-size N`) runs a small forward and backward pass on the CPU, estimates what training and evaluation will need on the GPU, in host memory and on disk, and refuses a training that cannot fit, once, with an account of where the memory goes and what batch size would fit. It records the estimate, a refusal and the measured peak (`preflight`, `preflight_refused`, `preflight_comparison`), and `tt show` and `tt diagnose` report them. `TT_PREFLIGHT=warn` warns instead and `off` skips it. The three examples call it. Compared with 54 real trainings on one card: see [docs/preflight.md](docs/preflight.md).
- A checkpoint is forced to disk before it is recorded. A resume skips a checkpoint whose size differs from its record and says so (`checkpoint_damaged`). `tt verify` and `tt diagnose` say what a machine that stopped while writing left behind, and `tt verify` reports the checkpoints of a pulled run as not copied instead of missing.
- A stale run's duration ends at its last write; `tt diagnose` says when an imported run's output is missing because the bundle left it out.
- On Linux the AMD probe records junction and memory temperature and fan speed beside the edge temperature, and a run keeps their peaks.
- The Transformers callback declares a metric when it first logs it and leaves a script's own declarations alone (`run.declarations`), and keeps a backend record the script already checked. Model and tokenizer settings such as `pad_token_id` and `token_dropout` are no longer hidden as credentials.

### Environments and backends

- `select_device` and `tt doctor` (`--smoke`) select among `rocm`, `cuda`, `directml`, `mps`, and `cpu`, check numerical parity and mixed-precision speed against CPU, and flag fallbacks or unsupported GPU builds.
- Added the Intel `xpu` backend and `--torch xpu` environment preset for Linux and Windows, tested against fakes only (not run on an Intel GPU). On XPU a gradient scaler is created only when the card reports float64 support.
- `scripts/remote_check/intel.sh` and `intel.ps1` are a check kit for someone who owns an Intel GPU, like the one for Macs; it has run against fake tools only.
- `tt env tools`, `tt env create` (`--tool`, `--torch`, `--gpu-target`, `--set analysis`, `--register-as`, `--dry-run`), `tt env list`, `tt env check`, `tt env remove` (`--delete`), and `tt project new` create and check environments for `uv`, `pixi`, `venv`, `conda`, and `mamba`.
- `tt config` (`show`, `path`, `get`, `set`, `unset`, `init`, `validate`, `trust`, `untrust`) manages layered `config.toml`, `tt.toml`, and `tt.local.toml` settings and approves local machine settings.

### Comparing runs

- `tt compare` lists differences across config, code, data, environment, hardware, and backend alongside metrics, cautions, and per-backend step timings.
- `tt compare <run> --same` finds runs sharing named fields (`project`, `group`, `config`, `code`, `data`, `environment`, `hardware`, `backend`, or `config.KEY`), and `trash:<name>` compares a run with a trashed copy.
- `tt report` writes self-contained HTML reports with inline SVG charts and Markdown companions.

### Search

- `tt sweep` queues `--grid` or `--random` sweeps, and with `--cuts` runs foreground successive-halving searches with epoch budgets (`run.should_stop(at="epoch", epoch=...)`), `--within` deadlines, `--space` ranges, `--audit`, and optional `--sampler optuna`.
- `tt sweep noise`, `tt sweep plan`, `tt sweep report`, `tt sweep continue`, and `tt sweep ls` measure seed spread, forecast time and disk use, compare cut margins against noise, and continue paused searches.
- `ShareSampler`, `stratified_subset`, and `constant_with_cooldown` in `training_tracker.torch.data` provide per-epoch data shares, recorded subsets, and cut-friendly schedules.
- `tt sweep --cut-window N` ranks a cut on the mean of each candidate's last N values (default 3; 1 ranks on the epoch of the cut alone). The report words a cut as "clear of seed noise at this epoch", says where the noise was measured and which cuts the audit covers, and `tt sweep plan` says which run its pace comes from and counts the audit. `tt ls` shows a continued candidate's training time without the time it waited.

### Analyses

- `tt analyze` (`--check`, `--what`, `--spec`, `--checkpoint`, `--option`) and `tt analyses` run and inspect 27 analyses covering loss landscapes and sharpness, attribution and SHAP (`gradient_shap`, `kernel_shap`, `deep_shap`), representations (`cka`, `probe`, `embedding`, `ssl`, `latent`), hidden units (`ablation`, `dead_units`, `sparse_autoencoder`), and interventions over time (`activation_patching`, `attribution_patching`, `steering`, `timeline`, `m_phate`).
- Analysis metrics may receive their batch; segmentation interventions default to per-image Dice against true masks, with the original foreground-share fallback without targets.
- `training_tracker.analysis.spec` provides `build(request)` factories (`classification`, `segmentation`, `regression`, `supervised`) that record what the spec chose, alongside shared data passes, stacked landscape evaluation, `ActivationRecorder`, and `GradientMonitor`.

### The dashboard

- `tt serve` (`--host`, `--port`, `--no-browser`, `--allow-actions`) and `tt reindex` serve the local dashboard on `127.0.0.1:8765` with a SQLite index and live server-sent events.
- Pages cover Runs, Run detail, Compare, Hardware, Queue, Models, Environments (plan and copyable command by default, or execution with `--allow-actions`), and Settings (appearance only).

### Remote machines

- `tt remote add`, `tt remote ls`, and `tt remote rm` configure `ssh://` and `colab://` remotes using the user's own `ssh` client (`BatchMode=yes`) and a standard-library remote agent.
- `tt pull` (`--follow`, `--run`, `--checkpoints`) copies new runs and appended bytes incrementally into the local store and marks pulled runs as untrusted.
- `scripts/remote_check/` (`job.py`, `colab.sh`, `colab.ps1`, `mac.sh`) checks Reapoch end to end on another machine and brings back bundles and diagnostics.

### Storage

- `[checkpoints]` (`keep_last`, `best_metric`, `mode`, `keep_every`, `keep_improved`) enforces checkpoint retention during training.
- `tt storage` (`--saves`, `--checkpoint-size`, `--keep-last`, `--keep-every`, `--keep-improved`) splits a run's disk usage by part and forecasts storage for longer runs.
- `tt rm`, `tt restore` (`--force`, `--allow-changed`), and `tt gc` (`--apply`) move deleted runs to a sealed, journalled trash under a file lock and reclaim space from old checkpoints and expired trash entries (dry run by default).

### Agents

- Agent mode (`TT_AGENT=1`, [docs/agents.md](docs/agents.md)): commands that delete, overwrite, run a spec or reach another machine need `--yes`; a requested backend that is unavailable is an error; one GPU job runs at a time; `tt sweep` and `tt queue run` take `--max-runs` and `--max-minutes`; runs that came from elsewhere are marked in JSON. `tt stop RUN --kill` ends a run that ignores stop requests.
- `skills/reapoch-read` and `skills/reapoch-run` provide read-only run diagnosis and user-approved execution guidance for coding agents using `tt`, shipped inside the wheel and installed into a chosen directory with `tt agent install --to PATH [--dry-run] [--force]` (`tt agent path` prints the packaged location; each installed `SKILL.md` is stamped with the `tt` version).

### Documentation and packaging

- Added the stability policy ([docs/stability.md](docs/stability.md) and [README.md](README.md#stability)) defining the public surface, `0.x` compatibility promises, and the one-minor-version deprecation rule.
- Derived package metadata version from `training_tracker.__version__`, added a PyPI package description ([docs/pypi.md](docs/pypi.md)), added a clean-venv wheel smoke job on Linux and Windows to CI, and split building from trusted publishing (PyPI and manual-dispatch TestPyPI) in `.github/workflows/publish.yml`.

### Privacy

- Runs stay in the local store (`0700` directory permissions on POSIX) with allow-listed environment variables and `<redacted>` scrubbing of credential-shaped arguments and config values.
- `[capture]` settings, `tt export`, `tt show --json` and the dashboard API omit or shorten machine-identifying paths and local details; `tt import` keeps what a bundle holds apart from its launch and process details; while `scripts/scan_secrets.py` (`pixi run --frozen secrets`, `secrets-history`) scans the working tree and history for secrets.

### Known limits

See [docs/limits.md](docs/limits.md) for the full list of what has been tested and what has not. The main limits in this release are:

- **Narrow real-hardware coverage:** tested mainly on Windows 11 and Ubuntu Linux with one Radeon RX 5700 XT (ROCm nightly on Linux) and Google Colab Tesla T4, L4 and A100 cards (CUDA); CUDA on Windows and other NVIDIA or AMD cards are untested, and Apple Silicon (`mps`) and macOS probes have run against fakes only.
- **Partial real-world coverage for environments, search, and analyses:** `tt env create` has run four real PyTorch installs (and one `--set analysis`) with `uv` only (`conda` and `mamba` are untested); `tt sweep --cuts` has run one real model search on a CPU and one on a GPU; and analyses have been exercised on small models (MNIST VAE and nuclei U-Net).
- **Limited real-host testing for `tt pull` and the trash:** `tt pull --follow` has run against a local store and Colab SSH, not a real `ssh://` host; `tt rm` and `tt restore` have run by hand on Linux only, while Windows file-locking behaviour is covered only by automated tests ([docs/windows-check.md](docs/windows-check.md)).
- **One GPU on one local machine:** no multi-GPU orchestration, no dashboard authentication, and starting runs remotely (`tt run --on`) is not yet built.
