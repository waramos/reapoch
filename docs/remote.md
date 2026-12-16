# Remote training: where this is going

**Status: step 2 is built** (`tt remote`, `tt pull`). It has been run against a second store on the same machine, through the `local://` transport, which runs the same remote program without a shell, and through `colab ssh` against a Colab T4 session, following the remote check's runs while they trained. The `ssh://` transport has not yet been run against a real host. Steps 3 and 4 are still design, written down so that they can be built in order and argued with first.

The tracker is local-first: a run is a directory of plain files, and the dashboard reads those files. That is also what makes remote training tractable. A run on another machine is still a directory of plain files; the only question is how they get to where you are looking.

## What you can do today

**Watch a run on another machine.** Start the dashboard there and reach it through an SSH tunnel:

```
# on the remote machine
tt serve --no-browser

# on your machine
ssh -L 8765:127.0.0.1:8765 you@remote-host
```

Then open `http://127.0.0.1:8765` locally. The server on the remote machine still listens on its own loopback address only; the tunnel is the only way in, and SSH is what authenticates you. To the server a tunnelled request looks like a local one, so nothing about the tracker has to change for this.

**Train over SSH without `tmux`.** `tt run --detach -- python train.py` on the remote machine starts the run in a background session of its own and returns at once, so the run goes on when the SSH connection closes. `tt logs ID --follow`, `tt wait ID` and `tt stop ID` work from any later connection. See [commands.md](commands.md#run-in-the-background).

**Pull runs home, live or finished.** `tt remote add` and `tt pull`, step 2 below. A Colab session is reached through `colab ssh`, so hosted Colab notebooks count as SSH remotes. [commands.md](commands.md#follow-runs-on-another-machine) has the commands.

**Bring a finished run home by hand.** `tt export` on the remote machine, copy the bundle, `tt import` locally. An imported run is marked as such and nothing it recorded is ever executed here. To import a newer bundle of a run that is in the store already, add `--force`: the new copy replaces the old one, which moves to the store's `trash` folder and is deleted by `tt gc` after `trash_days` (30 by default). Until then `tt compare <run> trash:<name>` sets the two copies side by side, and `tt restore <name> --force` swaps them back. This is also the path for machines no transport reaches, such as a Kaggle notebook.

## The plan, in the order it should be built

### Step 2: pull runs from a remote store (built)

Command usage and remote URL options are in [commands.md](commands.md#follow-runs-on-another-machine). Internally:

- Transport is the user's own `ssh` client, or `colab ssh -s SESSION` for Colab (neither needs `tar` or `rsync` on the far side). `tt pull` sends a small standard-library program (`remote/agent.py`) on standard input behind a fixed one-line bootstrap (requiring Python 3.8+ on the remote).
- The agent walks the remote store and returns a tar stream of changes: append-only files from the byte offset already copied, other files whole when size or modification time changed. `control/`, links, and checkpoints (unless `--checkpoints` is passed) are never sent. One pull brings at most 256 MiB of one file. A log that has grown past that still sends its new lines, since only they are sent. A file with more than that to send, such as a large checkpoint, is not copied: `tt pull` names it and its size on standard error, once, and it has to be copied by another route. The local side checks what arrives against what it asked for, and refuses a run or a checkpoint it did not ask for and anything past 512 MiB in one pull. When the remote has more than that to send it stops, `tt pull` says that the run it stopped at is not whole yet, and the next pull goes on from there. Without `--checkpoints`, `tt pull` ends with one line saying how many checkpoint files, and how many bytes, stayed on the remote, and another for any too large for a pull to bring; with `--follow` the line is repeated only when the count changes, and once at the end.
- Per-remote copy state lives in `remotes/<name>.json` in the local store. Nothing is appended locally to a pulled run's files, because the remote copies keep growing.
- A pulled run records its remote name and is treated like an imported run (untrusted, never executed locally, validated on arrival).
- A run whose working directory is not inside a git checkout, as on a machine that was sent only the script, has no commit to read. A launcher that sets `REAPOCH_LAUNCH_GIT_COMMIT` (the full 40- or 64-digit lowercase hex hash) and `REAPOCH_LAUNCH_GIT_DIRTY` (`true` or `false`) for the training process has them recorded as the run's code, with `source: "launcher"` ([json.md](json.md#show)). A checkout around the run's working directory comes first. Only the hash and the flag are recorded; neither variable is copied into the recorded environment. The Lausanne example's Colab job sets them (`examples/lausanne_mra/job.py`).
- `--since` and `--project` filters are not built yet; `--run` selects single runs.
- `scripts/remote_check/colab.sh` ([remote-check.md](remote-check.md)) and `examples/lausanne_mra/colab.sh` follow the session with `tt pull --follow` while its job runs.

### Step 3: start a run on a remote machine

```
tt remote bootstrap lab          # copy the tracker's standard-library-only package to the remote
tt run --on lab --backend cuda -- python train.py lr=1e-3
tt stop RUN                      # reaches the remote run through its stop file
tt stop RUN --at epoch           # finish the epoch before stopping
tt stop RUN --cancel             # withdraw a request before the script acts
```

- The tracker's SDK and launcher have no dependencies, so "installing" it remotely is copying one directory. `bootstrap` does that and records the version.
- `tt run --on` starts the remote machine's own `tt run` over SSH in the directory that mirrors the local project (by default the same path relative to the home directory; configurable per remote). The remote records the run in its own store, with its own hardware and environment, exactly as a local launch would. The local side then follows it with the pull from step 2.
- Code is not copied by default. The remote working tree is expected to be a checkout of the same repository; the commit and dirty state recorded on both sides make a mismatch visible in `tt compare`. An explicit `--sync` that pushes the working tree is a later option.
- Environments on the remote are created there, with the same `tt env create` that works locally.

### Step 4: the dashboard knows about remotes

- A Remotes page lists the configured remotes, when each was last pulled, and what is running there.
- The run list shows where a run lives, and a live remote run updates like a local one.
- Starting or stopping anything remote from the browser is subject to the same rule as every other action: off unless the dashboard was started with `--allow-actions`.

### Virtual machines and cloud instances

A VM is a remote machine with a lifecycle. Once it is reachable by SSH, steps 2 to 4 apply unchanged. What a VM adds is creating and destroying the machine, which belongs to the cloud provider's own tools. The plan is to stay out of that: document the two or three commands that put a fresh instance into a state where `tt remote add` and `tt remote bootstrap` work, and treat hosted notebooks that offer no SSH, such as Kaggle, through bundles; Colab is reached through `colab ssh` (step 2).

## Security rules this design must keep

1. **SSH is the only transport, and it is the user's own.** The tracker never handles a password or a private key, never turns host-key checking off, never forwards an agent, and runs `ssh` with `BatchMode=yes` so that it fails instead of prompting where nobody can answer.
2. **Remotes are machine settings.** Which hosts to contact is never read from a file that arrives with a project.
3. **No command is built by pasting strings together.** The local side passes an argument list; the remote command line is produced by one quoting function with tests for every character a path or an argument can hold.
4. **What comes back is untrusted.** A pulled run goes through the same checks as an imported bundle: names that could leave the run directory are refused, records of the wrong shape are ignored, a `launch.json` or `status.json` nested too deeply to rewrite is refused, and nothing in it is executed.
5. **The local store's privacy rules hold.** A pulled run keeps its remote host details in its `local` block, which exports and the dashboard API already leave out.
6. **The browser can look, not act,** unless actions were switched on when the dashboard was started.

## Open questions

- How should a run that exists both locally and remotely be reconciled after it was resumed on one side?
- Is a few seconds of delay acceptable for live charts, or is a streamed channel over the same SSH connection worth its complexity?
- Should `tt pull` verify checkpoint hashes on arrival by default, given their size?
- Windows as the remote side: `tar` and OpenSSH are both present on current Windows, but path quoting differs and needs its own tests.

## Why not now

Step 1 needed nothing. Step 2 is a contained piece of work and the right next one. Steps 3 and 4 touch the launcher, the supervisor's stop and resume logic and the dashboard at once, and each needs a second machine in the test loop. Building them before the local experience is settled would mean redoing them.
