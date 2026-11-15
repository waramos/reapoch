# Remote training: where this is going

**Status: a plan.** The first section uses only what exists today, but it has not yet been tried against a real second machine. Everything after it is design, written down so that it can be built in order and argued with first.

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

**Bring a finished run home.** `tt export` on the remote machine, copy the bundle, `tt import` locally. An imported run is marked as such and nothing it recorded is ever executed here. This is also the path for machines you cannot reach by SSH, such as a hosted notebook.

## The plan, in the order it should be built

### Step 2: pull runs from a remote store

```
tt remote add lab ssh://you@remote-host/home/you/.training-tracker
tt remote ls
tt pull lab [--since 7d] [--project NAME] [--follow]
```

- A remote is a name for an SSH destination and the path of a store on it. Remotes are **machine settings** (`[remotes]` in your own settings file), so a project's committed file cannot add one.
- `tt pull` copies run directories into the local store. The run format makes this cheap: metric and event files are append-only, so a second pull copies only the bytes after what is already here. Checkpoints are large and are left behind unless asked for (`--checkpoints`), or fetched one at a time when something needs them.
- `--follow` keeps pulling while a run is live, so the local dashboard shows a remote run a few seconds behind.
- A pulled run is recorded with the name of the remote it came from. Like an imported run it is never executed here, and its files are checked on arrival the same way a bundle's are.
- Transport is the user's own `ssh` client, with `tar` on the far side. No `rsync` requirement, because Windows does not ship it.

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

A VM is a remote machine with a lifecycle. Once it is reachable by SSH, steps 2 to 4 apply unchanged. What a VM adds is creating and destroying the machine, which belongs to the cloud provider's own tools. The plan is to stay out of that: document the two or three commands that put a fresh instance into a state where `tt remote add` and `tt remote bootstrap` work, and treat hosted notebooks, which offer no SSH, through bundles.

## Security rules this design must keep

1. **SSH is the only transport, and it is the user's own.** The tracker never handles a password or a private key, never turns host-key checking off, never forwards an agent, and runs `ssh` with `BatchMode=yes` so that it fails instead of prompting where nobody can answer.
2. **Remotes are machine settings.** Which hosts to contact is never read from a file that arrives with a project.
3. **No command is built by pasting strings together.** The local side passes an argument list; the remote command line is produced by one quoting function with tests for every character a path or an argument can hold.
4. **What comes back is untrusted.** A pulled run goes through the same checks as an imported bundle: names that could leave the run directory are refused, records of the wrong shape are ignored, nothing in it is executed.
5. **The local store's privacy rules hold.** A pulled run keeps its remote host details in its `local` block, which exports and the dashboard API already leave out.
6. **The browser can look, not act,** unless actions were switched on when the dashboard was started.

## Open questions

- How should a run that exists both locally and remotely be reconciled after it was resumed on one side?
- Is a few seconds of delay acceptable for live charts, or is a streamed channel over the same SSH connection worth its complexity?
- Should `tt pull` verify checkpoint hashes on arrival by default, given their size?
- Windows as the remote side: `tar` and OpenSSH are both present on current Windows, but path quoting differs and needs its own tests.

## Why not now

Step 1 needed nothing. Step 2 is a contained piece of work and the right next one. Steps 3 and 4 touch the launcher, the supervisor's stop and resume logic and the dashboard at once, and each needs a second machine in the test loop. Building them before the local experience is settled would mean redoing them.
