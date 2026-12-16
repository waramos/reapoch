# Environments

`tt run --backend NAME` runs a training command in the environment your settings name for that backend. `tt env` creates such an environment, and `tt project new` creates a project directory to go with it.

## The idea

Each backend needs its own build of PyTorch, and two builds cannot share an environment. Map each backend to its environment under `[backends.environments]` in your global settings or `tt.local.toml` (see [configuration.md](configuration.md#backendsenvironments) for all entry forms).

`tt env create` creates an environment with the tool you choose (uv, pixi, venv, conda or mamba), installs the right PyTorch build from the right package index, and with `--register-as` writes the `[backends.environments]` entry. It never installs the tracker itself into the environment: the launcher makes the tracker importable so the environment holds only what your training script needs.

Everything `tt env create` is about to do is a list of steps, and `--dry-run` prints that list instead of running it. Nothing happens that is not in the list.

Before trusting a backend, and after every change to a nightly build, run `tt doctor --smoke`. It trains two small models on each configured backend, a fully connected one and a convolutional one with batch normalisation, compares the numbers with the CPU, checks features (mixed precision, half precision, memory statistics), and times mixed precision against full precision. On one Radeon RX 5700 XT with one nightly ROCm build, it measured mixed precision at 0.23x the speed of full precision on a convolutional model (that card has no half-precision matrix hardware; that figure is for one card and build, not a general result). The Trainer warns if you enable mixed precision on a backend where it was measured as slower.

## Quick start

```
> tt env tools                                                         # what is installed
> tt env create cpu-env --tool uv --torch cpu --register-as cpu --dry-run   # what would run
> tt env create cpu-env --tool uv --torch cpu --register-as cpu
> tt env check cpu-env                                                 # does it start, what does it have
> tt run --backend cpu -- python train.py
```

To start a project with an environment inside it:

```
> tt project new ~/ml/vae --tool uv --torch cpu
```

## `tt env tools`

Shows which of the five tools are installed, with their versions, and which PyTorch builds apply to this machine (sample output captured on Windows):

```
> tt env tools
TOOL   VERSION  FOUND
-----  -------  --------------------------------------------
uv     0.13.6   D:\tools\uv.exe
pixi   0.76.2   D:\tools\pixi.exe
venv   3.14.0   D:\python\python.exe
conda  -        not installed (see https://docs.conda.io/)
mamba  -        not installed (see https://mamba.readthedocs.io/)

PyTorch builds on this platform (win32):
  none      available                    -
  cpu       available                    torch torchvision
  cuda      available                    torch torchvision
  rocm      available                    torch[device-{gpu_target}] torchvision[device-{gpu_target}] torchaudio
  directml  available                    torch-directml
```

Each build is followed by a line of notes, left out here. `--json` prints the same as JSON.

A tool is looked for in the directories of `PATH` and nowhere else. It is asked for its version with `--version`. venv is part of Python, so it is always there: it is the Python that runs `tt`.

## `tt env create`

```
tt env create NAME --tool {uv,pixi,venv,conda,mamba} [--path DIR | --in-store] [--python VERSION]
              [--torch {none,cpu,cuda,rocm,xpu,directml}] [--gpu-target gfxNNNN] [--with PACKAGE ...]
              [--set {analysis}] [--index-url URL] [--register-as BACKEND] [--global | --local]
              [--dry-run] [--yes]
```

| Option | What it does |
|---|---|
| `NAME` | What the tracker calls the environment. It starts with a letter or a digit and holds at most 64 letters, digits, `.`, `_` or `-`. |
| `--tool` | The tool that creates it. It must be installed. |
| `--gpu-target` | With `--torch rocm`, the GPU target from AMD's lookup table, such as `gfx1010`, for AMD's own build. On Windows the tracker recognises the GPU name without it. On Linux, without it, PyTorch's own ROCm build is installed. macOS and the other builds refuse this option. |
| `--path DIR` | Where the environment goes. `~` is the home directory, and a relative path starts at the working directory. For pixi it is the directory that holds, or will hold, `pixi.toml`. For the other tools the directory must not exist yet. |
| `--in-store` | Put the environment into the store, at `envs/NAME`, also when you are inside a project. Not together with `--path`. |
| `--python VERSION` | The Python version, written like `3.12`. The default is `3.12`. For venv the default is the Python that runs `tt`, because venv builds on an interpreter that is already installed. For pixi in a directory that already has a `pixi.toml` there is no default: the Python that manifest asks for stays. |
| `--torch PRESET` | A PyTorch build from the [table below](#pytorch-builds). The default is `none`. |
| `--with PACKAGE ...` | Extra packages by name, such as `numpy`, `numpy>=2` or `name[extra]==1.2`. At most 40. An address, a path, an option or a name that ends like an archive (`x.zip`, `x.whl`, `x.tar.gz`) is refused. |
| `--set NAME` | A named set of extra packages, installed with the `--with` packages after PyTorch, so it never chooses the PyTorch build. `analysis` is `captum`, `shap`, `scikit-learn`, `umap-learn` and `matplotlib`: of these the tracker's own analyses use only `captum`, for `deep_shap`; the others are what analysis work beside the tracker usually wants. All are under MIT or BSD licences. `tt env tools` lists the sets. |
| `--index-url URL` | A package index to take the PyTorch build from in place of the preset's own, for another CUDA version or a mirror. Without `--torch` it is the index for the `--with` packages. |
| `--register-as BACKEND` | Use the environment for a backend: writes `backends.environments.BACKEND` as the last step. |
| `--global`, `--local` | With `--register-as`: write to the global settings file, or to the project's `tt.local.toml`. |
| `--dry-run` | Print what would be done and do nothing. |

**Where it goes without `--path`.** Inside a project, into the project: `.venv` for uv and venv, the project directory itself for pixi, `.conda` for conda and mamba. Outside a project, or with `--in-store`, to `envs/NAME` in the store.

**What a dry run prints.** One line per step. A line that does not start with `#` is a command with the arguments it would be run with, quoted where a shell would need it. The other lines say which directory is created and which file is written. A dry run only looks: it finds the tools, asks each for its version and checks the request. It creates and changes nothing (sample output captured on Windows):

```
> tt env create demo --tool uv --torch cuda --with einops --register-as cuda --dry-run
# create the directory D:\ml-runs\envs
D:\tools\uv.exe venv D:\ml-runs\envs\demo --python 3.12
# write D:\ml-runs\envs\demo\.tt-env.json: Mark the directory as created by the tracker
# write D:\settings\envs.json: Record the environment in the tracker's list
D:\tools\uv.exe pip install --python D:\ml-runs\envs\demo\Scripts\python.exe --default-index https://download.pytorch.org/whl/cu132 torch torchvision
D:\tools\uv.exe pip install --python D:\ml-runs\envs\demo\Scripts\python.exe einops
# write D:\settings\config.toml: Use the environment for backend cuda: set backends.environments.cuda in config.toml (global)
```

**Registering for a backend.** `--register-as` writes one machine setting, by the rules of [`tt config set`](configuration.md#tt-config). Inside a project it goes to `tt.local.toml`, outside a project to the global file, and `--global` or `--local` choose. A `tt.local.toml` that this command creates is approved with it. One that was already there in a project you have not approved is never approved on the way: the command refuses before it creates anything, and tells you to read the file and run `tt config trust`.

**If something is wrong with the request**, every problem is listed at once and nothing is created (sample output captured on Windows):

```
> tt env create demo --tool conda --torch directml --python 3.13
tt env create: 2 things need to change
  - conda is not installed: it was not found on PATH (see https://docs.conda.io/)
  - the directml build of PyTorch cannot be used here: needs Python 3.9 to 3.12
```

**If a step fails**, the command stops there and says which step. The environment is marked and recorded before anything is installed into it, so a half-made one is removed with `tt env remove NAME --delete`, not by hand. The same holds after Ctrl+C, which stops the tool that is running together with everything it started. The command line sets no time limit: a PyTorch build is a download of several gigabytes.

Two things are warned about and allowed. A build for a GPU the machine does not seem to have (`--torch cuda` without an NVIDIA GPU) installs and will not find a GPU. The warning comes from the hardware description the tracker keeps in its store, so there is none before the first `tt run`, `tt doctor` or `tt serve` on a machine. That description names one GPU only, so the warning names the GPU it saw: on a machine with a second one, an integrated GPU beside an NVIDIA card for instance, it can be ignored. A Python older than 3.11 gives an environment in which a script cannot import the tracker.

## `tt env list`

Lists every environment the tracker created, and every environment the settings name under `[backends.environments]` (sample output captured on Windows).

```
> tt env list
NAME   TOOL     KIND  PYTHON  TORCH  BACKENDS  EXISTS  CREATED     WHERE
-----  -------  ----  ------  -----  --------  ------  ----------  --------------------
demo   uv       venv  3.12    cuda   cuda      yes     2026-11-14  D:\ml-runs\envs\demo
rocm   by hand  venv  -       -      rocm      yes     -           D:\venvs\example
```

An environment you set up yourself and put into the settings is listed under the name of its backend, with `by hand` as its tool. It can be checked. It is never deleted. Because it goes by the name of its backend, `tt env create` refuses that name for a new environment, which `check` and `remove` could not tell from the other. With `--register-as` for the same backend the name is fine: the new environment then takes the place of the other.

`KIND` is how the launcher starts it: `venv`, `python` (an interpreter, which is what a conda environment is to the launcher) or `pixi`. `EXISTS` says whether its interpreter, or for pixi its manifest, is there. `--json` prints `{"envs": [...]}` with the same fields.

## `tt env check`

Starts the environment's interpreter the way `tt run` would and reports what it finds.

```
> tt env check demo
demo: ok
  python     3.12.7
  torch      2.15.0+cu132
  backend    cuda (NVIDIA GeForce RTX 4070)
  tracker    can be imported
```

`NAME` is an environment, or a backend that has one. The interpreter runs one fixed script that ships with the tracker; nothing you type reaches its command line. The exit code is 0 when the interpreter started and the tracker can be imported in it, and 1 otherwise, with the reason on a `problem` line. An environment without PyTorch is fine: `torch` then reads `not installed`. Only the environment's own PyTorch counts. The interpreter is started with the tracker on its search path, and if the tracker is installed in the ordinary way that is a whole `site-packages` directory: a torch that lies there, beside the tracker and outside the environment, is not reported as the environment's.

## `tt env remove`

```
tt env remove NAME [--delete]
```

Without `--delete` it forgets the environment: it takes it off the tracker's list and removes every `backends.environments` entry that points at it, in the global file and in the `tt.local.toml` in effect. Nothing on disk is touched. `NAME` may be a backend, which means the environment that backend uses.

With `--delete` it also deletes the directory, under the conditions in [How removal is guarded](#how-removal-is-guarded). If the delete is refused, nothing is forgotten either (sample output captured on Windows).

```
> tt env remove demo --delete
Forgot the environment demo.
Removed the setting backends.environments.cuda (global).
Deleted D:\ml-runs\envs\demo
Its packages may still take space in the cache they were installed from; `uv cache clean` empties that cache.
```

The last line matters for disk space. uv, pip, pixi and conda install from a cache of their own, and uv and pixi link an environment's files into it instead of copying them. Deleting the environment then frees nothing until the cache is emptied: on one Linux machine a deleted 5.5 GB environment came off the disk only with `uv cache clean`, which freed 23 GiB of builds that no environment used any more. The command names the cleaner of the tool that made the environment (`pip cache purge`, `pixi clean cache`, `conda clean --all`). It empties the whole cache, so the next install downloads again.

## `tt project new`

```
tt project new DIR [--name NAME] [--git] [--no-agents-md] [--tool TOOL ...]
```

Creates a project: the directory if it is not there, and four files in it.

| File | What it holds |
|---|---|
| `tt.toml` | The commented starter file of `tt config init --project`, with the project's name filled in. |
| `train.py` | A small training loop that uses the tracker and nothing outside the standard library, so it runs in any environment. It fits a straight line. Replace the data, the model and the loop with your own. |
| `.gitignore` | `tt.local.toml`, the environment directories `.venv/`, `.conda/` and `.pixi/`, the marker `.tt-env.json`, and Python's cache files. |
| `AGENTS.md` | Instructions for a coding agent that works in the project: the commands that matter, what needs your say-so, and a training contract (splits, the metric that decides and its direction, the baseline, how the checkpoint is chosen) for you to fill in. `--no-agents-md` leaves it out; `tt agent template` prints it for a project that already exists. |

A file that is already there is never replaced. A directory that already has a `tt.toml` is refused. A `train.py`, `.gitignore` or `AGENTS.md` that is already there is kept and said to be kept.

`--name` is the project's name; the default is the name of the directory. `--git` also runs `git init` there.

With `--tool` an environment is created inside the directory exactly as `tt env create` would, in the project's default place. The options of `tt env create` apply: `--python`, `--torch`, `--with`, `--index-url`, `--register-as`, `--global`, `--local` and `--dry-run`. `--env-name` is what the tracker calls the environment; the default is the project's name with every character a name cannot hold replaced by `-`.

`--register-as` writes to the new project's own `tt.local.toml`, with or without `--local`, wherever you typed the command: the environment is that project's, so `tt run --backend NAME` finds it when you are in the new project, and no other project is changed. The command creates that file and approves the new project with it. If the directory already holds a `tt.local.toml` and has not been approved, the command refuses before it creates anything. `--global` writes to the global settings file instead.

```
> tt project new ~/ml/vae --tool uv --torch cpu --git
```

## How each tool is driven

No shell is used anywhere. Each command is a list of arguments whose first element is the full path of the tool, as it was found on `PATH`, or of the environment's own interpreter.

| Tool | Create | Install packages | What the settings record |
|---|---|---|---|
| venv | `PYTHON -P -m venv DIR` | `DIR/python -P -m pip install ...` | `{ venv = "DIR" }` |
| uv | `uv venv DIR --python VERSION` | `uv pip install --python DIR/python ...` | `{ venv = "DIR" }` |
| pixi | `pixi init DIR`, unless a `pixi.toml` is there; then `pixi add --manifest-path DIR/pixi.toml python=VERSION.*` | `pixi add --manifest-path DIR/pixi.toml --pypi ...` | `{ pixi = "default", manifest = "DIR/pixi.toml" }` |
| conda | `conda create --yes --prefix DIR python=VERSION pip` | `DIR/python -P -m pip install ...` | `{ python = "DIR/python" }` |
| mamba | as conda, with `mamba` | as conda | as conda |

`DIR/python` stands for the interpreter inside the environment: `Scripts\python.exe` on Windows and `bin/python` elsewhere for a virtual environment, and `python.exe` at the top of a conda environment on Windows.

**Where a command starts.** Every path in a command is absolute, and every command is started in an empty directory that the tracker makes for it in the store, under `envs/.work`, and removes when the work is done. It is never started in the directory you typed `tt` in, in the project, or beside the new environment. A program reads files in the directory it starts in without being asked to: Python run with `-m` imports a module from there before its own library, pip takes a package named like an archive for a file there, and uv reads a `uv.toml` there. Those directories may hold files that arrived from elsewhere; the empty one holds nothing. `-P` tells Python the same thing once more: do not search the directory you were started in. Python knows the option from 3.11, so an older interpreter is started without it.

Details that differ by tool:

- **venv.** `PYTHON` is the Python that runs `tt`. For another `--python` version an interpreter of that version must be installed: it is looked for as `python3.12` on `PATH`, and on Windows through the `py` launcher. If there is none the command says so; uv, pixi, conda and mamba fetch Python themselves.
- **uv.** A package index is given with `--default-index`. A uv older than 0.4.23 does not have that option and is given `--index-url`.
- **pixi.** The environment is the default environment of a pixi workspace, so its directory is your project directory. Packages are added as PyPI dependencies. A package index is given with `pixi add --index`, which needs pixi 0.70.1 or newer; with an older pixi a build that needs an index is refused, and the message says why. A directory that has a `pyproject.toml` and no `pixi.toml` is refused, because pixi would write its settings into the `pyproject.toml`.
- **pixi, with a `pixi.toml` that is already there.** The manifest is used as it is, with its channels, package indexes and dependencies, so read it first if it is not yours. Without `--python` it is installed with `pixi install --manifest-path DIR/pixi.toml` and keeps the Python it asks for; the tracker then does not know the version, and `tt env list` shows none. With `--python`, `pixi add --manifest-path DIR/pixi.toml python=VERSION.*` replaces the Python requirement of the manifest, and the command warns about that before it starts. The dashboard does not build on such a manifest at all: see [From the dashboard](#from-the-dashboard).
- **conda and mamba.** `pip` is asked for by name, because not every channel's `python` package brings it. PyTorch and the extra packages are then installed with pip, as the PyTorch project's own instructions do.

PyTorch is installed first and from its own index. The extra packages are installed after it from the default index, because PyTorch's index does not carry them.

## PyTorch builds

One table in the code, `src/training_tracker/envs/presets.py`. Each row is the install line of the project that publishes the build, with its source and the date it was looked up in a comment. The CPU, CUDA, ROCm and DirectML rows were looked up on 2026-11-14, when PyTorch's stable release was 2.15.0. The XPU row uses the supplied documentation and wheel facts checked on 2026-11-17. AMD's TheRock row was looked up on 2026-11-15; its stable index carried torch 2.14.0 with ROCm 10.1.0 for Windows.

| Preset | Platform | Packages | Package index | Python |
|---|---|---|---|---|
| `none` | all | | | |
| `cpu` | Linux | `torch torchvision` | `https://download.pytorch.org/whl/cpu` | 3.11 to 3.15 |
| `cpu` | Windows, macOS | `torch torchvision` | the default index | 3.11 to 3.15 |
| `cuda` | Linux | `torch torchvision` | the default index (the CUDA 13.2 build) | 3.11 to 3.15 |
| `cuda` | Windows | `torch torchvision` | `https://download.pytorch.org/whl/cu132` | 3.11 to 3.15 |
| `rocm` | Linux | `torch torchvision` | `https://download.pytorch.org/whl/rocm10.0` | 3.11 to 3.15 |
| `rocm` with `--gpu-target` | Linux, Windows | `torch[device-gfxNNNN] torchvision[device-gfxNNNN] torchaudio` | `https://stable.repo.amd.com/rocm/whl-next/` | 3.10 to 3.14 |
| `xpu` | Linux x86-64, Windows AMD64 | `torch torchvision torchaudio` | `https://download.pytorch.org/whl/xpu` | 3.11 to 3.15 |
| `directml` | Windows | `torch-directml` | the default index | 3.9 to 3.12 |

Sources:

- `cpu`, `cuda`, Linux `rocm`: the selector on [pytorch.org, Get Started](https://pytorch.org/get-started/locally/). The Linux ROCm install line is unchanged.
- `rocm` with a GPU target: [TheRock releases](https://github.com/ROCm/TheRock/blob/main/RELEASES.md#installing-multi-arch-pytorch-python-packages), using the stable channel listed there. The document gives one install line for Windows and Linux. Python versions were checked against the Windows and Linux wheels of [torch itself in AMD's stable index](https://stable.repo.amd.com/rocm/whl-next/torch/).
- `directml`: [Enable PyTorch with DirectML on Windows](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows) at Microsoft Learn. The Python versions are those of the published `torch-directml` wheels. The package is a public preview and installs the torch version it was built for, 2.4.1.

A preset that does not apply is still listed by `tt env tools`, with the reason: the platform (`Linux only`) or the Python version (`needs Python 3.9 to 3.12`). Asking for it is refused with the same reason.

What is not in the table:

- **Other CUDA versions.** The page also offers CUDA 13.4. Use `--torch cuda --index-url https://download.pytorch.org/whl/cu134`.
- **Nightly builds.** Use `--index-url` with the nightly index the PyTorch page names.

To update the table, open each source, change the rows and the dates, and update `tests/test_envs_plan.py`, which pins the commands.

### What these builds bring with them

The tracker installs a build by running the install line its publisher gives. The packages come from the publisher, under the publisher's terms, and none of them is part of Reapoch or redistributed by it. Three things are worth knowing before you choose one:

- **CUDA** builds install NVIDIA's CUDA and cuDNN libraries, which are proprietary and governed by NVIDIA's licence agreements.
- **ROCm** builds install AMD's ROCm libraries. Most are under MIT, NCSA or Apache-2.0 terms; the wheels on AMD's own index declare no licence in their metadata.
- **DirectML** installs `torch-directml` (MIT), whose notice on PyPI says the software may collect information and send it to Microsoft, and that it collects "the GPU device info and operators that fall back to CPU". The notice names no switch for it. Reapoch sends nothing itself; this is the package's own behaviour. If that matters to you, use another backend.

This was read from each publisher's pages on 2026-11-16 and is not legal advice.

### ROCm on Linux

Linux has two ROCm builds, and `--gpu-target` chooses between them.

**Without `--gpu-target`: PyTorch's own build.** It is compiled for a fixed list of GPU targets: gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100 to gfx1103, gfx1150, gfx1151, gfx1200, gfx1201 and gfx1250 (`PYTORCH_ROCM_ARCH` in PyTorch's wheel build script at v2.15.0, read on 2026-11-16). On a card outside the list, such as the Radeon RX 5000 series, every operation on the GPU fails with `hipErrorInvalidImage`. The plan says so before anything is installed, when the GPU's name tells which target it is:

```
> tt env create amd-env --tool uv --torch rocm --dry-run
[tt] warning: This GPU (... Navi 10 [Radeon RX 5600 OEM/5600 XT / 5700/5700 XT]) looks like gfx1010, and PyTorch's own ROCm build has no GPU code for gfx1010: every operation on the GPU would fail. Add --gpu-target gfx1010 to install AMD's build, which has.
```

The name Linux has for a card lists every card built on the same chip. The tracker looks each one up in AMD's table and names a target only when those that are published agree. It is a suggestion in a warning: the build is chosen by the flag you give.

**With `--gpu-target gfxNNNN`: AMD's own build**, from its TheRock project, as on Windows. The packages bring their ROCm libraries, so ROCm need not be installed. The target must be in AMD's Linux tables, which have the Windows targets and gfx942 and gfx950 beside them.

```
tt env create amd-env --tool uv --torch rocm --gpu-target gfx1010
tt env check amd-env
tt doctor --smoke --backend rocm -e amd-env
```

Run the smoke test before you trust the environment: an install that succeeds says nothing about the card.

**Radeon RX 5600 XT, 5700 and 5700 XT (Navi 10, gfx1010).** For this series the command installs AMD's **nightly** build, not its stable release, and the plan says so. The reason is one measurement: on a Radeon RX 5700 XT under Ubuntu, AMD's stable release 10.1.0 installs, passes `tt env check`, and cannot train a model with batch normalisation, because its kernel for images of 64 by 64 pixels and more does not compile for that card (`miopenStatusUnknownError`). The nightly builds of 2026-10-29 and 2026-11-16 trained there. The other cards of the series take the same packages and have not been tried. If you own one:

- Create the environment as above, with no `--index-url`. `tt env create ... --dry-run` shows the index it will use.
- Run `tt doctor --smoke --backend rocm -e amd-env` before training. It trains a small convolutional model with batch normalisation for this reason, and fails on a build with the fault.
- A nightly build changes from day to day. When one passes, keep that environment and do not recreate it without need. If one fails the smoke test, try again a day or two later, or keep using the environment that passed.
- To try the stable release, for example after AMD publishes a new one, name it: `--index-url https://stable.repo.amd.com/rocm/whl-next/`. If its smoke test passes on your card, the entry for gfx1010 in `envs/gpu_targets.py` can go: please report it.
- On Windows the stable release stays the default for these cards, although it has the same fault there: on an RX 5700 XT the nuclei example's `train.py` failed with `miopenStatusUnknownError`, and `train_native_bn.py`, which uses PyTorch's own batch normalisation, trained ([the example](../examples/nuclei_unet/README.md)). A nightly build for Windows trained on that card before this project began (ARCHITECTURE.md, section 2); whether today's nightly passes the current smoke test there is not known ([windows-check.md](windows-check.md)). Until it has, run the smoke test, and train models with batch normalisation the way `train_native_bn.py` does.

Never set `HSA_OVERRIDE_GFX_VERSION` to make a build accept a card it has no code for: on a card that also drives the screen, that can freeze the desktop.

Like the Windows preset, this one supports uv and venv only.

### ROCm on Windows

`--torch rocm` installs AMD's own build from its TheRock project, from the stable channel. It needs a recent Radeon driver. The torch packages bring the compatible ROCm libraries themselves.

```
tt env create amd-env --tool uv --python 3.12 --torch rocm --dry-run
tt env create amd-env --tool uv --python 3.12 --torch rocm
tt env check amd-env
```

Without `--gpu-target`, the command uses the GPU name reported by the hardware probe and prints the recognised name and chosen target in the plan's notes. For example, Radeon RX 5700 / XT selects `gfx1010`, RX 7900 XTX / XT selects `gfx1100`, and RX 9070 / XT selects `gfx1201`. The lookup is data in `envs/gpu_targets.py`, sourced and dated from [AMD's lookup table](https://github.com/ROCm/TheRock/blob/main/RELEASES.md#gfx-target-lookup-table) and [Windows support tables](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md). GPU discovery may populate the hardware cache even for a dry run; it creates no training environment.

An unknown name is refused, with the lookup link and instructions to give `--gpu-target gfxNNNN`. Explicit targets must appear in AMD's Windows tables. `gfx117x` is a family without a concrete target in the lookup table, so it is refused rather than turned into an invented extra. A listed target without AMD's **Sanity Tested** mark is allowed with AMD's warning: installation may succeed while device enumeration, kernel launch or library loads fail. A successful install is not proof that GPU computation works.

This Windows preset supports **uv and venv**. uv uses `uv pip install --python ... --default-index ...` (older uv uses `--index-url`); venv uses its own interpreter's `-m pip install --index-url ...`. Both receive `torch[device-TARGET]`, `torchvision[device-TARGET]` and `torchaudio` as separate arguments. Pixi, conda and mamba refuse this combination and name `--tool uv` and `--tool venv` as alternatives. Pixi's package-specific `--index` does not establish the aggregate index for the ROCm dependency tree.

Python 3.10 has Windows wheels, but the tracker itself requires 3.11 or newer. Use 3.12 for an environment that also imports the tracker. To choose AMD's nightly channel explicitly, add `--index-url https://nightly.repo.amd.com/rocm/whl-next/`; the GPU extras are retained. Nightly packages may be unstable.

## What is recorded where

| What | Where | Holds |
|---|---|---|
| The list of environments | `envs.json` in the config directory, beside `config.toml` | For each name: the tool, the path, the Python version, the PyTorch preset, when it was created, and the `backends.environments` value that runs it. |
| The marker | `.tt-env.json` inside the environment's directory | `created_by`, the tool, the name and when it was created. For pixi also `created_files`: the manifest and lock file, when the tracker created the manifest. |
| The backend's environment | `[backends.environments]` in the global file or in `tt.local.toml` | Written only with `--register-as`. |

`tt config path` prints the config directory. `envs.json` is written by the tools; a file that cannot be read is ignored with a warning, and is never written over.

A run records nothing new. The paths of environments are local details, like the rest of the machine settings: they are in none of the files `tt export` writes.

## How removal is guarded

`tt env remove NAME --delete` deletes a directory only when all of these hold:

- The environment is on the tracker's list, and the directory is the path recorded there. An environment that is only in the settings is never deleted.
- The directory is a real directory: not a symbolic link, and on Windows not a junction.
- The recorded path still leads to itself. It was written down with every link resolved, so if a directory above it has since been replaced by a link, the path now leads somewhere else and is refused.
- The directory holds `.tt-env.json`, the marker is a plain file the tracker wrote, and it names the same environment and the same tool as the list does.

A refusal changes nothing: the directory, the list and the settings stay as they were, and the message says which condition failed.

Inside the directory, links and junctions are removed and never followed. The marker is deleted last. If the delete stops half way, as happens on Windows while a program of the environment is still running, the marker is still there and the command can be run again.

**pixi is different**, because the directory of a pixi environment is your project. Only these are removed: `.pixi`, the marker, and `pixi.toml` and `pixi.lock` if the tracker created the manifest and the directory holds nothing but what `pixi init` and the tracker put there. Otherwise the manifest and lock file stay, and the command says so. The directory itself is never removed.

## Safety

Creating an environment runs package managers, which download other people's code and run its build scripts. From the command line that is your own decision, and the tracker adds nothing to it. What the tracker makes sure of is that it does only what you asked:

- **No shell.** Every command is an argument list. Nothing a request holds is ever read as shell syntax.
- **Tools come from `PATH` only.** A program in the working directory is never taken for a tool, also where the operating system would look there first. A project that arrived from elsewhere can therefore not supply its own `uv`.
- **No file of a project is run or read as configuration.** Every command starts in an empty directory in the store (see [Where a command starts](#how-each-tool-is-driven)), so a `venv.py`, a `uv.toml` or an archive named like a package that lies in the project, or beside the new environment, is not picked up. Your own configuration of a tool still applies, as it does when you type the tool's name yourself: uv, for one, also reads a `uv.toml` in the directories above the one it starts in, which here are the store and what lies above it.
- **Batch files on Windows.** Windows runs a `.bat` or `.cmd` file through `cmd.exe` even when no shell was asked for, and `cmd.exe` reads `&`, `|`, `<`, `>`, `^`, `%`, `!` and quotes as its own syntax. A real program is preferred over a batch file of the same name. If only a batch file is found, a command that would hand it such a character is refused, with a message that names the argument.
- **Every field is checked.** The name, the Python version and the PyTorch preset are matched against fixed patterns. A package is a name, optional extras in brackets and optional version specifiers, and nothing else: no address, no path, no option, nothing that starts with `-`, no space. A name that ends like an archive or a wheel, such as `payload.zip` or `x.tar.gz`, is refused as well: pip and uv would read it as a file in the directory they start in, not as a name. Control characters are refused everywhere.
- **Nothing is replaced.** An environment is created in a directory that does not exist yet. A file of a new project that is already there is kept.
- **Settings keep their rules.** `--register-as` can do nothing that `tt config set` would refuse.
- **Deleting is guarded** as described above.

## From the dashboard

The dashboard has an Environments page: the environments the tracker knows, a form for a new one, and a preview of the steps that would run. What it may do depends on how the dashboard was started.

The API accepts an optional `gpu_target` for ROCm on Windows and Linux, returns the resolved target in the plan's `request`, and says in `needs_gpu_target` which presets need one ([api.md](api.md#environments)). The form has no field for it yet, so a ROCm request from the page takes the default. On Windows that is the target recognised from the cached GPU name, and a name that is not recognised is refused; on Linux it is PyTorch's own build. For another target, or AMD's build on Linux, use the command line. The page shows the plan's warnings, which say what was recognised and give AMD's warning for a target it has not marked Sanity Tested, and the command to copy includes the resolved `--gpu-target`. Recognition reads the cached hardware description; a plan request starts no hardware probe.

```
> tt serve                    # the page shows the plan and the command to copy; it starts nothing
> tt serve --allow-actions    # the page can also create the environment and check it
```

**The command to copy.** With actions off, the page shows the one `tt` command that asks for what the form holds, and a button that copies it. The command does the same wherever you paste it, also inside a project: it says where the environment goes (`--in-store`, or `--path` with the whole path) and, with "Use for backend", that the setting goes to the global file (`--global`), which is where a job would write it. The server writes the command as one line and quotes it for the shells of the machine it runs on, so a version such as `numpy>=2` is not read as a redirection and a directory with `&` or `;` in its name is not read as a second command. On Windows the line is right in `cmd.exe` and in PowerShell. If a directory name there holds `$`, a backtick or `%`, which the two read differently whatever the quoting, the page shows no command and says why.

**Why it is off by default.** Until now the dashboard could not start a program at all. Creating an environment runs a package manager, which downloads other people's code and runs its build scripts, and a request from a browser is not something you typed: a page on another site could make your browser send it. The server refuses what a browser sends on behalf of another site (see [api.md](api.md#security)), but a dashboard that cannot start anything does not depend on that. So you decide each time you start it.

**What the flag is.** A command-line flag and nothing else. No settings file and no environment variable turns actions on, so a project that arrived from elsewhere cannot. `tt serve` prints one line when they are on. The flag is refused together with a `--host` that is not this machine (`127.0.0.1`, `localhost`, `::1`): the dashboard has no authentication, so on another address anyone who reaches it could use it.

**What the flag does not protect against: other programs on this machine.** The dashboard has no password. The request checks stop web pages; they do not stop a program, which sends none of the headers a browser adds and is let through, as `curl` is. With actions on, any program on this machine that can reach the port, under your account or under any other, can send what the page sends: start a job that installs a package of its choice from the default package index, which is running code as you. So turn actions on only on a machine where you trust every account and every program that can reach its loopback address. On a machine you share, such as a GPU server you reach over SSH, or one that runs services or containers with access to the host's network, start the dashboard without the flag and run the command it shows instead. The line `tt serve` prints when actions are on says this too.

**What it allows.** Three things:

- starting a job that creates an environment, and with it a project directory if you ask for one;
- cancelling that job;
- checking an environment, which starts its interpreter with one fixed script.

One job runs at a time. It is stopped, together with every process it started, when you cancel it, when it has run for 30 minutes, and when the dashboard stops. Its log is kept in the store under `envs/.jobs`, is shown in the page with the store and home directories shortened, and is never part of an export.

**What it never allows**, with the flag on or off. The dashboard uses the same functions as the command line and is held to more:

- **No program of its own.** A request names one of the five tools. Which file that is was decided when `tt serve` started and looked on `PATH`; no request makes it look again, and none can give a path to a tool or an interpreter. For venv with a Python version other than the dashboard's own, the interpreter is a `pythonX.Y` that was on `PATH` at that moment. The command line also asks the `py` launcher on Windows; the dashboard does not, because it starts nothing in order to answer a request for a plan.
- **No steps of its own.** The server builds the plan itself from the checked request, also when the page has just shown it one. Steps in a request are refused like any other unknown field.
- **No package index.** `--index-url` exists on the command line only. From the dashboard, indexes come from the table of builds. For the same reason the dashboard refuses, for pixi, a directory that already has a `pixi.toml` or a `pixi.lock`: such a file names channels, package indexes and dependencies of its own, a dependency by path included, and the directory may have arrived from elsewhere. It creates a pixi environment only where `pixi init` writes the manifest. A `.gitignore` or `.gitattributes` in that directory that is a link is refused as well, because pixi adds lines to both.
- **No directory of its choice.** An environment goes into the store, under `envs`, or inside a directory listed in the [`projects.roots`](configuration.md#projects) machine setting. A request names a root by its number and a relative path below it. A path that is absolute, has a drive letter, holds `..`, or passes through a link or a junction on the way is refused, and the directory picker lists nothing else either.
- **One setting, in one file.** "Use for backend" writes `backends.environments.NAME` for a built-in backend, to your global settings file, for the environment the same job created. It never writes to a project's `tt.toml` or `tt.local.toml`, and never approves a project.
- **No removing.** There is no route that deletes an environment or forgets one. That stays `tt env remove`.

A job that is cancelled or fails after its directory was made leaves that directory behind. If the environment was recorded by then, `tt env remove NAME --delete` removes it; a directory that was not recorded yet is yours to delete.

[api.md](api.md#environments) has every route and the exact JSON.


## Intel GPUs (XPU)

`tt env create intel --tool venv --python 3.12 --torch xpu` selects native
PyTorch XPU. The preset installs `torch torchvision torchaudio` from
`https://download.pytorch.org/whl/xpu`. PyTorch 2.15.0+xpu provides CPython
3.11–3.15 wheels for Linux x86-64 and Windows AMD64; the wheels bring the Intel
runtime libraries. A non-Intel recorded GPU produces a warning, not a refusal:
a machine can have more than one GPU.

Install the GPU driver first:

- On Ubuntu, install `libze-intel-gpu1 libze1 intel-opencl-icd` from Intel's
  package archive.
- On Windows, install Intel's graphics driver 32.0.101.9033 or newer.

PyTorch's guide lists Arc A-series, Arc B-series, and integrated Arc graphics
in Core Ultra processors: Meteor Lake-H, Arrow Lake-H, Lunar Lake and Panther
Lake. Older UHD and Iris graphics are not listed as supported. These install
and support facts were supplied from documentation checked on 2026-11-17.

The backend has not been run on an Intel GPU. Tests use fakes only, including
Windows command planning. Device properties and memory queries are best effort;
failed queries are unavailable, never reported as zero, and empty driver
versions or zero total memory from properties are treated as missing so OS
hardware detection can supply them. Allocator memory (`gpu/torch_allocated_mb`,
`gpu/torch_peak_mb`, `gpu/torch_reserved_mb`) is PyTorch's own allocation,
while `gpu/vram_used_mb` and `gpu/vram_total_mb` come from the device-wide query.
The backend never queries power, temperature or utilisation. If
`torch.xpu.synchronize` fails, the backend records a `sync_failed` warning once
rather than raising.

`PYTORCH_ENABLE_XPU_FALLBACK` and `PYTORCH_DEBUG_XPU_FALLBACK` are recorded when
set and included in the capability cache key. Reported XPU-to-CPU fallback
warnings become `op_cpu_fallback` events; this does not prove that every
fallback was reported. Checkpoint saving reads XPU random state only when a
model parameter or buffer is on XPU, and `seed_everything` seeds `torch.xpu`
only when XPU is the registered backend or explicitly requested. CPU seeding
uses its generator directly so PyTorch does not dispatch to XPU implicitly.

Autocast exposes the `xpu` device type for float16 and bfloat16. Gradient
scaling (`GradScaler("xpu")`) is enabled in `Trainer` and `torch.smoke` only
when float64 support (`has_fp64`) is reported true. When float64 support is
absent or unknown no scaler is created, and `Trainer` then turns mixed
precision off and trains in full precision, as on any device without a working
scaler: an `amp_unavailable` event records the reason. Loss-landscape memory estimation resets and reads XPU peak memory
alongside CUDA. XPU supports `torch.compile` on Linux and Windows according to
PyTorch; it has not been verified here.
