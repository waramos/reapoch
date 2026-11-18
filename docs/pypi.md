# Reapoch

<img src="https://raw.githubusercontent.com/waramos/reapoch/main/assets/brand/lockup_for_light.svg" alt="Reapoch" width="420">

Reap what you train.

Reapoch is a local-first training tracker for PyTorch that runs the same script across environments on one machine and records each run in plain files under `~/.training-tracker`. It answers three questions about a run: which compute backend really ran, where the step time went, and whether the model still learned.

Installed as `reapoch`, imported as `training_tracker`, run as `tt`.

## Install

Requires Python 3.11 or newer. The core package (`sdk`, `store`, `probes`, `launcher`, `envs`) uses only the Python standard library so it installs cleanly alongside any PyTorch build.

```bash
pip install reapoch            # SDK and tt CLI only (zero dependencies)
pip install "reapoch[server]"  # adds FastAPI and uvicorn for tt serve
```

Try it with no GPU and no download:

```bash
tt demo
tt ls
tt show latest
tt serve                       # requires the [server] extra
```

## Example

```python
import training_tracker as tt

run = tt.init(project="demo", config={"lr": 0.05, "epochs": 8})
run.declare_metric("val/loss", "min", split="val", primary=True)

for step in range(10):
    run.log({"train/loss": 1.0 / (step + 1)}, step=step)

run.finish()
```

See the [repository README](https://github.com/waramos/reapoch#readme) and [the tutorial](https://github.com/waramos/reapoch/blob/main/docs/tutorial.md) for multi-environment runs (`tt run --backend ...`), step-time profiling (`run.timed`, `run.phase`), `Trainer`, model analyses, and coding-agent skills (`tt agent install --to PATH`).

## Links

- [Repository](https://github.com/waramos/reapoch)
- [Commands and features](https://github.com/waramos/reapoch/blob/main/docs/commands.md)
- [Stability](https://github.com/waramos/reapoch/blob/main/docs/stability.md)
- [Known limits](https://github.com/waramos/reapoch/blob/main/docs/limits.md)
- [Changelog](https://github.com/waramos/reapoch/blob/main/CHANGELOG.md)
- [Security policy](https://github.com/waramos/reapoch/blob/main/SECURITY.md)

## Licence

Copyright 2026 William Alexander Ramos. Licensed under the Apache License, Version 2.0: see [LICENSE](https://github.com/waramos/reapoch/blob/main/LICENSE) and [NOTICE](https://github.com/waramos/reapoch/blob/main/NOTICE). The Reapoch name and symbol are not licensed with the code.
