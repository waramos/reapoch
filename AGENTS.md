# For agents working on Reapoch's code

This file is for coding agents that change this repository. An agent that uses Reapoch inside someone's training project needs different instructions: those are the two skills in [skills/](skills/), one that reads runs and one that acts.

Reapoch is a local-first training tracker. It is installed as `reapoch`, imported as `training_tracker`, and run as `tt`. [ARCHITECTURE.md](ARCHITECTURE.md) section 18 has the layout, and [docs/limits.md](docs/limits.md) says what has and has not been tested. [docs/windows-check.md](docs/windows-check.md) lists what still needs a check by hand on a Windows desktop.

## Checks

Everything runs through [pixi](https://pixi.sh). Use `--frozen` so the lock file is never re-solved.

| Command | What it checks |
|---|---|
| `pixi run --frozen lint` | ruff's lint rules |
| `pixi run --frozen fmt-check` | ruff's formatter; `pixi run --frozen fmt` applies what it reports |
| `pixi run --frozen test` | the main suite |
| `pixi run --frozen -e torch test-torch` | everything that needs PyTorch, on a CPU-only build |
| `pixi run --frozen -e py311 test-sdk` | the SDK on Python 3.11 (also `py312`, `py313`) |
| `pixi run --frozen secrets` | the secret scan that the pre-push hook and CI also run |
| `pixi run --frozen -e web web-test` | the dashboard's render tests |

Some test files start the HTTP server through Starlette's `TestClient` (`tests/test_server*.py`, `test_compare_trust.py`, `test_sensor_integration.py`, `test_shareable.py`). In a sandbox that blocks loopback connections they hang. Skip them there, and say that you did.

## Rules

1. **No commits, pushes, branches or pull requests unless you were asked.** Leave changes in the working tree.
2. **Do not start work on a GPU unless you were asked to in this session.** That includes `tt doctor --smoke` and any training run on a GPU backend. A PyTorch build with no code for the card can hang a GPU, and on a desktop that freezes the screen. The tests need no GPU: the `torch` environment is CPU-only.
3. **Standard library only** in `sdk/`, `store/`, `probes/`, `launcher/` and `envs/`. The SDK is imported inside training environments this project does not control. `tests/test_sdk_stdlib_only.py` enforces it.
4. **Windows and Linux are both supported.** Use `pathlib`, build argument lists and never shell strings, open files with `encoding="utf-8"`, write `\n` line endings, and keep the platform branches that are there. Section 17 of ARCHITECTURE.md has the full list.
5. **Every fix comes with a test** that fails without it. Tests use temporary directories and fakes. They never download anything, never touch real hardware, and never read the real home directory or the real store.
6. **No real machine details** in tests, fixtures, docs or examples: no host names, user names, home paths or hardware fingerprints from a real machine.
7. **The built dashboard is committed.** Its source is in `web/`, and the build is in `src/training_tracker/server/static`. After changing `web/`, run `pixi run --frozen -e web web-install` once and `pixi run --frozen -e web web-build`, and include the rebuilt files. CI fails when the two differ.
8. **Say what was tested.** When behaviour changes, update `docs/` with it, and keep `docs/limits.md` exact about what ran on real hardware and what ran against fakes only.
9. **Rules about one person's machine do not go in this file.** Put them in your own agent settings.

## Style

- Comments say why, not what. Docstrings are plain sentences.
- The docs use British spelling (licence, synchronise, colour). Keep it.
- A run's files are a documented format (ARCHITECTURE.md section 6). Changing it needs a schema version and a reader for the old form.
