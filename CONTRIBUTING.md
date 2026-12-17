# Contributing to Reapoch

Contributions are welcome. Before opening a pull request, read this guide and [ARCHITECTURE.md](ARCHITECTURE.md).

## Setup

Development uses [pixi](https://pixi.sh). Always pass `--frozen` so `pixi.lock` is never re-solved silently:

```bash
pixi install --frozen
pixi run --frozen hooks
```

`pixi run --frozen hooks` enables the version-controlled pre-push hook in `.githooks/`, which runs the secret scanner before every push. See [docs/privacy.md](docs/privacy.md#before-you-push) for how `.secrets.local` can block a push that contains personal identifiers.

## Checks before a pull request

Run the checks below locally before opening a pull request:

- `pixi run --frozen lint`: check ruff lint rules across the repository.
- `pixi run --frozen fmt-check`: check formatting with ruff (`pixi run --frozen fmt` applies formatting fixes).
- `pixi run --frozen test`: run the main test suite (non-PyTorch tests).
- `pixi run --frozen -e torch test-torch`: run PyTorch, Trainer, ONNX, and analysis tests against a CPU-only build. A new test file that needs PyTorch goes in that task's list in `pixi.toml`: `tests/test_pixi_tasks.py` fails when one is missing.
- `pixi run --frozen -e py311 test-sdk` (and `-e py312`, `-e py313`): verify the SDK, search, and environment tests with no third-party runtime dependencies.
- `pixi run --frozen secrets`: scan tracked, staged, and untracked non-ignored files for secrets (`pixi run --frozen secrets-history` scans commit history).
- `pixi run --frozen -e web web-test`: run the dashboard's render tests.

`pixi run --frozen check` runs `lint`, `fmt-check`, `test`, and `secrets` together. If your environment blocks loopback connections, skip the HTTP server tests (`tests/test_server*.py`, `test_compare_trust.py`, `test_sensor_integration.py`, `test_shareable.py`) and note that in your pull request.

## Rules for changes

- **Include a test with every fix.** The test must fail without the fix. Use temporary directories and fakes; never download anything, touch real hardware, or read the real home directory or store.
- **Keep the core standard-library-only.** Code under `sdk/`, `store/`, `probes/`, `launcher/`, and `envs/` must use the Python standard library only (`tests/test_sdk_stdlib_only.py` enforces this).
- **Support both Windows and Linux.** Use `pathlib`, pass argument lists rather than shell strings, open files with `encoding="utf-8"`, write `\n` line endings, and preserve existing platform branches (see [ARCHITECTURE.md](ARCHITECTURE.md#17-windows-to-linux)).
- **Do not include real machine details.** Never put real host names, user names, home paths, or hardware fingerprints in tests, fixtures, documentation, or examples.
- **Never start GPU work in a test.** Do not run `tt doctor --smoke` or GPU training in automated tests; the `torch` test environment is CPU-only.
- **Rebuild the dashboard when changing `web/`.** The built bundle in `src/training_tracker/server/static/` is committed. After editing `web/`, run `pixi run --frozen -e web web-install` once and `pixi run --frozen -e web web-build`, and commit the rebuilt files. CI fails if the committed bundle differs from a fresh build.
- **Preserve run format compatibility.** Changing a run's files requires a schema version bump and a reader for the older format ([ARCHITECTURE.md](ARCHITECTURE.md#6-run-directory-specification)).
- **Keep documentation in sync.** Use British spelling in documentation and update `docs/limits.md` when hardware or feature coverage changes.

## Commit messages and pull requests

Commit subjects follow the repository convention of an area, a colon, and a short sentence describing the change, for example:

```text
Store: tt restore brings a run back, and tt compare finds runs that share fields
```

In your pull request description, state what changed, why, what was tested and on what hardware or fakes, and what was not tested.

## Licence and brand

Unless you say otherwise in the pull request, what you contribute is licensed under the project's Apache-2.0 licence, as section 5 of the [licence](LICENSE) states.

The project name, symbol, and wordmark are not licensed with the code (section 6 of [LICENSE](LICENSE)). See [NOTICE](NOTICE) and [assets/brand/README.md](assets/brand/README.md) for the terms that govern their use.

## Security

To report a security issue, follow [SECURITY.md](SECURITY.md) rather than opening a public issue.
