# Releasing

What the maintainer does to publish a version. Nothing here happens by itself: the workflows only run when the steps below start them.

## Once, before the first release

These need the repository to be public, so they wait for that day.

1. **Make the repository public.** Run `pixi run --frozen secrets-history` first: a secret in history stays public for ever. That command reads the commits reachable from local branches and tags only, and applies the pattern rules, not the entropy layer. So before it, make every remote branch and every pull request head a local ref (`git fetch origin '+refs/heads/*:refs/heads/scan/*' '+refs/pull/*/head:refs/heads/scan/pr/*'`, and delete `scan/` afterwards): a pull request's commits stay readable on GitHub after its branch is deleted. Commit messages, author and committer names and tag messages are not scanned; read `git log --all --format=fuller` and `git for-each-ref refs/tags --format='%(refname) %(taggername) %(taggeremail) %(contents)'` by eye.
2. **Switch on private vulnerability reporting.** On GitHub: Settings, then Code security, then "Private vulnerability reporting". GitHub offers it for public repositories only. [SECURITY.md](../SECURITY.md) sends reporters to the "Report a vulnerability" button that this setting adds, and promises an acknowledgement within 7 days and a fix or a plan within 30: check that those are promises you can keep, or change them.
3. **Tell PyPI and TestPyPI which workflow may publish.** On each, add a trusted publisher (a "pending publisher" before the first upload) for this repository, the workflow `publish.yml`, and the environment `pypi` on PyPI or `testpypi` on TestPyPI. No token is stored anywhere.
4. **Require a reviewer on the `pypi` environment.** On GitHub: Settings, then Environments, then `pypi`, then "Required reviewers". A release then waits for a person.

## Each release

1. Finish [CHANGELOG.md](../CHANGELOG.md): replace `unreleased` in the version's heading with its date (for a later version, first move the entries under `Unreleased` to a new heading), and add the link to the release at the bottom.
2. Set the version in `src/training_tracker/__init__.py`. It is the only place; the package metadata and `tt --version` read it from there.
3. For the first release only, in the same commit: change every place that says the package is not on a package index. Until the name is yours on PyPI these stay as they are on purpose, because installing by name would fetch whatever a stranger had published under it.
   - `README.md`, "Install": give `pip install reapoch` and `pip install "reapoch[server]"` first, and the checkout route second.
   - `docs/tutorial.md`, step 1, and `ARCHITECTURE.md` sections 18 and 21 ("not on a package index"), and `docs/limits.md`, the entry on the package as built.
   - The message `tt serve` prints without its dependencies (`cmd_serve` in `src/training_tracker/launcher/cli.py`), and the test that pins it (`test_serve_without_its_dependencies_does_not_name_a_package_index` in `tests/test_privacy_capture.py`).
4. Run the checks in [CONTRIBUTING.md](../CONTRIBUTING.md), then build and try the package as a stranger would:

   ```bash
   uv build --out-dir dist
   uvx twine check dist/*
   uv venv --python 3.12 /tmp/try && uv pip install --python /tmp/try/bin/python dist/*.whl
   /tmp/try/bin/tt --version && /tmp/try/bin/tt demo
   ```

5. Rehearse on TestPyPI: on GitHub, Actions, then "Publish", then "Run workflow", with the target `testpypi`. Install from TestPyPI into a clean environment and run `tt demo`.
6. Tag the commit with `v` and the version (`v0.1.0`) and publish a GitHub release for the tag. That starts the `publish.yml` workflow, which builds once, and uploads to PyPI after the reviewer approves. It stops if the tag is not `v` and the version in `src/training_tracker/__init__.py`, and a release marked as a pre-release is built and not uploaded.

   For a pre-release version (`0.1.0a1`), mark the GitHub release as a pre-release too, then upload by hand: Actions, then "Publish", then "Run workflow", with the tag chosen under "Use workflow from" and the target `pypi`. The reviewer approves it as before. `pip install reapoch` takes a pre-release only while no final version is on PyPI; after that it needs `--pre`.
7. Check the project's page on PyPI: the description, the links, and that the files carry attestations.

## What a release promises

[docs/stability.md](stability.md) says what the public surface is and what may change between versions. [docs/limits.md](limits.md) says what has run on real hardware and what has run against stand-ins only; bring it up to date before each release.
