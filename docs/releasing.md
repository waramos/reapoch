# Releasing

What the maintainer does to publish a version. Nothing here happens by itself: the workflows only run when the steps below start them.

## Once, before the first release

These need the repository to be public, so they wait for that day.

1. **Make the repository public.** Run `pixi run --frozen secrets-history` first: it scans every commit, and a secret in history stays public for ever.
2. **Switch on private vulnerability reporting.** On GitHub: Settings, then Code security, then "Private vulnerability reporting". GitHub offers it for public repositories only. [SECURITY.md](../SECURITY.md) sends reporters to the "Report a vulnerability" button that this setting adds, and promises an acknowledgement within 7 days and a fix or a plan within 30: check that those are promises you can keep, or change them.
3. **Tell PyPI and TestPyPI which workflow may publish.** On each, add a trusted publisher (a "pending publisher" before the first upload) for this repository, the workflow `publish.yml`, and the environment `pypi` on PyPI or `testpypi` on TestPyPI. No token is stored anywhere.
4. **Require a reviewer on the `pypi` environment.** On GitHub: Settings, then Environments, then `pypi`, then "Required reviewers". A release then waits for a person.

## Each release

1. Finish [CHANGELOG.md](../CHANGELOG.md): move what is under "Unreleased" into the new version's entry, give it its date, and add the link to the release at the bottom.
2. Set the version in `src/training_tracker/__init__.py`. It is the only place; the package metadata and `tt --version` read it from there.
3. Run the checks in [CONTRIBUTING.md](../CONTRIBUTING.md), then build and try the package as a stranger would:

   ```bash
   uv build --out-dir dist
   uvx twine check dist/*
   uv venv --python 3.12 /tmp/try && uv pip install --python /tmp/try/bin/python dist/*.whl
   /tmp/try/bin/tt --version && /tmp/try/bin/tt demo
   ```

4. Rehearse on TestPyPI: on GitHub, Actions, then "Publish", then "Run workflow", with the target `testpypi`. Install from TestPyPI into a clean environment and run `tt demo`.
5. Tag the commit (`v0.1.0`) and publish a GitHub release for the tag. That starts the `publish.yml` workflow, which builds once, and uploads to PyPI after the reviewer approves.
6. Check the project's page on PyPI: the description, the links, and that the files carry attestations.

## What a release promises

[docs/stability.md](stability.md) says what the public surface is and what may change between versions. [docs/limits.md](limits.md) says what has run on real hardware and what has run against stand-ins only; bring it up to date before each release.
