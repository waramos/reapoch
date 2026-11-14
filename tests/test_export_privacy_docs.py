"""What docs/api.md says about package lists: a count by default, the list only when asked."""

import json
import zipfile

import pytest

from training_tracker.store.bundle import export_run
from training_tracker.store.reader import RunReader
from training_tracker.store.shareable import shareable_provenance


@pytest.mark.parametrize("include_packages", [False, True])
def test_package_count_by_default_and_the_list_only_when_asked(tmp_path, include_packages):
    root = tmp_path / "run"
    root.mkdir()
    provenance = {"environment": {"packages": [{"name": "example-package", "version": "1"}]}}
    (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    shown = shareable_provenance(provenance)["environment"]
    assert shown == {"package_count": 1}
    path = export_run(RunReader(root), tmp_path / "bundle.zip", include_packages=include_packages)
    with zipfile.ZipFile(path) as archive:
        exported = json.loads(archive.read("run/provenance.json"))["environment"]
    assert exported == (provenance["environment"] if include_packages else shown)
