"""The mirror builder only sees fake HTTP replies and temporary files."""

import importlib.util
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest
from test_prices import DAY

from training_tracker import _util
from training_tracker.store import prices

spec = importlib.util.spec_from_file_location(
    "mirror_build", Path(__file__).parents[1] / "scripts" / "price_mirror" / "build.py"
)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def test_builder_atomic_complete_retention_and_unpublished(tmp_path, monkeypatch):
    calls, sleeps, replacements = [], [], []
    response = json.dumps(
        {
            "records": [
                {"TimeUTC": f"{DAY}T{i // 4:02}:{i % 4 * 15:02}:00", "DayAheadPriceEUR": 100}
                for i in range(96)
            ]
        }
    ).encode()

    def opener(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(response if len(calls) == 1 else b'{"records": []}')

    original = _util.os.replace

    def replace(src, dest):
        assert Path(src).exists()
        assert json.loads(Path(src).read_text(encoding="utf-8"))["complete"]
        replacements.append(dest)
        original(src, dest)

    monkeypatch.setattr(_util.os, "replace", replace)
    builder.build(
        ["energinet:DK1"], tmp_path, today=DAY, opener=opener, sleep=sleeps.append, clock=lambda: 0
    )
    path = tmp_path / f"v1/prices/energinet/DK1/{DAY}.json"
    before = path.read_bytes()
    assert len(replacements) == 1 and sleeps == [30]
    record = json.loads(before)
    assert prices.validate_mirror(record, "energinet:DK1", DAY)
    assert "Energinet" in record["attribution"]
    builder.build(
        ["energinet:DK1"], tmp_path, today=DAY, opener=opener, sleep=sleeps.append, clock=lambda: 0
    )
    assert path.read_bytes() == before and len(replacements) == 1
    assert len(calls) == 3


def test_builder_keeps_partial_day_and_skips_404(tmp_path):
    def opener(request, timeout):
        raise HTTPError(request.full_url, 404, "unpublished", {}, None)

    builder.build(["energinet:DK2"], tmp_path, today=DAY, opener=opener, sleep=lambda _: None)
    assert not list(tmp_path.rglob("*.json"))


def test_builder_propagates_real_errors_and_restores_fetcher(tmp_path):
    original = prices._request

    def opener(request, timeout):
        raise TimeoutError("offline fake")

    with pytest.raises(TimeoutError):
        builder.build(["energy-charts:DE-LU"], tmp_path, today=DAY, opener=opener)
    assert prices._request is original
