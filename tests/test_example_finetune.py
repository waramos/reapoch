"""Tests for `examples/finetune_text/` without importing torch or transformers."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import math
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

import training_tracker as tt
from training_tracker.settings import global_config_path
from training_tracker.store import RunReader

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "finetune_text"
DATA_PATH = EXAMPLE_DIR / "data.py"
TRAIN_PATH = EXAMPLE_DIR / "train.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _all_import_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_data_module_uses_only_standard_library():
    third_party = _all_import_roots(DATA_PATH) - sys.stdlib_module_names
    assert third_party == set(), f"data.py imported non-stdlib modules: {sorted(third_party)}"


def test_data_module_imports_with_site_packages_disabled():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import data; assert hasattr(data, 'pack_token_blocks')"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(EXAMPLE_DIR)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_train_module_imports_without_heavy_libraries(monkeypatch):
    for pkg in (
        "torch",
        "transformers",
        "sentence_transformers",
        "datasets",
        "tokenizers",
        "accelerate",
    ):
        monkeypatch.setitem(sys.modules, pkg, None)
    sys.modules.pop("test_finetune_train_light", None)
    train_mod = _load_module("test_finetune_train_light", TRAIN_PATH)
    assert train_mod.TASKS == ("embedding", "causal-lm")


def test_parse_cli_and_default_configs(monkeypatch):
    for pkg in ("torch", "transformers", "sentence_transformers", "datasets"):
        monkeypatch.setitem(sys.modules, pkg, None)
    train_mod = _load_module("test_finetune_train_cli", TRAIN_PATH)

    task, tiny, remaining = train_mod.parse_cli(["--task", "embedding"])
    assert task == "embedding" and tiny is False and remaining == []

    task, tiny, remaining = train_mod.parse_cli(
        ["--task", "causal-lm", "--tiny", "learning_rate=1e-4", "seed=5"]
    )
    assert task == "causal-lm" and tiny is True
    assert remaining == ["learning_rate=1e-4", "seed=5"]

    task, tiny, remaining = train_mod.parse_cli(["task=embedding", "tiny=true", "max_steps=4"])
    assert task == "embedding" and tiny is True
    assert remaining == ["task=embedding", "tiny=true", "max_steps=4"]

    with pytest.raises(SystemExit):
        train_mod.parse_cli([])

    emb = train_mod.default_config("embedding")
    assert emb["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert emb["max_steps"] == 200
    assert emb["batch_size"] == 32
    assert emb["max_seq_length"] == 128
    assert emb["fp16"] is False and emb["bf16"] is False

    clm = train_mod.default_config("causal-lm")
    assert clm["model_name"] == "HuggingFaceTB/SmolLM2-135M"
    assert clm["max_steps"] == 150
    assert clm["batch_size"] == 2
    assert clm["gradient_accumulation_steps"] == 4
    assert clm["block_size"] == 128
    assert clm["learning_rate"] == 5e-5
    assert clm["fp16"] is False and clm["bf16"] is False

    tiny_emb = train_mod.default_config("embedding", tiny=True)
    assert tiny_emb["model_name"] == "tiny-in-memory" and tiny_emb["max_steps"] < emb["max_steps"]

    with pytest.raises(ValueError, match="unknown task"):
        train_mod.default_config("classification")


def test_tt_init_applies_key_value_overrides_from_cli_remainder(store, monkeypatch):
    for pkg in ("torch", "transformers", "sentence_transformers", "datasets"):
        monkeypatch.setitem(sys.modules, pkg, None)
    train_mod = _load_module("test_finetune_train_cfg", TRAIN_PATH)

    task, tiny, remaining = train_mod.parse_cli(
        ["--task", "causal-lm", "--tiny", "max_steps=12", "seed=9", "learning_rate=3e-4"]
    )
    run = tt.init(
        project=train_mod.PROJECT,
        config=train_mod.default_config(task, tiny=tiny),
        argv=remaining,
    )
    assert run.config.task == "causal-lm"
    assert run.config.tiny is True
    assert run.config.max_steps == 12
    assert run.config.seed == 9
    assert run.config.learning_rate == 3e-4
    run.finish()

    reader = RunReader(run.dir)
    assert reader.config()["max_steps"] == 12
    assert reader.provenance()["config_sources"]["overrides"] == {
        "max_steps": 12,
        "seed": 9,
        "learning_rate": 3e-4,
    }


def test_split_records_is_deterministic_and_disjoint():
    data_mod = _load_module("test_finetune_data_split", DATA_PATH)
    records = data_mod.generate_synthetic_arxiv(60, seed=0)

    train_a, eval_a = data_mod.split_records(records, eval_size=15, seed=42)
    train_b, eval_b = data_mod.split_records(records, eval_size=15, seed=42)
    train_c, eval_c = data_mod.split_records(records, eval_size=15, seed=99)

    assert train_a == train_b and eval_a == eval_b
    assert [r["id"] for r in eval_a] != [r["id"] for r in eval_c]
    assert len(train_a) == 45 and len(eval_a) == 15
    assert {r["id"] for r in train_a}.isdisjoint({r["id"] for r in eval_a})

    with pytest.raises(ValueError, match="eval_size"):
        data_mod.split_records(records, eval_size=0, seed=0)
    with pytest.raises(ValueError, match="eval_size"):
        data_mod.split_records(records, eval_size=60, seed=0)


def test_pack_token_blocks_separates_documents_with_eos_and_drops_remainder():
    data_mod = _load_module("test_finetune_data_pack", DATA_PATH)
    sequences = [[1, 2], [], [3, 4, 5], [6, 7]]
    blocks = data_mod.pack_token_blocks(sequences, eos_token_id=99, block_size=4)
    # Stream is [1, 2, 99, 3, 4, 5, 99, 6, 7, 99] (len 10) -> two blocks of 4; 2 dropped.
    assert blocks == [
        [1, 2, 99, 3],
        [4, 5, 99, 6],
    ]
    assert data_mod.pack_token_blocks([[1, 2]], eos_token_id=99, block_size=8) == []
    with pytest.raises(ValueError, match="block_size"):
        data_mod.pack_token_blocks([[1]], eos_token_id=99, block_size=0)


def _atom_feed(entries: list[tuple[str, str, str, str]]) -> bytes:
    items = []
    for arxiv_id, title, summary, category in entries:
        items.append(
            f"""
            <entry>
              <id>{arxiv_id}</id>
              <title>{title}</title>
              <summary>{summary}</summary>
              <arxiv:primary_category term="{category}" />
            </entry>
            """
        )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:arxiv="http://arxiv.org/schemas/atom">' + "".join(items) + "</feed>"
    )
    return xml.encode("utf-8")


def test_arxiv_fetch_rate_limits_retries_and_caches_with_sha256(tmp_path):
    data_mod = _load_module("test_finetune_data_arxiv", DATA_PATH)

    page_0 = _atom_feed(
        [
            ("http://arxiv.org/abs/1", "Title\n One ", "Abstract\n  one.", "math.AG"),
            ("http://arxiv.org/abs/2", "Title Two", "", "quant-ph"),  # empty abstract skipped
            ("http://arxiv.org/abs/3", "Title One", "Different abstract", "math.AG"),  # dup title
        ]
    )
    page_1 = _atom_feed(
        [
            ("http://arxiv.org/abs/4", "Title Four", "Abstract four.", "hep-th"),
        ]
    )
    responses = iter(
        [
            page_0,
            urllib.error.HTTPError("https://export.arxiv.org", 503, "busy", None, io.BytesIO()),
            page_1,
        ]
    )
    clock_now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return clock_now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock_now[0] += seconds

    def fake_urlopen(request, timeout=60.0):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        clock_now[0] += 0.2
        return _FakeResponse(item)

    cache_dir = tmp_path / "cache"
    records, cache_path, digest = data_mod.load_or_fetch_arxiv(
        cache_dir,
        num_records=2,
        page_size=1,
        min_interval_s=3.1,
        urlopen=fake_urlopen,
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )
    assert len(records) == 2
    assert records[0]["title"] == "Title One"
    assert records[0]["abstract"] == "Abstract one."
    assert records[1]["primary_category"] == "hep-th"
    assert cache_path == cache_dir / data_mod.ARXIV_CACHE_NAME
    assert digest == data_mod.file_sha256(cache_path)
    # Rate limiter slept between requests, plus 503 retry backoff.
    assert any(s >= 2.8 for s in sleeps)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("network must not be called when cache already holds enough records")

    cached_records, cached_path, cached_digest = data_mod.load_or_fetch_arxiv(
        cache_dir, num_records=2, urlopen=fail_if_called
    )
    assert cached_records == records
    assert cached_path == cache_path
    assert cached_digest == digest


def test_wikitext_fetch_filters_headings_and_caches(tmp_path):
    data_mod = _load_module("test_finetune_data_wiki", DATA_PATH)
    sample_text = "The observatory published annual charts of southern skies in 1924."
    payload = json.dumps(
        {
            "rows": [
                {"row": {"text": "= Valkyria Chronicles ="}},
                {"row": {"text": "Too short."}},
                {"row": {"text": sample_text}},
            ]
        }
    ).encode("utf-8")

    def fake_urlopen(request, timeout=60.0):
        return _FakeResponse(payload)

    records, cache_path, digest = data_mod.load_or_fetch_general(
        tmp_path / "cache",
        num_records=1,
        urlopen=fake_urlopen,
        sleep_fn=lambda _: None,
        clock_fn=lambda: 0.0,
    )
    assert len(records) == 1
    assert "observatory" in records[0]["text"]
    assert digest == data_mod.file_sha256(cache_path)

    cached, _, cached_digest = data_mod.load_or_fetch_general(
        tmp_path / "cache",
        num_records=1,
        urlopen=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should use cache")),
    )
    assert cached == records and cached_digest == digest


def test_record_dataset_hash_without_and_with_alias(store, tmp_path, monkeypatch):
    for pkg in ("torch", "transformers", "sentence_transformers", "datasets"):
        monkeypatch.setitem(sys.modules, pkg, None)
    data_mod = _load_module("test_finetune_data_hash", DATA_PATH)
    train_mod = _load_module("test_finetune_train_hash", TRAIN_PATH)

    cache_file = tmp_path / "arxiv.jsonl"
    data_mod.write_jsonl(cache_file, data_mod.generate_synthetic_arxiv(10, seed=0))
    expected_sha = data_mod.file_sha256(cache_file)

    # 1. Without a `[datasets]` alias configured: records content fingerprint and data event.
    run1 = tt.init(project="finetune-text", argv=[])
    fp1 = train_mod.record_dataset_hash(run1, "arxiv_math_physics", cache_file, seed=0)
    run1.finish()
    reader1 = RunReader(run1.dir)
    assert fp1["sha256"] == expected_sha
    # No alias: the example uses public SDK calls only, so nothing is put into provenance.
    assert "arxiv_math_physics" not in (reader1.provenance().get("datasets") or {})
    assert any(e["type"] == "data" and e.get("sha256") == expected_sha for e in reader1.events())

    # 2. With a `[datasets]` alias configured: delegates to `run.dataset(...)`.
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text(
        f'[datasets]\narxiv_math_physics = "{cache_file.as_posix()}"\n',
        encoding="utf-8",
    )
    run2 = tt.init(project="finetune-text", argv=[])
    fp2 = train_mod.record_dataset_hash(run2, "arxiv_math_physics", cache_file, seed=0)
    run2.finish()
    reader2 = RunReader(run2.dir)
    assert fp2["sha256"] == expected_sha
    # The SDK's own fingerprint of an alias is recorded beside the event.
    assert reader2.provenance()["datasets"]["arxiv_math_physics"]["method"] == "content"


def test_eval_helpers_and_synthetic_generators(monkeypatch):
    for pkg in ("torch", "transformers", "sentence_transformers", "datasets"):
        monkeypatch.setitem(sys.modules, pkg, None)
    data_mod = _load_module("test_finetune_data_synth", DATA_PATH)
    train_mod = _load_module("test_finetune_train_eval", TRAIN_PATH)

    synth_arxiv = data_mod.generate_synthetic_arxiv(360, seed=0)
    assert len(synth_arxiv) == 360
    assert len({r["title"] for r in synth_arxiv}) == 360
    assert len({r["abstract"] for r in synth_arxiv}) == 360

    synth_gen = data_mod.generate_synthetic_general(80, seed=0)
    assert len(synth_gen) == 80
    assert len({r["text"] for r in synth_gen}) == 80

    queries, corpus, relevant = train_mod.build_ir_eval_inputs(synth_arxiv[:3])
    assert queries == {
        "q0": synth_arxiv[0]["title"],
        "q1": synth_arxiv[1]["title"],
        "q2": synth_arxiv[2]["title"],
    }
    assert relevant == {"q0": {"d0"}, "q1": {"d1"}, "q2": {"d2"}}
    assert len(corpus) == 3

    unprefixed = train_mod.extract_ir_metrics({"cosine_ndcg@10": 0.42, "cosine_recall@10": 0.75})
    assert unprefixed == {"eval/ndcg_at_10": 0.42, "eval/recall_at_10": 0.75}
    prefixed = train_mod.extract_ir_metrics(
        {"val_cosine_ndcg@10": 0.5, "val_cosine_recall@10": 0.8}
    )
    assert prefixed == {"eval/ndcg_at_10": 0.5, "eval/recall_at_10": 0.8}

    assert train_mod.loss_to_perplexity(2.0) == pytest.approx(math.exp(2.0))
    assert math.isinf(train_mod.loss_to_perplexity(500.0))
