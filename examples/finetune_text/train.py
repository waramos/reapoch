"""Fine-tune a sentence-embedding model or small causal LM on physics and maths text.

Usage:
    tt run -- python train.py --task embedding --tiny
    tt run -- python train.py --task causal-lm --tiny
    tt run -- python train.py --task embedding
    tt run -- python train.py --task causal-lm learning_rate=3e-5
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import training_tracker as tt
from training_tracker.sdk.config import split_argv
from training_tracker.sdk.datasets import resolve_alias

PROJECT = "finetune-text"
TASKS = ("embedding", "causal-lm")


def _load_data_module() -> Any:
    """Import sibling `data.py` even when `train.py` is loaded by path."""
    name = "finetune_text_data"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parent / "data.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_cli(argv: list[str] | None = None) -> tuple[str, bool, list[str]]:
    """Parse `--task` and `--tiny`, leaving `--config` and `key=value` overrides intact."""
    parser = argparse.ArgumentParser(
        description="Fine-tune a sentence-embedding or causal-LM model on arXiv metadata.",
    )
    parser.add_argument(
        "--task",
        choices=TASKS,
        default=None,
        help="Training task to run: 'embedding' or 'causal-lm'.",
    )
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Offline synthetic mode on CPU with a tiny in-memory model and tokeniser.",
    )
    args, remaining = parser.parse_known_args(argv)
    overrides, _ = split_argv(remaining)
    override_map = dict(overrides)

    task = args.task or override_map.get("task")
    if task not in TASKS:
        parser.error("--task is required and must be 'embedding' or 'causal-lm'")

    tiny = bool(args.tiny or override_map.get("tiny", False))
    return str(task), tiny, remaining


def default_config(task: str, tiny: bool = False) -> dict[str, Any]:
    """Return default `tt.init(config=...)` hyperparameters for `task`."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")

    common: dict[str, Any] = {
        "task": task,
        "tiny": tiny,
        "seed": 0,
        "data": "arxiv_math_physics",
        "general_data": "wikitext2_test",
        "cache_dir": "",
        "refresh_data": False,
        "output_dir": "",
        "fp16": False,
        "bf16": False,
    }
    if task == "embedding":
        if tiny:
            return {
                **common,
                "model_name": "tiny-in-memory",
                "total_records": 360,
                "train_size": 300,
                "eval_size": 60,
                "max_steps": 8,
                "batch_size": 16,
                "eval_batch_size": 32,
                "max_seq_length": 128,
                "learning_rate": 5e-4,
                "warmup_steps": 0.1,
                "logging_steps": 2,
            }
        return {
            **common,
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "total_records": 12000,
            "train_size": 10000,
            "eval_size": 2000,
            "max_steps": 200,
            "batch_size": 32,
            "eval_batch_size": 64,
            "max_seq_length": 128,
            "learning_rate": 2e-5,
            "warmup_steps": 0.1,
            "logging_steps": 20,
        }

    if tiny:
        return {
            **common,
            "model_name": "tiny-in-memory",
            "total_records": 360,
            "eval_size": 80,
            "general_eval_size": 80,
            "block_size": 128,
            "max_steps": 8,
            "batch_size": 2,
            "eval_batch_size": 8,
            "gradient_accumulation_steps": 2,
            "learning_rate": 5e-4,
            "warmup_steps": 0.1,
            "logging_steps": 2,
        }
    return {
        **common,
        "model_name": "HuggingFaceTB/SmolLM2-135M",
        "total_records": 12000,
        "eval_size": 1000,
        "general_eval_size": 400,
        "block_size": 128,
        "max_steps": 150,
        "batch_size": 2,
        "eval_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "learning_rate": 5e-5,
        "warmup_steps": 0.1,
        "logging_steps": 10,
    }


def record_dataset_hash(
    run: Any,
    alias: str,
    cache_path: Path,
    *,
    seed: int | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record which data file the run used: its SHA-256, its size and the split's seed.

    The hash goes into the run as a `data` event. When the file has a `[datasets]` alias
    in the user's settings, `run.dataset` also records it in the run's provenance, which
    is what `tt compare` reads to say whether two runs saw the same data.
    """
    path = Path(cache_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    fingerprint: dict[str, Any] = {
        "sha256": digest.hexdigest(),
        "files": 1,
        "bytes": path.stat().st_size,
        "method": "content",
    }
    try:
        resolve_alias(alias)
    except KeyError:
        pass
    else:
        run.dataset(alias, method="content", refresh=True)

    event_fields: dict[str, Any] = {"alias": alias, **fingerprint}
    if seed is not None:
        event_fields["split_seed"] = int(seed)
    if details:
        event_fields.update(details)
    run.event("data", **event_fields)
    return fingerprint


def build_ir_eval_inputs(
    eval_records: list[dict[str, str]],
) -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    """Build `(queries, corpus, relevant_docs)` from held-out `(title, abstract)` pairs."""
    queries = {f"q{index}": record["title"] for index, record in enumerate(eval_records)}
    corpus = {f"d{index}": record["abstract"] for index, record in enumerate(eval_records)}
    relevant_docs = {f"q{index}": {f"d{index}"} for index in range(len(eval_records))}
    return queries, corpus, relevant_docs


def extract_ir_metrics(results: dict[str, Any]) -> dict[str, float]:
    """Extract `eval/ndcg_at_10` and `eval/recall_at_10` from `InformationRetrievalEvaluator`."""

    def _find(suffix: str) -> float:
        for preferred in (f"cosine_{suffix}", suffix):
            if preferred in results:
                return float(results[preferred])
        for key, value in results.items():
            if key.endswith(f"_cosine_{suffix}") or key.endswith(f"_{suffix}"):
                return float(value)
        raise KeyError(f"evaluator output missing metric ending with {suffix!r}: {sorted(results)}")

    return {
        "eval/ndcg_at_10": _find("ndcg@10"),
        "eval/recall_at_10": _find("recall@10"),
    }


def loss_to_perplexity(eval_loss: float) -> float:
    """Convert mean cross-entropy loss into perplexity without overflowing on extreme values."""
    return math.exp(eval_loss) if eval_loss < 100.0 else float("inf")


def longest_texts(records: list[dict[str, Any]], key: str, count: int) -> list[str]:
    """Return the longest values of one field, for the memory check's sample.

    The check extends its sample to the full batch as if every example were that size, and a
    batch of texts is padded to its longest member. The first rows make an ordinary batch;
    the batch that runs out of memory is the one with the longest text in it. Three projects
    that sampled their first rows measured 1.4 to 5.2 times the estimate (docs/preflight.md).
    """
    return sorted((str(record[key]) for record in records), key=len, reverse=True)[:count]


def build_whitespace_tokenizer(texts: list[str], max_length: int) -> Any:
    """Train an in-memory WordLevel whitespace tokeniser wrapped in `PreTrainedTokenizerFast`."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    from transformers import PreTrainedTokenizerFast

    unk_token = "[UNK]"
    pad_token = "[PAD]"
    cls_token = "[CLS]"
    sep_token = "[SEP]"
    eos_token = "<|endoftext|>"

    backend = Tokenizer(WordLevel(unk_token=unk_token))
    backend.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(
        special_tokens=[unk_token, pad_token, cls_token, sep_token, eos_token],
        min_frequency=1,
    )
    backend.train_from_iterator(texts, trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token=unk_token,
        pad_token=pad_token,
        cls_token=cls_token,
        sep_token=sep_token,
        eos_token=eos_token,
        bos_token=eos_token,
        model_max_length=max_length,
    )


def _resolve_cache_dir(cfg: Any, data_mod: Any, tmp_dir: Path) -> Path:
    if str(cfg.cache_dir).strip():
        return Path(str(cfg.cache_dir)).expanduser()
    if not bool(cfg.tiny):
        try:
            configured = resolve_alias(str(cfg.data))
        except KeyError:
            pass
        else:
            return configured if configured.is_dir() else configured.parent
        return data_mod.DEFAULT_CACHE_DIR
    return tmp_dir / "cache"


def _resolve_output_dir(run: Any, cfg: Any, tmp_dir: Path) -> Path:
    if str(cfg.output_dir).strip():
        return Path(str(cfg.output_dir)).expanduser()
    run_dir = getattr(run, "dir", None)
    if run_dir is not None and not bool(cfg.tiny):
        return Path(run_dir) / "artifacts" / "hf_output"
    return tmp_dir / "hf_output"


def _build_tiny_sentence_transformer(texts: list[str], max_seq_length: int, model_dir: Path) -> Any:
    """Create a tiny randomly initialised `SentenceTransformer` on disk with no network."""
    from sentence_transformers import SentenceTransformer
    from transformers import BertConfig, BertModel

    try:
        from sentence_transformers.sentence_transformer.modules import (
            Normalize,
            Pooling,
            Transformer,
        )

        legacy_pooling = False
    except ImportError:
        from sentence_transformers import models

        Normalize = models.Normalize
        Pooling = models.Pooling
        Transformer = models.Transformer
        legacy_pooling = True

    tokenizer = build_whitespace_tokenizer(texts, max_length=max_seq_length)
    hidden_size = 64
    bert_config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=hidden_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=max_seq_length + 2,
        pad_token_id=tokenizer.pad_token_id,
    )
    bert_model = BertModel(bert_config)
    model_dir.mkdir(parents=True, exist_ok=True)
    bert_model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    word_model = Transformer(str(model_dir), max_seq_length=max_seq_length)
    pooling = (
        Pooling(hidden_size, pooling_mode_mean_tokens=True)
        if legacy_pooling
        else Pooling(embedding_dimension=hidden_size, pooling_mode="mean")
    )
    return SentenceTransformer(modules=[word_model, pooling, Normalize()], device="cpu")


def run_embedding(
    run: Any,
    cfg: Any,
    data_mod: Any,
    backend: Any,
    cache_dir: Path,
    out_dir: Path,
) -> None:
    """Fine-tune and evaluate a sentence-embedding model with `SentenceTransformerTrainer`."""
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.evaluation import InformationRetrievalEvaluator
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    from training_tracker.integrations.transformers import TrackerCallback

    seed = int(cfg.seed)
    total_records = int(cfg.total_records)
    if bool(cfg.tiny):
        records = data_mod.generate_synthetic_arxiv(total_records, seed=seed)
        cache_path = data_mod.write_jsonl(cache_dir / "arxiv_tiny.jsonl", records)
    else:
        records, cache_path, _ = data_mod.load_or_fetch_arxiv(
            cache_dir, num_records=total_records, refresh=bool(cfg.refresh_data)
        )

    train_records, eval_records = data_mod.split_records(
        records, eval_size=int(cfg.eval_size), seed=seed
    )
    if int(cfg.train_size) > 0:
        train_records = train_records[: int(cfg.train_size)]

    fingerprint = record_dataset_hash(
        run,
        str(cfg.data),
        cache_path,
        seed=seed,
        details={"train": len(train_records), "eval": len(eval_records)},
    )
    print(
        f"data: {len(train_records)} train pairs, {len(eval_records)} eval pairs "
        f"(sha256={fingerprint['sha256'][:12]}...)"
    )

    train_dataset = Dataset.from_dict(
        {
            "anchor": [record["title"] for record in train_records],
            "positive": [record["abstract"] for record in train_records],
        }
    )
    queries, corpus, relevant_docs = build_ir_eval_inputs(eval_records)
    ir_evaluator = InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        batch_size=int(cfg.eval_batch_size),
        show_progress_bar=False,
    )

    max_seq_length = int(cfg.max_seq_length)
    if bool(cfg.tiny):
        all_texts = [r["title"] for r in records] + [r["abstract"] for r in records]
        model = _build_tiny_sentence_transformer(all_texts, max_seq_length, out_dir / "tiny_st")
    else:
        model = SentenceTransformer(str(cfg.model_name), device="cpu")
        model.max_seq_length = max_seq_length

    run.declare_task("embedding")
    run.declare_metric("eval/ndcg_at_10", "max", split="val", primary=True)
    run.declare_metric("eval/recall_at_10", "max", split="val")

    before_metrics = extract_ir_metrics(ir_evaluator(model))
    run.log(before_metrics, step=0)
    print(
        f"before: ndcg@10={before_metrics['eval/ndcg_at_10']:.4f}  "
        f"recall@10={before_metrics['eval/recall_at_10']:.4f}"
    )

    loss = MultipleNegativesRankingLoss(model)
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "trainer"),
        max_steps=int(cfg.max_steps),
        per_device_train_batch_size=int(cfg.batch_size),
        per_device_eval_batch_size=int(cfg.eval_batch_size),
        learning_rate=float(cfg.learning_rate),
        warmup_steps=float(cfg.warmup_steps),
        logging_steps=int(cfg.logging_steps),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        use_cpu=(backend.name == "cpu"),
        fp16=bool(cfg.fp16),
        bf16=bool(cfg.bf16),
        seed=seed,
        data_seed=seed,
        dataloader_pin_memory=(backend.name in ("cuda", "rocm")),
    )
    from training_tracker.torch.preflight import check, compare

    # Match the trainer's paired-text loss, with the longest texts: see longest_texts.
    count = min(2, int(cfg.batch_size))
    sample_batch = {
        "anchor": model.tokenize(longest_texts(train_records, "title", count)),
        "positive": model.tokenize(longest_texts(train_records, "abstract", count)),
    }
    report = check(
        run,
        model,
        sample_batch,
        batch_size=int(cfg.batch_size),
        optimizer="adamw",
        loss_fn=lambda m, b: loss([dict(b["anchor"]), dict(b["positive"])], None),
        precision="amp" if bool(cfg.fp16) or bool(cfg.bf16) else "fp32",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=loss,
        callbacks=[TrackerCallback(project=PROJECT)],
    )
    trainer.train()
    if report is not None:
        compare(run, report)

    final_step = int(getattr(trainer.state, "global_step", int(cfg.max_steps)))
    after_metrics = extract_ir_metrics(ir_evaluator(model))
    run.log(after_metrics, step=final_step)
    print(
        f"after (step {final_step}): ndcg@10={after_metrics['eval/ndcg_at_10']:.4f}  "
        f"recall@10={after_metrics['eval/recall_at_10']:.4f}"
    )


def _blocks_to_dataset(blocks: list[list[int]], dataset_cls: Any) -> Any:
    if not blocks:
        raise ValueError("packed block list is empty; increase text count or lower block_size")
    mask = [1] * len(blocks[0])
    return dataset_cls.from_dict(
        {
            "input_ids": blocks,
            "attention_mask": [list(mask) for _ in blocks],
            "labels": [list(block) for block in blocks],
        }
    )


def run_causal_lm(
    run: Any,
    cfg: Any,
    data_mod: Any,
    backend: Any,
    cache_dir: Path,
    out_dir: Path,
) -> None:
    """Fine-tune and evaluate a small causal LM on packed arXiv abstract blocks."""
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GPT2Config,
        GPT2LMHeadModel,
        Trainer,
        TrainingArguments,
        default_data_collator,
    )

    from training_tracker.integrations.transformers import TrackerCallback

    seed = int(cfg.seed)
    block_size = int(cfg.block_size)
    if bool(cfg.tiny):
        arxiv_records = data_mod.generate_synthetic_arxiv(int(cfg.total_records), seed=seed)
        general_records = data_mod.generate_synthetic_general(int(cfg.general_eval_size), seed=seed)
        arxiv_path = data_mod.write_jsonl(cache_dir / "arxiv_tiny.jsonl", arxiv_records)
        general_path = data_mod.write_jsonl(cache_dir / "general_tiny.jsonl", general_records)
    else:
        arxiv_records, arxiv_path, _ = data_mod.load_or_fetch_arxiv(
            cache_dir, num_records=int(cfg.total_records), refresh=bool(cfg.refresh_data)
        )
        general_records, general_path, _ = data_mod.load_or_fetch_general(
            cache_dir, num_records=int(cfg.general_eval_size), refresh=bool(cfg.refresh_data)
        )

    train_records, eval_records = data_mod.split_records(
        arxiv_records, eval_size=int(cfg.eval_size), seed=seed
    )
    domain_fp = record_dataset_hash(
        run,
        str(cfg.data),
        arxiv_path,
        seed=seed,
        details={"train": len(train_records), "eval": len(eval_records)},
    )
    general_fp = record_dataset_hash(
        run,
        str(cfg.general_data),
        general_path,
        details={"general_eval": len(general_records)},
    )
    print(
        f"data: {len(train_records)} train, {len(eval_records)} domain eval "
        f"(sha256={domain_fp['sha256'][:12]}...), "
        f"{len(general_records)} general eval (sha256={general_fp['sha256'][:12]}...)"
    )

    if bool(cfg.tiny):
        corpus_texts = [r["abstract"] for r in arxiv_records] + [r["text"] for r in general_records]
        tokenizer = build_whitespace_tokenizer(corpus_texts, max_length=block_size)
        model_config = GPT2Config(
            vocab_size=len(tokenizer),
            n_positions=block_size,
            n_embd=64,
            n_layer=2,
            n_head=2,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        model = GPT2LMHeadModel(model_config)
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_name))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(str(cfg.model_name))

    eos_id = int(tokenizer.eos_token_id)

    def _encode_texts(texts: list[str]) -> list[list[int]]:
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False)
        return encoded["input_ids"]

    train_blocks = data_mod.pack_token_blocks(
        _encode_texts([r["abstract"] for r in train_records]), eos_id, block_size=block_size
    )
    domain_eval_blocks = data_mod.pack_token_blocks(
        _encode_texts([r["abstract"] for r in eval_records]), eos_id, block_size=block_size
    )
    general_eval_blocks = data_mod.pack_token_blocks(
        _encode_texts([r["text"] for r in general_records]), eos_id, block_size=block_size
    )

    train_dataset = _blocks_to_dataset(train_blocks, Dataset)
    domain_eval_dataset = _blocks_to_dataset(domain_eval_blocks, Dataset)
    general_eval_dataset = _blocks_to_dataset(general_eval_blocks, Dataset)

    run.declare_task("language-model")
    run.declare_metric("eval/perplexity_domain", "min", split="val", primary=True)
    run.declare_metric("eval/perplexity_general", "min", split="val")

    training_args = TrainingArguments(
        output_dir=str(out_dir / "trainer"),
        max_steps=int(cfg.max_steps),
        per_device_train_batch_size=int(cfg.batch_size),
        per_device_eval_batch_size=int(cfg.eval_batch_size),
        gradient_accumulation_steps=int(cfg.gradient_accumulation_steps),
        learning_rate=float(cfg.learning_rate),
        warmup_steps=float(cfg.warmup_steps),
        logging_steps=int(cfg.logging_steps),
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        use_cpu=(backend.name == "cpu"),
        fp16=bool(cfg.fp16),
        bf16=bool(cfg.bf16),
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
        dataloader_pin_memory=(backend.name in ("cuda", "rocm")),
    )
    from training_tracker.torch.preflight import check, compare

    sample_batch = default_data_collator(
        [train_dataset[i] for i in range(min(2, int(cfg.batch_size), len(train_dataset)))]
    )
    report = check(
        run,
        model,
        sample_batch,
        batch_size=int(cfg.batch_size),
        optimizer="adamw",
        precision="amp" if bool(cfg.fp16) or bool(cfg.bf16) else "fp32",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=domain_eval_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        callbacks=[TrackerCallback(project=PROJECT)],
    )

    def _eval_perplexities() -> dict[str, float]:
        dom = trainer.evaluate(eval_dataset=domain_eval_dataset, metric_key_prefix="eval_domain")
        gen = trainer.evaluate(eval_dataset=general_eval_dataset, metric_key_prefix="eval_general")
        return {
            "eval/perplexity_domain": loss_to_perplexity(float(dom["eval_domain_loss"])),
            "eval/perplexity_general": loss_to_perplexity(float(gen["eval_general_loss"])),
        }

    before_metrics = _eval_perplexities()
    run.log(before_metrics, step=0)
    print(
        f"before: domain_ppl={before_metrics['eval/perplexity_domain']:.2f}  "
        f"general_ppl={before_metrics['eval/perplexity_general']:.2f}"
    )

    trainer.train()
    if report is not None:
        compare(run, report)

    final_step = int(getattr(trainer.state, "global_step", int(cfg.max_steps)))
    after_metrics = _eval_perplexities()
    run.log(after_metrics, step=final_step)
    print(
        f"after (step {final_step}): domain_ppl={after_metrics['eval/perplexity_domain']:.2f}  "
        f"general_ppl={after_metrics['eval/perplexity_general']:.2f}"
    )


def main(argv: list[str] | None = None) -> None:
    """Entry point for both `--task embedding` and `--task causal-lm`."""
    task, tiny, remaining = parse_cli(argv)
    defaults = default_config(task, tiny=tiny)
    run = tt.init(project=PROJECT, config=defaults, argv=remaining)
    cfg = run.config

    # Import torch before seeding so `seed_everything` seeds PyTorch generators too.
    import torch  # noqa: F401

    from training_tracker.torch import select_device

    tt.seed_everything(int(cfg.seed))
    backend = select_device(run)
    print(f"backend: {backend.name} on {backend.device_name} ({backend.framework})")

    data_mod = _load_data_module()
    with tempfile.TemporaryDirectory(prefix="tt_finetune_text_") as tmp_name:
        tmp_dir = Path(tmp_name)
        cache_dir = _resolve_cache_dir(cfg, data_mod, tmp_dir)
        out_dir = _resolve_output_dir(run, cfg, tmp_dir)
        if cfg.task == "embedding":
            run_embedding(run, cfg, data_mod, backend, cache_dir, out_dir)
        elif cfg.task == "causal-lm":
            run_causal_lm(run, cfg, data_mod, backend, cache_dir, out_dir)
        else:
            raise ValueError(f"unknown task {cfg.task!r}")

    run.finish()


if __name__ == "__main__":
    main()
