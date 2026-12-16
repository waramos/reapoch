# Fine-tuning text models on physics and mathematics abstracts

This example fine-tunes a sentence-embedding model and a small causal language model on arXiv mathematics and physics metadata, tracked through Reapoch's `TrackerCallback` (`training_tracker.integrations.transformers`).

## What each task shows

- **`--task embedding`**: adapts `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) to match paper titles to abstracts with `SentenceTransformerTrainer`, `MultipleNegativesRankingLoss`, and `BatchSamplers.NO_DUPLICATES`. It evaluates held-out titles against the held-out abstract pool before and after training, logging `eval/ndcg_at_10` and `eval/recall_at_10` (both `max`).
- **`--task causal-lm`**: runs a full float32 fine-tune of `HuggingFaceTB/SmolLM2-135M` (Apache-2.0; smaller alternative `EleutherAI/pythia-70m`, Apache-2.0) with `Trainer` on abstracts packed into 128-token blocks separated by the end-of-text token. It logs perplexity before and after training on held-out arXiv abstracts (`eval/perplexity_domain`, `min`) and general English prose (`eval/perplexity_general`, `min`) so domain gains and general-domain forgetting appear together.

## Commands

Install dependencies into an environment that already provides PyTorch for your backend (CPU, CUDA, or ROCm), then run the offline `--tiny` plumbing check:

```bash
pip install -r requirements.txt

# Offline plumbing check on CPU: synthetic data, tiny randomly initialised model, in-memory whitespace tokeniser
tt run -- python train.py --task embedding --tiny
tt run -- python train.py --task causal-lm --tiny
```

Run the full tasks on a GPU backend (for example CUDA on a 16 GB T4, or ROCm):

```bash
tt run -- python train.py --task embedding
tt run -- python train.py --task causal-lm
```

Override any default hyperparameter with `key=value`, or set a dataset path via `tt config set datasets.arxiv_math_physics PATH`:

```bash
tt run -- python train.py --task causal-lm model_name=EleutherAI/pythia-70m learning_rate=3e-5
tt run -- python train.py --task embedding cache_dir=/path/to/cache seed=1
```

## Data sources and licences

- **arXiv titles, abstracts, and primary categories (`arxiv_math_physics.jsonl`)**: fetched from arXiv's Atom API (`https://export.arxiv.org/api/query`) across `math.*`, `physics.*`, `quant-ph`, `hep-th`, `cond-mat.*`, `astro-ph.*`, `gr-qc`, and `math-ph` ([arXiv API User's Manual](https://info.arxiv.org/help/api/user-manual.html)). Under the [arXiv API Terms of Use](https://info.arxiv.org/help/api/tou.html), descriptive metadata is **CC0 1.0 Universal**. Using arXiv's own API rather than a third-party dump needs no account or credentials and comes from the authoritative source; it pulls 12,000 records in turn from eight category queries in 1,000-entry pages (since one query caps at 10,000 results), taking at least 12 paged requests (about 34 seconds across 11 intervals at 3.1 seconds apart, or slightly more after cross-list deduplication) before caching as JSONL. Thank you to arXiv for use of its open access interoperability.
- **General-text held-out set (`wikitext2_test.jsonl`)**: 400 prose paragraphs from the `test` split of [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-2-raw-v1`), licensed under **CC-BY-SA-3.0** and **GFDL**, fetched without an account via the Hugging Face Datasets Server [`/rows` endpoint](https://datasets-server.huggingface.co/rows).
- **Models**:
  - [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) — Apache-2.0.
  - [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) — Apache-2.0.
  - [`EleutherAI/pythia-70m`](https://huggingface.co/EleutherAI/pythia-70m) — Apache-2.0 (documented alternative).

Cached files live under `examples/finetune_text/cache/` by default (or `cache_dir=...`), split deterministically by `seed`, and content-fingerprinted (SHA-256) per run via `run.dataset` (or `dataset_fingerprint` without a `[datasets]` alias).

## Time and memory

Measured on 2026-11-18 at default sizes and data on a cloud 16 GB NVIDIA T4 in float32 (one run per task):

| Task | Time | Peak GPU memory (PyTorch's allocator / the card) | GPU energy |
|---|---|---|---|
| `--task embedding` (200 steps, batch 32) | 2 min 22 s | 1,278 MiB / 1,597 MiB | 1.1 Wh |
| `--task causal-lm` (150 steps, micro-batch 2, accumulation 4) | 3 min 38 s | 1,450 MiB / 2,215 MiB | 4.4 Wh |

The first run also fetches 12,000 arXiv records in 15 requests (51 seconds on a desktop; about 4 minutes on the cloud machine). `--tiny` on CPU takes about 6 seconds per task with no downloads. On 8 CPU cores, `--task causal-lm` takes about 140 seconds per optimiser step, so use a GPU for anything beyond `--tiny`.

## What has been run

On 2026-11-17 (Linux, CPU only, PyTorch 2.15.0, Transformers 5.23.0, Sentence Transformers 6.3.0):

- `--tiny` for both tasks: about 6 seconds each. Embedding: nDCG@10 0.573 before, 0.687 after 8 steps. Language model: perplexity on generated domain text 1022 before, 751 after 8 steps.
- `--task embedding` small size (`total_records=1000 train_size=800 eval_size=200 max_steps=20 batch_size=16`): 33 seconds (downloading all-MiniLM-L6-v2 from Hugging Face and 1,000 arXiv records). nDCG@10 0.9866 before, 0.9881 after; Recall@10 0.995 before, 1.000 after. With only 200 abstracts in the pool the task is nearly solved before training, so this tests plumbing rather than fine-tuning gains.
- `--task causal-lm` small size (`total_records=1000 eval_size=100 general_eval_size=100 max_steps=6`): 21 minutes (about 140 seconds per optimiser step on 8 CPU cores) with SmolLM2-135M. Perplexity on held-out abstracts 40.91 before, 40.51 after; on general text 35.37 before and after.

On 2026-11-18 (cloud 16 GB NVIDIA T4, PyTorch 2.14.1 CUDA 13.0, Transformers 5.23.0, via `tt run`, default sizes and data):

- `--task embedding`: 2 min 22 s. nDCG@10 0.9424 before, 0.9532 after; Recall@10 0.9800 before, 0.9835 after. Before/after evaluation ran on CPU.
- `--task causal-lm`: 7 min 35 s (including about 4 minutes for the first data fetch). Perplexity on held-out abstracts 46.41 before, 42.07 after; on general text 37.70 before, 37.84 after (one run, one seed: general text worsened slightly).
- Pre-flight memory check ran first in both (1.2 s and 14.8 s on 2 CPU cores) and passed both: estimated 1,607 MiB for embedding (actual 1,278 MiB) and 1,352 MiB for causal-lm (actual 1,450 MiB).
- Fetch: the first attempt timed out on a read after 145 seconds, before retries covered read timeouts; the second fetched all 12,000 records. Read timeouts are now retried (tested with a stand-in, not against a real timeout since).
- An earlier pair of runs that day fetched records differently (not from eight category queries) and scored nDCG@10 0.9567 before and 0.9649 after; the two pairs are not comparable.

Not run: AMD or Apple GPUs, Windows, macOS, mixed precision, more than one seed, and `EleutherAI/pythia-70m`.
