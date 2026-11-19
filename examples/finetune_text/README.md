# Fine-tuning text models on physics and mathematics abstracts

This example fine-tunes a sentence-embedding model and a small causal language model on arXiv mathematics and physics metadata, tracked through Reapoch's `TrackerCallback` (`training_tracker.integrations.transformers`).

## What each task shows

- **`--task embedding`**: adapts `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) to match paper titles to abstracts with `SentenceTransformerTrainer`, `MultipleNegativesRankingLoss`, and `BatchSamplers.NO_DUPLICATES`. It evaluates held-out titles as queries against the held-out abstract pool before and after training, logging `eval/ndcg_at_10` and `eval/recall_at_10` (both declared `max`).
- **`--task causal-lm`**: runs a full float32 fine-tune of `HuggingFaceTB/SmolLM2-135M` (Apache-2.0; `EleutherAI/pythia-70m` works as a smaller Apache-2.0 alternative) with the plain `Trainer` on abstracts packed into 128-token blocks separated by the end-of-text token. It measures perplexity before and after training on held-out arXiv abstracts (`eval/perplexity_domain`, `min`) and on held-out general English prose (`eval/perplexity_general`, `min`) so domain gains and general-domain forgetting appear in the same run.

## Commands

Install the example dependencies into an environment that already provides PyTorch for your backend (CPU, CUDA, or ROCm), then run the offline `--tiny` plumbing check first:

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

Any default hyperparameter can be overridden with `key=value` arguments after the script name, or via `tt config set datasets.arxiv_math_physics PATH`:

```bash
tt run -- python train.py --task causal-lm model_name=EleutherAI/pythia-70m learning_rate=3e-5
tt run -- python train.py --task embedding cache_dir=/path/to/cache seed=1
```

## Data sources and licences

- **arXiv titles, abstracts, and primary categories (`arxiv_math_physics.jsonl`)**: fetched from arXiv's Atom query API (`https://export.arxiv.org/api/query`) across mathematics and physics categories (`math.*`, `physics.*`, `quant-ph`, `hep-th`, `cond-mat.*`, `astro-ph.*`, `gr-qc`, `math-ph`). Under the [arXiv API Terms of Use](https://info.arxiv.org/help/api/tou.html), descriptive metadata is dedicated to the public domain under **CC0 1.0 Universal**. We use arXiv's own API rather than a third-party dataset dump because it needs no account or external credentials, comes directly from the authoritative source documented in the [arXiv API User's Manual](https://info.arxiv.org/help/api/user-manual.html), and 12,000 records require only 12 paged requests of 1,000 entries (about 37 seconds once, enforcing a >= 3.1 s interval between requests on a single connection) before caching locally as JSONL. Thank you to arXiv for use of its open access interoperability.
- **General-text held-out set (`wikitext2_test.jsonl`)**: 400 prose paragraphs from the `test` split of [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-2-raw-v1`), licensed under **CC-BY-SA-3.0** and **GFDL**, fetched without an account via the public Hugging Face Datasets Server [`/rows` endpoint](https://datasets-server.huggingface.co/rows).
- **Models**:
  - [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) — Apache-2.0.
  - [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) — Apache-2.0.
  - [`EleutherAI/pythia-70m`](https://huggingface.co/EleutherAI/pythia-70m) — Apache-2.0 (documented alternative).

All cached files are stored under `examples/finetune_text/cache/` by default (or `cache_dir=...`), split deterministically with `seed`, and fingerprinted by content SHA-256 on each run via `run.dataset` (or `dataset_fingerprint` when no `[datasets]` alias is configured).

## Expected time and memory (estimates, unconfirmed)

The figures below are rough unconfirmed estimates, not measurements from an actual run:

- **`--tiny` on CPU**: estimated under 1 minute and under 1 GB RAM (no network downloads).
- **`--task embedding` on a 16 GB Tesla T4** (10,000 pairs, 200 steps, batch 32, sequence length 128, float32): estimated 10 to 15 minutes (including ~37 s initial arXiv fetch on first run) and roughly 2 to 4 GB VRAM.
- **`--task causal-lm` on a 16 GB Tesla T4** (150 optimiser steps, micro-batch 2, gradient accumulation 4, block size 128, float32): estimated 10 to 20 minutes and roughly 4 to 8 GB VRAM for `SmolLM2-135M` (less for `EleutherAI/pythia-70m`).

## What has been run

On 2026-11-17, on Linux, on the CPU only, with PyTorch 2.15.0, Transformers 5.23.0 and Sentence Transformers 6.3.0:

- `--tiny` for both tasks: about 6 seconds each. Embedding: nDCG@10 0.573 before, 0.687 after 8 steps. Language model: perplexity on the generated domain text 1022 before, 751 after 8 steps.
- `--task embedding` at a small size (`total_records=1000 train_size=800 eval_size=200 max_steps=20 batch_size=16`): 33 seconds, with all-MiniLM-L6-v2 downloaded from Hugging Face and 1,000 records fetched from the arXiv API. nDCG@10 0.9866 before, 0.9881 after; Recall@10 0.995 before, 1.000 after. With only 200 abstracts to choose from the task is nearly solved before training, so this run shows that the pieces work, not what fine-tuning gains.
- `--task causal-lm` at a small size (`total_records=1000 eval_size=100 general_eval_size=100 max_steps=6`): 21 minutes, about 140 seconds per optimiser step on 8 CPU cores, with SmolLM2-135M. Perplexity on held-out abstracts 40.91 before, 40.51 after; on general text 35.37 before and after.

Not run: the default sizes, any GPU, Colab, Windows, macOS, mixed precision, and `EleutherAI/pythia-70m`. The times and memory figures above this section are estimates that no run has confirmed.
