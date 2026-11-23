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

- **arXiv titles, abstracts, and primary categories (`arxiv_math_physics.jsonl`)**: fetched from arXiv's Atom query API (`https://export.arxiv.org/api/query`) across mathematics and physics categories (`math.*`, `physics.*`, `quant-ph`, `hep-th`, `cond-mat.*`, `astro-ph.*`, `gr-qc`, `math-ph`). Under the [arXiv API Terms of Use](https://info.arxiv.org/help/api/tou.html), descriptive metadata is dedicated to the public domain under **CC0 1.0 Universal**. We use arXiv's own API rather than a third-party dataset dump because it needs no account or external credentials, comes directly from the authoritative source documented in the [arXiv API User's Manual](https://info.arxiv.org/help/api/user-manual.html), and 12,000 records are taken in turn from eight category queries in pages of 1,000 entries because the API serves at most 10,000 results of one query — at least 12 paged requests (about 34 seconds across 11 intervals at 3.1 seconds apart, or slightly more when cross-listed papers are deduplicated) before caching locally as JSONL. Thank you to arXiv for use of its open access interoperability.
- **General-text held-out set (`wikitext2_test.jsonl`)**: 400 prose paragraphs from the `test` split of [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-2-raw-v1`), licensed under **CC-BY-SA-3.0** and **GFDL**, fetched without an account via the public Hugging Face Datasets Server [`/rows` endpoint](https://datasets-server.huggingface.co/rows).
- **Models**:
  - [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) — Apache-2.0.
  - [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) — Apache-2.0.
  - [`EleutherAI/pythia-70m`](https://huggingface.co/EleutherAI/pythia-70m) — Apache-2.0 (documented alternative).

All cached files are stored under `examples/finetune_text/cache/` by default (or `cache_dir=...`), split deterministically with `seed`, and fingerprinted by content SHA-256 on each run via `run.dataset` (or `dataset_fingerprint` when no `[datasets]` alias is configured).

## Time and memory

Measured on 2026-11-18 at the default sizes and on the default data, on a cloud machine with a 16 GB NVIDIA T4, float32 (one run of each task):

| Task | Time | Peak GPU memory (PyTorch's allocator / the card) | GPU energy |
|---|---|---|---|
| `--task embedding` (200 steps, batch 32) | 2 min 22 s | 1,278 MiB / 1,597 MiB | 1.1 Wh |
| `--task causal-lm` (150 steps, micro-batch 2, accumulation 4) | 3 min 38 s | 1,450 MiB / 2,215 MiB | 4.4 Wh |

The first run also fetches the data: 12,000 arXiv records in 15 requests, which took 51 seconds from a desktop and about 4 minutes from the cloud machine. `--tiny` on a CPU takes about 6 seconds a task and downloads nothing. On 8 CPU cores without a GPU the language-model task takes about 140 seconds an optimiser step, so use a GPU for anything but `--tiny`.

## What has been run

On 2026-11-17, on Linux, on the CPU only, with PyTorch 2.15.0, Transformers 5.23.0 and Sentence Transformers 6.3.0:

- `--tiny` for both tasks: about 6 seconds each. Embedding: nDCG@10 0.573 before, 0.687 after 8 steps. Language model: perplexity on the generated domain text 1022 before, 751 after 8 steps.
- `--task embedding` at a small size (`total_records=1000 train_size=800 eval_size=200 max_steps=20 batch_size=16`): 33 seconds, with all-MiniLM-L6-v2 downloaded from Hugging Face and 1,000 records fetched from the arXiv API. nDCG@10 0.9866 before, 0.9881 after; Recall@10 0.995 before, 1.000 after. With only 200 abstracts to choose from the task is nearly solved before training, so this run shows that the pieces work, not what fine-tuning gains.
- `--task causal-lm` at a small size (`total_records=1000 eval_size=100 general_eval_size=100 max_steps=6`): 21 minutes, about 140 seconds per optimiser step on 8 CPU cores, with SmolLM2-135M. Perplexity on held-out abstracts 40.91 before, 40.51 after; on general text 35.37 before and after.

On 2026-11-18, on a cloud machine with a 16 GB NVIDIA T4, with PyTorch 2.14.1 (CUDA 13.0) and Transformers 5.23.0, through `tt run`, at the default sizes and on the default data:

- `--task embedding`: finished in 2 min 22 s. nDCG@10 0.9424 before, 0.9532 after; Recall@10 0.9800 before, 0.9835 after. The evaluation before and after training ran on the CPU.
- `--task causal-lm`: finished in 7 min 35 s, of which about 4 minutes were the first fetch of the data. Perplexity on held-out abstracts 46.41 before, 42.07 after; on general text 37.70 before, 37.84 after (one run, one seed: the general text got slightly worse).
- The pre-flight memory check ran first in both (1.2 s and 14.8 s on the machine's two CPU cores) and said both fit: it estimated 1,607 MiB for the embedding task, which used 1,278, and 1,352 MiB for the language model, which used 1,450.
- The fetch: the first attempt from that machine died after 145 seconds on a read that timed out, which the retry did not cover then; the second fetched all 12,000 records. A timed-out read is retried now, which is tested with a stand-in and has not met a real timeout since.
- An earlier pair of runs the same day, before the fetch took its records from eight category queries, used records fetched another way and gave nDCG@10 0.9567 before and 0.9649 after: the two pairs are not comparable.

Not run: AMD or Apple GPUs, Windows, macOS, mixed precision, more than one seed, and `EleutherAI/pythia-70m`.
