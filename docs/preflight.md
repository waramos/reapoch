# Pre-flight memory check

Before training touches the GPU, the pre-flight check estimates whether your job fits in GPU memory, system memory, and disk space.
It runs a small forward and backward pass on the CPU, measures what PyTorch keeps, and scales the result to your batch size.
If a resource will not fit, the check stops the run before moving the model to the GPU and explains why.
It only estimates memory: it does not test GPU support or promise that a training will finish.

## In a script

Keep your model and a sample batch on the CPU, call `check`, move the model to the device, and call `compare` after training:

```python
import torch
from training_tracker.torch.preflight import check, compare

report = check(
    run,
    model,
    sample_batch,
    batch_size=32,
    eval_batch_size=128,
    loss_fn=loss_fn,
    precision="amp",
    autocast_dtype=torch.bfloat16,
)
# Move the model to the device, then train.
if report is not None:
    compare(run, report)  # after training, before run.finish()
```

How `check` runs and what it accepts:

- **The sample decides the estimate**: `check` measures the sample at one and two examples and extends that in a straight line to `batch_size`, as if every example were the size of the sample's. When examples differ in size (token sequences padded to the longest in each batch, images of several sizes), build the sample from the largest ones, collated as training collates them. For text pairs, rank intact rows by the combined tokenised length of both fields, using the training tokeniser and its truncation settings, then collate those pairs. Character count is not token count; selecting the fields separately invents pairs. Padding can still make a different combination of rows cost more. A sample of the first rows describes an ordinary batch, and the batch that runs out of memory is the largest. [Batches whose size varies](#batches-whose-size-varies) has what that cost three projects.
- **Loss and forward call**: `loss_fn(model, batch)` returns the training loss. Without it, `check` reads a differentiable `loss` mapping key or attribute, or sums differentiable outputs. Pass `forward(batch)` to customise the model call; otherwise tensors call `model(batch)`, tuples and lists unpack as positional arguments, and mappings unpack as keyword arguments.
- **Mixed precision**: `precision="amp"` estimates **mixed precision**, where floating-point activations and batches use 16-bit storage instead of 32-bit to save memory.
  Pass `autocast_dtype=torch.bfloat16` or `torch.float16` (also `"bfloat16"`, `"bf16"`, `"float16"`, `"fp16"`) to say which type your script uses. This does not change `precision`: an autocast script still passes `precision="amp"`. After `select_device(run)`, the check warns if bfloat16 is declared non-native or failed its correctness probe. It prints the warning under the GPU verdict and raises a `RuntimeWarning`; the warning alone never refuses training. `TT_PREFLIGHT=off` skips it. Without a registered backend the declaration is unknown and there is no warning. `backend.autocast_dtype()` chooses a working 16-bit type, preferring native or undeclared bfloat16, then float16; float16 training needs a gradient scaler.
- **CPU training and resident data**: `check` detects `run.backend_name == "cpu"`; `target="cpu"` also selects CPU training. Pass `loader` to `check` to include **resident data** (dataset tensors held permanently in RAM). When `check` reads free memory itself, the dataset is already in that reading and is not asked for again; with a `hardware` reading you supply, taken before the data was loaded, it is added. `data.resident_in_account` in the report says which.
- **Standalone estimates**: `estimate` works without a run and defaults to GPU.
- **After training**: `compare(run, report)` flushes telemetry and compares PyTorch's measured **allocator** peak (the memory PyTorch's tensor allocator managed) against the estimated allocator total. Both exclude the **GPU context** (memory reserved on the card by the driver and framework). When card or process VRAM readings exist, `compare` records them separately against the low and high estimates including context. When the measured peak is more than 1.3 times the estimate, the limit of the high estimate, `compare` prints a sentence that says so and names the usual cause, and records it as `note`.

## Command

Run the check from the terminal without starting training:

```console
tt preflight --spec analysis_spec.py --batch-size 32 --optimizer adamw --precision fp32
```

- `--spec PATH`: path to a local analysis spec (default `analysis_spec.py`). Specs are trusted project code. They receive a CPU device and backend, no run, and no checkpoint, and must honour the CPU request by returning a `Context` with a CPU model and `loader` or `inputs`.
- `--batch-size N`: requested training batch size (required).
- `--eval-batch-size N`: optional evaluation batch size.
- `--optimizer NAME`: `sgd`, `sgd_momentum`, `adam`, `adamw` (default), or `rmsprop`.
- `--precision`: `fp32` (default) or `amp`.
- `--like RUN`: start from that run's recorded configuration. Positional `key=value` arguments such as `model.width=64` override it; missing settings explain how to pass an override or `--like RUN`.
- `--backend NAME` and `--env ENV`: `--backend` picks the configured environment, and `--env` (`-e`) overrides it. `--backend cpu` skips GPU probes and marks GPU memory as `not used`.
- `--json`: print one strict JSON document to stdout. Any output printed by the spec goes to stderr.

The launcher reads hardware capacities before hiding the card from the spec (except under `--backend rocm`, where hiding cards can abort ROCm at startup; there the CPU request and tensor check are the guard). No installation or download is part of the check, and no `--yes` flag is needed.

**Exit codes**: `0` for `fits`, `tight`, `unknown`, or `not used`; `9` if any resource `does not fit`; `2` for invalid arguments or missing settings (printing an error document under `--json`; `--like RUN` lookup failures exit with `3` or `4`).

## Reading the report

Here is a report printed on a desktop with an 8 GB card:

```text
Pre-flight: batch size 16, fp32, adamw

  GPU memory     fits          needs 3.5 GiB to 4.4 GiB, 7.4 GiB free
  System memory  fits          needs 2.9 GiB to 3.8 GiB, 55.6 GiB free
  Disk           fits          needs 29.4 MiB to 38.3 MiB, 273 GiB free
  System account: 2 GiB process allowance + weights + measured largest CPU pass + two batch copies + resident data
  Deciding phase: training; evaluation batch size 32

Where the GPU memory goes (low estimate):
  activations kept for the backward pass      2.4 GiB   70 %   grows with the batch: 155 MiB an example
  working memory of the backward pass         512 MiB   14 %
  GPU context (allowance, not measured)       512 MiB   14 %
  the batch itself                           16.0 MiB    0 %
  optimiser state                            14.7 MiB    0 %
  weights                                     7.4 MiB    0 %
  gradients                                   7.4 MiB    0 %
```

GiB and MiB use powers of 1024. Free GPU memory excludes VRAM already used by the display and other programs. Free system memory honours any known container limit. Missing capacity readings appear as `unknown`, not zero. On CPU training, GPU memory shows `not used` and cannot block the run.

**Verdicts**:
- **fits**: the high estimate is at most 85 % of free space.
- **tight**: the low estimate fits, but the high estimate exceeds 85 % of free space. The training may run or fail part-way.
- **does not fit**: the low estimate exceeds free space.

When a resource is `tight` or `does not fit`, **Why** explains the shortfall and **What would fit** suggests a smaller batch size. It explains **gradient accumulation** (running several smaller batches before each weight update to keep the effective batch size) when your script supports it. It also checks mixed precision if your script and backend offer it. When the example count is known, `largest_batch_size` is capped at that count; larger capacities report that any batch up to the data's size fits. CPU suggestions use system memory, including cheaply known resident data.

**On a refusal**: `check` always prints the report once and records a `preflight` event. If any resource `does not fit`, `check` records a `preflight_refused` event and raises `PreflightError` before moving the model to the GPU. `PreflightError` holds `.report` and a short summary naming the resource, free capacity, and what would fit. Set `TT_PREFLIGHT=warn` to warn and continue instead, or `TT_PREFLIGHT=off` to skip the check and return `None`. `tt show` summarises these events. `tt diagnose` reads the verdicts, refusal, and suggestions with their sources, and recalls a `tight` or `warn` verdict after a later out-of-memory failure.

**A model already in half precision is not checked.** The estimate comes from a forward and a backward pass on the CPU, and float16 and bfloat16 arithmetic has no fast path there: on a language model of 1.5 billion parameters loaded in float16, the check had not finished after ten minutes. `check` now sees weights in either type, says "not checked" with the reason, records a `preflight_skipped` event and returns nothing, in well under a second. To have such a model checked, call `check` while it is float32 and convert it afterwards, with `precision="amp"` so that the activations are counted at half size. Mixed precision through `torch.autocast` on a float32 model is not affected: that is what `precision="amp"` is for.

## What is counted and how

- **Weights and gradients**: weights count parameters and buffers; gradients count only trainable parameters.
- **Optimiser state**: plain SGD needs 0 state copies, momentum SGD needs 1, and Adam, AdamW, and RMSprop need 2. An optimiser instance uses its existing tensor state and falls back to this table for uninitialised parameters, recognising `momentum` and `amsgrad` options.
- **Activations kept for backward**: storage (the memory shared by a tensor and its views) kept to compute gradients is counted once per unique storage, excluding parameters, buffers, and the batch.
- **Backward working space**: 2 copies of the largest tensor among the forward pass's module inputs and outputs and the tensors kept for backward, including frozen layers. Unsupported storage kinds, such as sparse tensors, are skipped.
- **The batch itself**: counted per example from the sample batch tensors.
- **Small CPU samples**: the check runs copies at batch sizes 1 and 2, or 2 and up to 4 for batch normalisation. It fits a fixed part plus a per-example part and extends the line to the requested batch. With only one size, all measured memory is treated as per-example.
- **Mixed precision**: wide floating-point storage (above 2 bytes per element) uses 2 bytes per element for batches and activations; integer inputs, weights, and gradients keep their sizes. `torch.autocast` is not executed.
- **Low and high GPU estimates**: the low estimate sums the allocator parts plus a 512 MiB context allowance. The high estimate is 1.3 times the sum **without** context, plus the 512 MiB context.

## Evaluation

Pass `eval_batch_size=N` to `check` or `estimate`, or `--eval-batch-size N` to `tt preflight`, when evaluation uses a different batch size; omit it for a training-only check. Evaluation runs at the same small sample sizes in `eval` mode under `torch.no_grad()`, using the same inputs and `loss_fn` (which must honour that mode and gradient setting).

Forward hooks on every module observe inputs, keyword arguments, and outputs while weak references track when tensors die. Each distinct live storage (including views, excluding weights, buffers, and the input batch) counts once. The highest live sum plus 1 copy of the largest observed storage is fitted as fixed plus per-example memory, so skip connections count tensors waiting for a decoder together. Under `amp`, wide floating storage uses 2 bytes per element without executing autocast. Temporaries created and freed inside a single operation are unseen, and specialised storage is skipped.

The evaluation account adds weights, the evaluation batch, the extended live peak, the forward working copy, optimiser state left on the device, and the context allowance, with no gradients or new optimiser state. Low and high estimates use the same allowances as training. The larger account (training or evaluation; ties use training) decides the GPU verdict and the CPU system-memory verdict, and appears as the deciding phase. `largest_batch_size` remains about training. When evaluation decides a shortfall, advice names evaluation and gives `largest_eval_batch_size`, because lowering only the training batch cannot fix it. Model state, modes, gradients, and CPU random state are restored after both passes, including on failure. This account is the least certain figure in the report: in real U-Net trainings at four widths, evaluation used 15 to 17 % less than the estimate at three widths and 44 % more at the fourth (the table is under "Compared with real runs"). Its verdicts held in the three cases at the edge.

## Host memory and disk

- **System memory (GPU training)**: adds a 2 GiB process allowance, weights, the measured largest CPU sample pass (gradients, retained activations, backward working space, and sample batch), 2 copies of the requested batch, and known resident dataset tensors. Its high estimate is 1.3 times that sum. The 2 GiB allowance follows 31 finished GPU trainings whose host peaks were 1.0–3.2 GiB (median 2.1), independent of GPU use; larger CPU check passes had higher host peaks.
- **System memory (CPU training)**: uses the full training or evaluation allocator account plus resident data, multiplied by 1.3 for the high estimate. `sources.system` describes the formula used.
- **Disk**: counts model checkpoint tensors for bounded retention (`keep_last`, plus best-metric retention if configured, plus 1 temporary save; multiplied by 1.3 for the high estimate). Unbounded retention (`keep_last=0`, `keep_every`, or `keep_improved`) has `unknown` disk needs. (`estimate` alone counts 1 copy.)

## What is not counted

- Loader workers, OS caches, pinned copies, and Python objects.
- Training logs, serialisation overhead, and optimiser state inside checkpoints.
- Evaluation memory, unless `eval_batch_size` is supplied.
- Dataset tensors kept permanently on the device.
- Cached allocator blocks, fragmentation, and kernel workspaces (covered only by the high estimate's 30 % margin).

## Compared with real runs

Everything below compares PyTorch's allocator peak during training (`gpu/torch_peak_mb`) against the estimate without the context allowance. A ratio above 1 means training used more than estimated.

| Kind of model | Runs | Where | Measured over estimated |
|---|---|---|---|
| U-Net (convolutional segmentation), float32 | 10, and 3 recorded earlier | a 16 GB NVIDIA T4; earlier records from a T4 and from a Radeon RX 5700 XT under ROCm | 0.91 to 1.16 |
| U-Net, mixed precision | 2 | T4 | 0.92 to 0.93 |
| ResNet-18 through Lightning, SGD with momentum | 10 | T4 | 1.51 at batch 128, 1.21 at 512, 0.91 at the card's limit |
| Transformer encoder (MiniLM-L6), titles and abstracts cut at 128 tokens | 1 | T4 | 0.80 |
| Transformer decoder (SmolLM2-135M) | 5 | T4 | 1.07 to 1.19 |
| Protein transformer (ESM-2, 8M to 650M), float32 and mixed precision | 10 | T4, a 24 GB NVIDIA L4 and a 40 GB A100; four of them estimated afterwards for runs already made | 1.01 to 1.19 |
| Small MLP (a VAE of 0.6 M parameters) | 2 | T4 | 1.6 to 3.0, which is 22 to 25 MiB |

The T4 runs took place on 2026-11-18, mostly sized near the card's limit. The estimate is not a floor: a small convolutional model used up to half as much again (393 MiB more for ResNet-18 at batch 128) because library workspaces are a fixed cost outside the account. Peaks also vary across cards (3,252 MiB on a T4 versus 2,771 MiB on an L4 for the same U-Net job), so a CPU estimate cannot be closer than about 15 % across cards.

Of 54 trainings on the T4, 46 went ahead (those advised against were let through with `TT_PREFLIGHT=warn`); the rest were stopped by the check or by hand:

| The check's verdict on GPU memory | Went ahead | Trained | Ran out of memory |
|---|---|---|---|
| fits | 19 | 19 | 0 |
| tight | 12 | 8 | 4 |
| does not fit | 15 | 6 | 9 |

At the edge, with L the largest batch the check calls a fit, D the smallest it says does not fit, and B the largest that really trained:

| Model | L | D | B |
|---|---|---|---|
| U-Net, base width 64 | 25 | 40 | 38 |
| SmolLM2-135M, blocks of 128 tokens | 52 | 85 | 66 |
| ResNet-18 on 32 by 32 images | 1,910 | 2,954 | 3,153 |

On three cards (T4, L4, A100) the batch size of an ESM-2 training was left to the check (`largest_batch_size`, rounded down to a multiple of 8). All three trained the first time, using 65 to 77 % of the card's memory.

Every `fits` verdict held: none of the 13 trainings that ran out of memory had it. A third of `tight` runs failed. The largest batch called `fits` is 60 to 80 % of the largest that trains; for ResNet-18, the check rejects only the last 6 % of trainable batch sizes.

Those runs uncovered four defects, all since fixed: host memory was judged using the GPU figure and refused valid runs; `tt preflight` hid the card from its own reading; refusals printed twice and were recorded like a crash; and evaluation at a larger batch than training was not estimated.

The evaluation account against U-Net trainings on the T4 that evaluated at batch 32, at four model widths:

| Base width | Evaluation estimate, MiB | Measured evaluation peak, MiB | Measured over estimated |
|---|---|---|---|
| 32 | 2,262 | 1,887 | 0.83 |
| 64 | 4,536 | 6,521 | 1.44 |
| 128 | 9,216 | 7,724 | 0.84 |
| 192 | 14,073 | 11,891 | 0.85 |

(The width-64 case was measured three times, at two training batch sizes, and gave 1.43 to 1.44 each time.) Evaluation was the larger phase in every one, and the check said so. At widths 208 and 224 the check said that evaluation does not fit although training does; let through with `TT_PREFLIGHT=warn`, both trained their steps and then ran out of memory in evaluation. At width 192 it said tight, and that one ran.

The host-memory account against the training process's own peak (`proc/rss_mb`) in 13 runs on that machine: the peak was 0.73 to 0.95 of the low estimate in 11 of them and 1 to 3 % above it in two (the widest U-Nets, whose own CPU pass of the check is what fills the host), and below the high estimate in all.

### Batches whose size varies

Three fine-tuning projects on rented cards (2026-11-18) gave the check the first two rows of their training data as its sample. Their batches are padded to the longest text or protein in each, so an ordinary pair of rows is far smaller than the largest batch, and the estimate was far under the peak. Every verdict was "fits", and every run did fit, on cards much larger than the estimate asked for:

| Training | Card | Sample | Verdict, GPU memory | Allocator peak measured | Measured over estimated |
|---|---|---|---|---|---|
| ESM-2 8M, proteins of up to 1,022 residues, batch 16, float32 | T4 | first two rows | fits, 1.2 to 1.4 GiB | 3.63 GiB | 5.23 |
| the same | T4 | two longest rows | fits, 3.6 to 4.5 GiB | 3.63 GiB | 1.17 |
| ESM-2 150M, batch 16, bfloat16 | A100 | first two rows | fits, 5.4 to 6.9 GiB | 19.7 GiB | 4.01 |
| Sentence pairs (MiniLM-L6, names and ingredient lists cut at 96 tokens), batch 128 | T4 | first two rows | fits, 1.8 to 2.2 GiB | 2.96 GiB | 2.27 |
| the same | T4 | longest names and longest lists | fits, 4.7 to 6.0 GiB | 2.81 GiB | 0.67 |
| ByT5-small, Spanish to Nahuatl, batch 16, bfloat16 | L4 | first two rows | fits, 10.4 to 13.4 GiB | 13.7 GiB | 1.39 |

The other 19 runs with first-row samples (three sizes of the protein model and two sentence models) measured 2.03 to 5.24. With the longest rows the estimate is the one for the worst batch, which is what a memory check is for; for the sentence pairs it then errs high, because the longest name and the longest list seldom meet in one batch. `compare` now says in a sentence when a run used more than 1.3 times the estimate, and the text example in this repository now selects intact pairs by combined tokenised length rather than character count or independently selected fields.

The card itself showed much more in use than the allocator's peak in these runs (38.1 GiB of 40 on the A100 against 19.7 GiB): PyTorch keeps freed blocks of every batch shape it has seen and returns them only when an allocation would fail. That reading is not what the training needs, and the high estimate does not cover it.

With the longest rows as the sample, the 150M model was then tried on a 15 GiB T4, where it is near the limit:

| Batch and precision | Verdict, GPU memory | What happened | Measured over estimated |
|---|---|---|---|
| 16, bfloat16 | does not fit, 17.0 to 21.9 GiB; a batch of 8 or less fits | let through, ran out of memory | |
| 8, float16 | fits, 9.8 to 12.6 GiB | trained, 10.85 GiB | 1.16 |
| 4, float16 | fits, 6.3 to 8.0 GiB | trained, 6.51 GiB | 1.13 |
| 4, float32 | fits, 9.8 to 12.6 GiB | trained, 9.35 GiB | 1.00 |
| 4, bfloat16 | fits, 6.3 to 8.0 GiB | **ran out of memory** at 13.65 GiB | |

The last row is the first verdict of "fits" that was followed by running out of memory. With `precision="amp"`, pass `autocast_dtype=torch.bfloat16` to identify bfloat16. On a T4 it differs from float16: with bfloat16, PyTorch's attention had no memory-saving path on that card and kept a matrix of batch by heads by length by length for every layer (the allocations that failed were exactly that size, 320 MiB), which the same job in float16, and in float32, never allocated. A pass on the CPU cannot see which path a card will take. When told the autocast type, the check now warns for bfloat16 on a card declared not native (NVIDIA compute capability below 8.0, before Ampere), and when its bfloat16 correctness probe failed. It still cannot estimate the extra cost of emulation. Use float16 with a gradient scaler on this card.

Not compared with real runs yet: any card under ROCm beyond the U-Net records above; Apple, Intel, and DirectML backends; multi-GPU setups; and models whose memory depends on a batch's values and not only on its shape.

## What it cannot promise

- Small CPU passes cannot foresee batch-dependent shapes, dynamic control flow, kernel choices, or precision changes. Both have been seen: a sample smaller than the largest batch gave estimates a fifth of the peak, and bfloat16 on a T4 took an attention path that used more than twice the estimate after a verdict of "fits" ([Batches whose size varies](#batches-whose-size-varies)).
- When told `autocast_dtype`, the check warns about declared non-native bfloat16 or a failed bfloat16 probe. It cannot estimate the extra memory of emulation or infer the type from `precision="amp"` alone.
- Autocast may leave some operations in full precision.
- Free GPU memory shifts as other programs run, and probes on multi-GPU machines may select a different card.
- GPU context size varies by backend.
- Model state, modes, gradients, and CPU random state are restored even on failure, but custom Python side effects and other random generators are not.
- The check itself uses CPU memory, including a copy of the model state.
- Automated tests use CPU models and stand-ins for capacities and probes; the runs above are the only real-run comparisons.
