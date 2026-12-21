# The analysis spec

`tt analyze` runs analyses on a finished run. A checkpoint holds weights, not the model class or the data, so the project says once how to rebuild them: a file named `analysis_spec.py` with one function.

```python
# analysis_spec.py
from training_tracker.analysis import spec


def build(request):
    model = MyNet(**request.config.model)
    images, labels = load_validation_data(request.config.data)
    return spec.classification(request, model, images, labels)
```

```bash
tt analyze RUN --check     # which analyses this spec provides for, and what it chose
tt analyze RUN             # run them
```

That is the whole standard: **a function `build(request)` that returns a `Context`**. `tt analyze` looks for `analysis_spec.py` in the directory it is run from and then in the one the run was started in; `--spec FILE.py[:FUNCTION]` names another file or function. The file is your project's code and is executed, like the training script. For a run that was imported from a bundle only the file you name or the one in the current directory is used, never one the bundle recorded.

## What `build` receives

| Field of `request` | What it is |
|---|---|
| `config` | The run's config, as the training script saw it |
| `state` | The loaded checkpoint (a dict, usually with a `"model"` entry), or `None` when the run has none |
| `checkpoint`, `step` | The checkpoint's file name and step |
| `device`, `backend` | Where to put the model: the backend the run trained on, or the one given with `--backend` |
| `run` | A reader for the run's files |

## The factories

Writing a `Context` by hand means choosing some twenty things, and the same things for every project of a kind. The factories in `training_tracker.analysis.spec` choose them from the three things only the project knows: the model, some held-out data in memory, and the loss.

| Factory | For a model where | Attribution explains | An intervention is judged by |
|---|---|---|---|
| `spec.classification(request, model, inputs, labels)` | `model(inputs)` is scores, `(N, classes)` | the score of each example's own class | that score, or the loss |
| `spec.segmentation(request, model, images, masks, loss=...)` | `model(images)` is a mask, `(N, 1, H, W)`, logits unless `from_logits=False` | the mean foreground score of each image | Dice against the true mask (higher is better); mean foreground probability without targets |
| `spec.regression(request, model, inputs, targets)` | `model(inputs)` is numbers, `(N,)` or `(N, outputs)` | each example's prediction | the same |
| `spec.supervised(request, model, inputs, targets, loss=...)` | any other model trained on inputs and targets | what you give as `forward` | what you give as `metric` |

Each of them:

- loads the checkpoint's `"model"` weights into the model, moves it to the device and sets it to evaluation mode (`load=False` when the spec loads them itself);
- makes the loss and the batches the landscape and sharpness analyses need (`batch_size`, default 32);
- picks the **examples** to explain (`examples`, default 8), spread evenly, or taken from each group in turn when there are groups;
- picks the **background** the SHAP analyses compare with (`background`, default 16, or a zero-dimensional tensor holding the count) from the other examples, or uses the batch given as `background=tensor` (`background=None` for none);
- reads the **layers** as the model's main blocks, its direct children that have weights, at most eight (`layers=[...]` names them, and one name may be given alone, `layers="enc1"`);
- takes the last convolution with more than one output channel for Grad-CAM;
- writes what it chose, in words, into `Context.about`.

What a factory cannot know is given by name:

| Argument | What it enables |
|---|---|
| `groups=tensor`, `group_names=[...]` | Probes and the embedding picture: one integer for each example (a class, a kind of image). For classification the labels are the groups |
| `extra={"group_names": [...]}` in a `Context` written by hand | The names of the groups in the embedding picture's legend, in the order of their integers. Without it the legend uses `extra["class_names"]`, which the factories fill from `group_names`; a spec whose `forward` scores something other than its groups gives both |
| `corrupt=function` | Activation and attribution patching: `corrupt(examples)` returns the examples damaged in the way patching should undo |
| `contrast=(a, b)` | Steering: two group values; the direction goes from the second towards the first |
| `call=lambda model, batch: model(**batch)` | Calls the model as training does when collecting activations or judging interventions; defaults to `model(batch)` after the analysis's usual tuple/list input selection |
| any field of `Context` | Replaces the factory's choice: `metric=...`, `cam_layer=...`, `render=...`, `encode=...` |

Layer names may end in `:KEY` to select an entry of a module's mapping output: `layers=["1:sentence_embedding"]` reads `sentence_embedding` from module `1`. Results retain the full name. Without a key, representation extraction reports the available mapping keys; a missing key or a non-mapping output with `:KEY` is an error.

A name that is not a field of `Context` is refused, so a misspelt one does not pass silently. So is a name in `layers` or `cam_layer` that is not among the model's `named_modules()`: a layer's name is looked up without its `:KEY` suffix, and `cam_layer` may also be a module, or `None` for no Grad-CAM. The example for the nuclei U-Net is twenty lines of its own: [examples/nuclei_unet/analysis_spec.py](../examples/nuclei_unet/analysis_spec.py). A model that fits no factory, such as the VAE of [examples/mnist_vae/analysis_spec.py](../examples/mnist_vae/analysis_spec.py), builds its `Context` directly; both are the same standard.

### How segmentation is judged against the masks

A spec may give `metric(output)` or `metric(output, batch)`, returning one value per example or a scalar. Each analysis reads the callable's signature once: a second positional argument (including `*args`) receives the batch; an unreadable signature keeps the output-only form. Lambdas, callable objects and `functools.partial` work too. Errors inside the metric are not used to guess its signature.

Ablation and sparse-autoencoder measurements pass the loader batch that produced the output, moved to the analysis device. Timeline uses the same bounded loader batches at every checkpoint, or `(ctx.inputs, ctx.targets)` when there is no loader. Patching and steering pass `(inputs, targets)`, with `ctx.targets` cut to the same examples and moved to the device; missing targets are `None`. Clean, corrupted and patched outputs are all judged against the clean examples' targets. Steering uses the evaluated examples' targets at every strength, rather than the positive or negative group's targets. A custom spec must keep `ctx.targets` aligned with its clean examples.

The segmentation factory retains the example masks and judges interventions by per-image Dice: predicted probabilities above 0.5 against true masks above 0.5, with Dice 1 when both are empty. Higher Dice is better; a negative ablation change means Dice fell, while importance is ranked by the absolute change. Without targets it preserves the former fallback, the mean foreground probability (the share predicted as foreground). A custom `metric=` still wins; describe it with `judged_by=` or `about={"interventions are judged by": "..."}`. A thresholded mask has no gradient, so where an analysis needs one (attribution patching) the same formula is applied to the probabilities instead (soft Dice).

Two equal circles one radius apart have the same area, but their Dice is 0.39. An intervention that shifts a nucleus without changing its area now registers an effect.

## What the spec chose is stored with every result

```
the spec says:
  task                         segmentation
  weights                      checkpoint step-000000272.pt (step 272)
  data                         137 examples in batches of 16
  loss                         segmentation_loss
  examples                     8 examples, taken from each group in turn
  background                   12 other examples, spread evenly
  attribution explains         the mean foreground score of each image
  interventions are judged by  the Dice of each image's predicted mask against its true mask (higher is better); without targets, the share predicted as foreground (mean foreground probability)
  layers                       enc1, enc2, enc3, bottleneck, dec3, dec2, dec1
  probes tell apart            fluorescence, stained
  patching undoes              inverted_contrast of the examples
  steering direction           from fluorescence towards stained
```

`tt analyze --check` prints it, and each result's record holds it under `params.spec` (`tt analyses RUN NAME --json`). A result then says what it measured without the spec file to hand. A `Context` written by hand can fill in `about` itself; left empty, nothing is stored. Old results load and display their original share wording and values unchanged; they are not Dice results and must not be compared as the same measure. No schema change is needed: the description remains in `params.spec`. Timeline re-evaluates every checkpoint with one current spec and the same batches; it never overlays old stored share results with new Dice results. It flags mixed target availability, because batches with and without masks would combine Dice and the foreground-share fallback.

## Which analyses a spec provides for

`tt analyze RUN --check` builds the spec, which loads its model and data, and analyses nothing. `--json` gives the answer as `{"about": ..., "analyses": {name: [what is missing]}}`. Each analysis needs these fields of the `Context`:

| Analyses | Need |
|---|---|
| `sharpness`, `landscape_1d`, `landscape_2d` | `loss_fn`, `loader` |
| `interpolation`, `trajectory` | the same, and 2 or 3 checkpoints still in the run |
| `attribution` | `forward`, and `inputs` shaped (N, C, H, W) or (N, H, W) |
| `gradient_shap`, `kernel_shap`, `deep_shap` | `forward`, `inputs` of the same shapes, `background` (and Captum for `deep_shap`) |
| `token_attribution` | `forward`, `embedding_layer`, `token_ids` |
| `representation`, `cka`, `top_examples`, `dead_units` | `loader`, `layers` |
| `probe` | `labelled_loader`, `layers` |
| `embedding` | `layers`, and `labelled_loader` or `loader` |
| `unit_attribution` | `layers`, `inputs` |
| `feature_visualization` | `layers`, and floating point `inputs` shaped (N, 1 or 3, H, W) |
| `ablation`, `sparse_autoencoder` | `layers`, `loader`, and `metric` or `loss_fn` |
| `activation_patching`, `attribution_patching` | `layers`, `clean_inputs`, `corrupted_inputs`, and a number to judge by |
| `steering` | `layers`, `inputs`, `positive_inputs`, `negative_inputs`, and a number to judge by |
| `timeline` | a checkpoint, `loader` or `inputs`, and a number to judge by |
| `ssl` | `encode`, and `extra["pairs"]` |
| `latent` | `posterior`, `loader` |
| `m_phate` | activations recorded during training, or 3 checkpoints with `inputs` and `layers` |

"A number to judge by" is `metric`, or `forward` with `targets`, or `loss_fn`. When it is `loss_fn` and the loss needs targets, patching takes them from `targets`, or from `intervention_targets` where `targets` is left empty so that attribution is not handed classes to explain; the ready-made specs fill it in. The table is `NEEDS` in `analysis/runner.py`, and a test runs every analysis against five specs, one of them for a table, to check that what the table calls ready runs and what it calls lacking is skipped. The shape of `inputs` is part of what a spec provides: for a table, `--check` lists attribution, the SHAP analyses and feature visualisation as lacking `inputs shaped (N, C, H, W) or (N, H, W) (the spec's are (N, 14))`, where it used to call them ready and each was then skipped. Those analyses draw their result on the input image and have no form for a table yet. An analysis can still be skipped for what the data turns out to be: a metric with no gradient, a layer with no active unit.

## Conventions every spec follows

- `loss_fn(model, batch)` takes a batch that is already on the device and returns one number, the mean over the batch.
- `loader` yields batches on the CPU, in the shape the training loop uses, including any `collections.abc.Mapping` (such as a tokenizer's `BatchEncoding`). Moving or cutting a mapping returns a plain dictionary. A list of batches is a loader.
- Give `call(model, batch)` when the model needs a different calling convention, for example `call=lambda model, batch: model(**batch)` for keyword arguments, as the Transformers library's models use. It receives device-ready inputs after the analysis's existing tuple/list handling and returns the model output. Without it, the existing `model(batch)` behaviour is preserved. It does not change the spec's `loss_fn`, `forward` or `encode`.
- `metric(output)` or `metric(output, batch)` returns one value for each example, or one number. Loader batches keep their structure; context examples use `(inputs, targets)`, including `None` targets.
- Analyses never leave a model changed: weights, `requires_grad` flags and train or eval mode are restored. A state in `trajectory` may be the model's own `state_dict()`: it is copied before other weights are written into the model. In the loss-landscape analyses, a module's extra state (what its `get_extra_state` returns), tensor or not, is copied as well and given back through `set_extra_state`: interpolation keeps `state_a`'s at every point, and trajectory PCA uses the final checkpoint's.
