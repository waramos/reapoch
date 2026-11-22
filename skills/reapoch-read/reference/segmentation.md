# Image segmentation: reading a run and its analyses

Read this before you say what a segmentation model does wrong or what to change.

## Before the analyses

- **How large is the validation set?** With a hundred or two images, two single runs can differ by 0.01 in Dice from the seed alone. Ask for seeds before you call a smaller difference real.
- **Which Dice is it?** A Dice averaged over images counts a small image like a large one, and an image with an empty mask scores 0 or 1. A Dice of thresholded masks and the soft Dice in the loss are different numbers. Say which the script logs.
- **How much of an image is object?** When the object is a small share of the pixels, a low loss can mean "mostly background, mostly right". Look at Dice, not at the loss or at pixel accuracy.
- **Do the images come in kinds?** Stains, microscopes, magnifications, scanners. A mean over the validation set hides a kind the model fails on. If the script logs one number, the first thing to ask for is the metric for each kind.

## What each analysis can show

| Analysis | It measures | What it supports | What it does not |
|---|---|---|---|
| `activation_patching` | The metric on changed inputs, and how much of the loss each layer's clean activations give back | Which change of the input the model cannot stand, and how early in the network the damage is done | That real images of that kind fail. The changed input is made up: confirm on real ones. In a U-Net, restoring the first encoder block or the last decoder block restores everything through the skip connection, so "the largest recovery was 100%" says nothing: read the row of each layer |
| `probe` | Whether a linear read-out of a layer tells the kinds of image apart | That the model represents the kind at that layer | That it treats the kinds differently. A perfect probe on an early layer is normal: the kinds differ in plain brightness |
| `attribution` (saliency, integrated gradients, Grad-CAM) | Which pixels move the score | Attention on object borders is expected. Attention on the image border, a scale bar or the background is a shortcut | A number. Look at the images in the dashboard before you cite one |
| `ablation` | The change in the metric when units are zeroed | That a few units carry the result, or none does | Much, when the change is within what a rerun gives |
| `dead_units` | Units that never fire on the examples | Wasted width in a layer; many dead units after a high learning rate | That the model is too large |
| `steering` | The metric as a direction between two groups of images is added to a layer | That the layer encodes the difference between the groups | What to change |
| `sharpness`, `landscape_1d` | Curvature of the loss around the checkpoint | A comparison between two checkpoints of the same model | Anything about one run alone, or across model sizes |
| `cka`, `representation` | How alike layers are, and the rank of their activations | Layers that repeat each other. `collapsed: null` with `collapse_reason: insufficient_samples` means the sample cannot support a verdict; otherwise `collapsed` means a layer uses far fewer directions than it has channels: spare width, when ablating its units also changes little | Accuracy, or a fault |
| `top_examples`, `unit_attribution` | The inputs that drive single units hardest, and the pixels that drive them | What a unit you already care about responds to | Anything about the model as a whole. Start from another analysis |
| `timeline` | The same measurements at earlier checkpoints | When a behaviour appeared | Anything, with the three checkpoints kept by default |
| `gradient_shap`, `kernel_shap`, `deep_shap` | How far an image's score is from the mean score of a background of images, shared out over its pixels | The same reading as `attribution`, against typical images in place of a black one | Anything, when `completeness_delta` is large against the gap between `score` and `background_score`: the values then do not add up to what they explain. For `gradient_shap`, rerun with more `samples`: a delta that stays means the model has a jump (a hard threshold on its input). For `deep_shap` in a U-Net, expect a large delta (max pooling). For `kernel_shap` the delta is zero by construction: check that `samples` is well above the number of grid regions |
| `m_phate` | Where each hidden unit sits among the others, at points in training | Layers whose units spread out over training are learning different things; units that stay in one clump are redundant | A number, or a comparison between two runs: the two pictures do not share axes. It needs activations recorded during training, or many checkpoints |

Every record holds its configured limits in `params` (such as `max_batches`, `max_samples`, `max_units`); seek actual usage in the result data or `summary` where available. Most analyses use a few batches.

## From a finding to a change

Take the cheapest change that the evidence points at, and predict its result before the run.

| Evidence | Change to try first |
|---|---|
| The validation metric still rises at the last epoch, and the training loss falls | First the metric for each kind of image, if there are kinds. Then a learning-rate schedule (warm-up, then cosine or one-cycle decay), or more epochs. A schedule can lower the loss a great deal and leave a thresholded Dice near 0.9 where it was. More epochs is a change of budget: say so |
| The validation metric jumps between epochs | A lower learning rate, a schedule, or a larger validation batch if batch statistics are used at evaluation |
| The training loss falls and the validation loss rises | Augmentation, weight decay, or stopping earlier. Not more capacity |
| Both losses are high and flat | More capacity, a higher learning rate, or a bug in the data or the loss: check the masks first |
| The metric collapses under a change of the input (contrast inverted, darker, blurred) and real images vary that way | Augmentation that makes the same change during training, or input normalisation for each image |
| One kind of image scores far below the others | Log the metric for each kind; then augmentation towards that kind or sampling it more often |
| Small objects are missed | A loss that weights the object more (Dice or focal beside cross-entropy), or a higher input resolution |
| Many dead units in one layer | A lower learning rate at the start (warm-up) |

## Cautions

- A schedule or warm-up makes the first epochs look worse. Compare at the end and at the best value.
- Augmentation lowers the training metric by design. Judge it on validation.
- A change that helps one kind of image can cost another. Report the metric for each kind when the script logs it.
- Chosen on the validation set often enough, a change stops being evidence. Count the variants you tried and say the number.
- Two runs differ by their seed alone. On one small U-Net the Dice of three seeds spread by 0.2 after the first epoch and by 0.001 at the end: a difference smaller than about three times the spread at that epoch is not a finding. `tt sweep noise` measures it.
- With the spec factory for segmentation, an intervention (ablation, patching, steering) is judged by the share of the image predicted as foreground, not by Dice: it says that the prediction changed, not that it got worse. `params.spec` of the result says which it was.
