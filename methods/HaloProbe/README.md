# HaloProbe

This project implements the two-estimator detector from [Zohrabi et al., HaloProbe, ICML 2026](https://proceedings.mlr.press/v306/zohrabi26a.html). We use the LLaVA feature layout from Table 6 and the shared COCO first-mention protocol. The implementation is a local adaptation. It covers detection only.

## Inputs and training

For each object name, read the query predicting its first token and the next query after that token. For each of the 32 layers and 32 heads, select the 20 largest attention weights on 576 image patches. Record the mean weight and the entropy in nats after normalizing over the selected patches. A zero-mass set contributes zero entropy.

The cached `halo` matrix contains 4,099 float32 columns in this order.

1. Current-step means, next-step means, current-step entropies and next-step entropies, each with 1,024 layer-major entries.
2. Entropy, maximum logit and maximum probability from the top 100 logits at the first query. Probabilities are normalized within the top 100.

`model.py` appends the first-mention flag, clipped mention count scaled to [0, 1], and one-based position divided by 512. First mentions give constants 1 and 0 for the first two of these fields. The evidence network uses the exact scaled position. The 20-token bins are used only for sampling and for determining training support. The 4,102 → 128 → 1 detector uses ReLU. The linear prior uses the last two columns. Together they have 525,316 trainable parameters.

Within each training bin containing both classes, oversample the smaller class with replacement. The reference has nine such bins and 13,342 balanced draws per epoch. Standardize the continuous statistics on the unreplicated training support. Fit the prior using all 8,496 training rows with their natural frequencies. Initialize its bias from the training correctness rate. Both estimators optimize binary cross-entropy with Adam for 10 epochs at batch size 128, learning rate 0.001 and weight decay 0.001. Sum their correctness logits, then negate the sum for hallucination ranking.

## Reproduce

```bash
python -m experiments.main.run --mode fit --method HaloProbe --cache cache --device cuda --output outputs
```

The COCO test reference across seeds 42, 1042 and 2042 is **90.95% AUROC**, **73.95% average precision**, and **83.41% position-matched AUROC**. Within-category AUROC is **90.19%** with equal weight per pair and **87.88%** with equal weight per eligible category. Each seed produces a data-only checkpoint and a training log, including hashes of the balanced and natural permutations. Use `predict(frame, features, out, device, seeds)` in `run.py` with this method's checkpoint directory to rescore frozen models.

The [configuration](config.yaml) records the feature layout and defaults. The training code reads the hidden width, bin width, learning rate, weight decay, batch size and epochs. The cache defines the feature dimensions. The shared runner supplies seeds.
