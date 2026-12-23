# VIB-Probe

This project adapts [Zhang et al., VIB-Probe, ACL 2026](https://aclanthology.org/2026.acl-long.1078/) to detection at the first mention of each object category per COCO image. See Section 3.2 and Appendix B of the paper. This implementation evaluates detection on the project's fixed captions, without generation-time mitigation.

## Input and objective

Take the input to each attention output projection (`o_proj`) after the last token of an object name has been read. Concatenating the 32 layers gives 32 × 4,096 = 131,072 values. Store these activations in float16, flatten in layer order, and use float32 in the probe.

The encoder uses linear layers of widths 1,024, 512 and 256 with LayerNorm and GELU, followed by two 256-unit residual blocks. A posterior layer predicts the mean and log variance of a diagonal Gaussian. During training, use a reparameterized sample for binary classification. During inference, classify the posterior mean. Higher logits indicate hallucinations.

Train with natural permutations for 10 epochs using AdamW, learning rate 0.00002, weight decay 0.01 and batch size 128. The CUDA implementation uses the fused optimizer. The KL divergence to a standard Gaussian is summed across latent dimensions and averaged over the batch. Its coefficient increases linearly from zero at the first optimizer step to 0.0003 at the last of 670 steps on the reference split. The final epoch supplies the checkpoint.

## Reproduce

```bash
python -m experiments.main.run --mode fit --method VIB-Probe --cache cache --device cuda --output outputs
```

The COCO test reference across seeds 42, 1042 and 2042 is **92.18% AUROC**, **77.13% average precision**, and **85.87% position-matched AUROC**. Within-category AUROC is **91.41%** with equal weight per pair and **89.79%** with equal weight per eligible category. The classifier has 135,275,521 parameters. Allow about 516 MiB per checkpoint, plus the feature cache, training copy, gradients and optimizer state. Training stores the 8,496-row matrix on the selected device. Test features are streamed in batches of 128. The reference package excludes these large checkpoints. Training writes one NPZ per seed and a JSON training log. The `predict` entry point accepts the directory of fitted checkpoints.

The [configuration](config.yaml) describes the architecture and default seeds. The optimizer hyperparameters, KL coefficient, batch size and epochs are read at import. The shared runner supplies the seeds.
