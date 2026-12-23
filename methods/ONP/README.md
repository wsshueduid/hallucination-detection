# Object Name Probe (ONP)

ONP uses the hidden states at the text tokens of an object name in the original image-conditioned description. The classifier receives only the 128 PCA coordinates. It requires a supervised fit on labeled training images.

## Reference protocol

- LLaVA-1.5-7B, COCO val2014, first mention per category per image. Keep the complete original caption during replay, including any other mentions.
- For a name that starts at one-based caption position `p` and spans `k` tokens, take `hidden_states[16][0, start+p-1 : start+p-1+k]`. Here `start` is the prompt length including image tokens. Average across the name in float32. The cache stores a 4,096-dimensional vector for each mention.
- Fit randomized PCA with 256 components on the 8,496 training names only. Use random state 0, retain the first 128 components without whitening, and project in two blocks of 64. The archived map retains 83.23% of training variance.
- Standardize with the training mean and population standard deviation. Each training row contributes once. The implementation preserves the summation order by position bin and class for numerical reproducibility.
- Train a 32-unit ReLU perceptron with dropout 0.2. Draw each training row once per epoch in a seeded permutation. Optimize binary cross-entropy against the **correctness** label for 10 epochs using Adam, learning rate and weight decay 0.001, batch size 128. Rank hallucinations by the negative correctness logit.

## Checkpoint compatibility

The first layer has 128 effective input coordinates. The research code initialized a 132-column layer and kept the last 68 columns for the first 64 principal components plus four constant zeros. It initialized the weights on components 65–128 to zero in a separate trainable matrix. This preserves the initialization, optimizer parameter order and two matrix multiplications used in the reported run. A fresh 128-column layer with the same seed can initialize differently.

| Quantity | Count |
|---|---:|
| Effective trainable parameters, 128 → 32 → 1 | 4,161 |
| Stored trainable parameters, including four inactive columns | 4,289 |

PCA and standardization arrays are stored separately from the trainable parameters. The four inactive columns receive no position, confidence, or attention values.

## Reproduce

From the repository root, using the prepared feature cache, run

```bash
python -m experiments.main.run --mode fit --method ONP --cache cache --device cuda --output outputs
```

The reference uses seeds 42, 1042 and 2042. On the 8,454 test names, the mean AUROC is **93.46%**, average precision **81.28%**, and position-matched AUROC **88.30%**. Within-category AUROC is **92.33%** with equal weight per pair and **91.92%** with equal weight per eligible category. Compute each metric per seed, then average across seeds. See the [evaluation protocol](../../README.md#results-for-the-fixed-protocol) for the use of the COCO split during development.

To isolate differences in feature extraction from those in training, the following example reuses the training projection and checkpoints. The cache rows must correspond to the bundled captions.

```python
from pathlib import Path
from common.protocol import rows, read_captions, identity, CAPTIONS, SEEDS
from common.cache import read_cache
from methods.ONP.run import predict

frame = rows()
key = identity(frame, read_captions(CAPTIONS, frame))
x = read_cache("cache", "onp", key, len(frame))
risks = predict(frame, {"onp": x}, Path("methods/ONP/reference"), "cpu", SEEDS)
print(risks.shape)  # (8454, 3)
```

The small regression fixture requires no GPU, external weights, feature bundle or COCO images.

```bash
python -m unittest tests.test_probes -v
```

## Reference files and provenance

- `reference/pca.npz` contains the training mean, components and explained variance ratios.
- `reference/seed*.npz` contains the weights, biases and normalization buffers for each of the three trained classifiers.
- `reference/example.npz` contains features for the first three images with mentions in each split, ordered by the original row IDs. It includes 16 mentions, their projected values, and a 6 × 3 risk matrix for the test mentions only.
- `reference/manifest.json` records the projection and checkpoint hashes, sample order and training settings.

The protocol is documented in `config.yaml`. The implementation reads its PCA fit settings, hidden width, dropout and optimizer hyperparameters. Input layout, pooling, PCA output width and seeds are controlled by the extraction code, this implementation and the shared command line. Run the bundled check with the original settings. Numerical differences between BLAS, CUDA and PyTorch implementations can affect refits, especially PCA, random dropout and floating-point reductions.
