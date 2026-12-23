# JAMES on LLaVA-1.5-7B

[When Text Lies, Patches Don't: Jacobian Lenses for Object Hallucination Detection in Multimodal LLMs](https://github.com/aimagelab/JAMES/tree/a098e5fcea2bc30743f778c2ee3a9ac0f447c0f1) introduces JAMES (Jacobian Mention Scorer). The implementation below evaluates it under the repository's shared COCO protocol.

## What is held fixed

* Keep the [released J-List](https://huggingface.co/aimagelab/JAMES-LLaVA-1.5-7b/tree/a84406d55e49c698bcd9558fdcc6d7ab433db7b0), its vocabulary maps, hidden-state index 14, and 93 principal components. Its 100 COCO image IDs come from the upstream [protocol](https://github.com/aimagelab/JAMES/blob/a098e5fcea2bc30743f778c2ee3a9ac0f447c0f1/james/data/coco_protocol.json) and are recorded in [config.yaml](config.yaml). Seven of these IDs occur in our training split. Exclude IDs 2299 and 3553 from the original test split for **all** methods. No test image is in the J-List pool.
* Use the same greedy descriptions as the other methods, prompted with “Please describe this image in detail.” (512 new tokens maximum). Keep the first mention of each object category per image. The upstream paper used its own descriptions and fitted its classifier on 500 calibration images. Here we refit the classifier and PCA on the 8,496 training mentions from the 2,500-image project split. The 2,498 test images yield 8,454 mentions.
* `extract.py` invokes the official `JamesPipeline.features` with scaled dot-product attention (SDPA) for both passes. The image and prompt supply 162 visual features from 32 layers. The full caption pass gives the 4,096-dimensional state **after reading the first subtoken** of the name. The upstream mention adapter takes the first lowercased word, the actual generated token ID and its zero-based offset. It never sees the hallucination label.
* `train.py` fits PCA once on **all training mentions** before five-fold cross-validation grouped by image. Within each fold, standardize the 93 PCA coordinates and 162 visual features, then fit logistic regression. Select the first value of C attaining the maximum mean validation AUROC and refit on all training rows. The internal selection score includes unsupervised PCA fitted across the training folds. Use the held-out test results to report performance.
* `evaluate.py` returns the archived risk convention `-p_grounded`. Higher values indicate greater hallucination risk. Adding one gives the hallucination probability. The reference results use one classifier and the three numerical libraries specified below.

## Run

Use the repository root as the working directory. Only feature extraction requires the external JAMES package and weights. The [upstream license](https://github.com/aimagelab/JAMES/blob/a098e5fcea2bc30743f778c2ee3a9ac0f447c0f1/LICENSE), [third-party notices](https://github.com/aimagelab/JAMES/blob/a098e5fcea2bc30743f778c2ee3a9ac0f447c0f1/NOTICE), and [checkpoint notice](https://huggingface.co/aimagelab/JAMES-LLaVA-1.5-7b/blob/a84406d55e49c698bcd9558fdcc6d7ab433db7b0/NOTICE) describe those external resources. No third-party weights are bundled here.

Use the separate JAMES environment for extraction. The standard environment uses a different version of Transformers. Run these commands from the repository root with the standard environment active.

```bash
python -m venv .venv-james
export JAMES_PYTHON="$PWD/.venv-james/bin/python"
"$JAMES_PYTHON" -m pip install -r requirements-james.txt
.venv-james/bin/hf download aimagelab/JAMES-LLaVA-1.5-7b \
  --revision a84406d55e49c698bcd9558fdcc6d7ab433db7b0 \
  --include jlist.safetensors jlist_config.json james.safetensors james_config.json vocab_maps.json \
  --local-dir weights/JAMES-LLaVA-1.5-7b
```

Set `VLM` to the local LLaVA model directory and `COCO` to the directory containing `val2014/`. The released detector is loaded as part of the upstream API for the vocabulary and layer metadata. Its classifier never produces our main-table predictions.

```bash
"$JAMES_PYTHON" -m experiments.main.run --method JAMES --mode extract --cache cache \
  --device cuda --model-path "$VLM" --data-root "$COCO" \
  --jlist-path weights/JAMES-LLaVA-1.5-7b

python -m experiments.main.run --method JAMES --mode fit \
  --cache cache --device cpu --output outputs
```

When starting from verified `james_hidden` (float16) and `james_lens` (float64) caches, only the second command is needed. The CPU fit saves `fitted.npz` and `fit.json`. For an independent hardware comparison, use a fresh cache on the second device. Partial extraction blocks are bound to the model files, exact generated tokens, official J-List files, prompt, feature adapter, device and library versions.

## Reference and checks

The archived extraction used PyTorch 2.13.0+cu129 and Transformers 5.9.0. Fitting used NumPy 1.26.4, SciPy 1.17.1 and scikit-learn 1.9.0 with three BLAS threads. The reference run selected C = 0.03. The reproduction repeats the C search.

| First mentions | AUROC (%) | AUPR as average precision (%) | Position-matched AUROC (%) | Within-category AUROC, pair-weighted (%) | Within-category AUROC, macro (%) |
|---|---:|---:|---:|---:|---:|
| COCO test | 92.99 ± 0.29 | 79.95 ± 0.97 | 87.58 ± 0.62 | 91.99 ± 0.48 | 90.06 ± 0.76 |

The ± values are bootstrap standard errors from 2,000 resamples of test images. Run `python -m unittest tests.test_james` for CPU checks of mention alignment, split overlap, cache integrity and classifier serialization.

## Optional independent J-List construction

For a separate study of J-List fitting cost, the upstream CLI accepts a directory of the 100 COCO val2017 files named in `james/data/coco_protocol.json`. Set `COCO2017` to that directory.

```bash
.venv-james/bin/james fit-jlist --model "$VLM" --image_dir "$COCO2017" \
  --n_images 100 --dim_batch 8 --device cuda --out outputs/rebuilt-jlist
```

This step generates object lists and fits a new lens. Keep the files separate. The main-table replay verifies the published checkpoint hashes and uses the original frozen lens.
