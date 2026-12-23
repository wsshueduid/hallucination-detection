# Object category control

This baseline estimates how much the identity of a named object alone can
predict hallucination. Each training image contributes its first mention
of each COCO category. The score for a category is the number of hallucinated
training mentions divided by its total training mentions, with no smoothing.
The category comes from the generated name and the shared synonym mapping.
The lookup uses no test labels, images, token positions or model features.

The reference training split covers 79 categories. A category absent from
training (`hair drier` in the reference test set) receives the overall
training rate of 2,214 / 8,496. All mentions of a category receive the same
score, so both within-category AUROCs are 50% by construction.

Run from the repository root using the CPU evaluation dependencies.

```bash
python -m experiments.main.run --method ObjectCategory --mode scores --output outputs/ObjectCategory/archive
python -m experiments.main.run --method ObjectCategory --mode fit --output outputs/ObjectCategory/refit
python -m experiments.main.run --method ObjectCategory --mode predict --output outputs/ObjectCategory/frozen
```

`scores` reads archived test scores. `fit` and `replay` both estimate one
table from training labels and save it under `checkpoints/ObjectCategory/`
in the output directory. `predict` reads the bundled reference table by
default. To use a refitted table instead, add
`--checkpoints outputs/ObjectCategory/refit/checkpoints`.
The runner includes this method in `all` and `standard`. The `fixed` group
excludes methods that require training labels. The settings in `config.yaml`
describe the implementation in `run.py`.
