# GLSim

[GLSim](https://github.com/deeplearning-wisc/glsim), LLaVA and evaluation routines.

Use the prompt’s final state at hidden-state index 31 and the first-token prediction query at index 32 for global cosine similarity. For local similarity, use the query at index 31 and the 32 image patches at index 32 with the largest probability of the first target token. Risk is the negative of 0.6 times global similarity plus 0.4 times local similarity.

The settings in `config.yaml` document the fixed LLaVA-1.5-7B implementation in `run.py` and the shared replay code. The method has no trainable neural probe. The shared runner calls the scorer on the same COCO first mentions as ONP. It reports the [five main metrics](../../README.md#results-for-the-fixed-protocol) and resamples test images 2,000 times.

```bash
python -m experiments.main.run --method GLSim --mode scores --output outputs/GLSim/archive
python -m experiments.main.run --method GLSim --mode fit --cache cache --output outputs/GLSim/rescore
```

See the root guide for archive preparation and image replay.
