# SVAR

[SVAR](https://arxiv.org/abs/2411.16724). The layer range here is specific to the 32-layer LLaVA decoder.

At the query predicting the first token of the name, sum attention over the 576 image patches. Average over heads and sum layers 5 through 18 inclusive. For numerical compatibility the code takes a float32 layer mean and multiplies by 14. Negate the result to rank hallucinations first.

The settings in `config.yaml` document the fixed LLaVA-1.5-7B implementation in `run.py` and the shared replay code. The method has no trainable neural probe. The shared runner calls the scorer on the same COCO first mentions as ONP. It reports the [five main metrics](../../README.md#results-for-the-fixed-protocol) and resamples test images 2,000 times.

```bash
python -m experiments.main.run --method SVAR --mode scores --output outputs/SVAR/archive
python -m experiments.main.run --method SVAR --mode fit --cache cache --output outputs/SVAR/rescore
```

See the root guide for archive preparation and image replay.
