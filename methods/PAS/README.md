# Prelim Attention Score

[PAS](https://github.com/lanl/PAS). See the [original license](../../datasets/COCO/LICENSE.PAS).

At the query predicting the first subtoken, sum the attention on preceding answer tokens, then average over heads at layer 0. Exclude all prompt tokens. Causal attention masks future tokens. Larger attention on the generated prefix means higher risk.

The settings in `config.yaml` document the fixed LLaVA-1.5-7B implementation in `run.py` and the shared replay code. The method has no trainable neural probe. The shared runner calls the scorer on the same COCO first mentions as ONP. It reports the [five main metrics](../../README.md#results-for-the-fixed-protocol) and resamples test images 2,000 times.

```bash
python -m experiments.main.run --method PAS --mode scores --output outputs/PAS/archive
python -m experiments.main.run --method PAS --mode fit --cache cache --output outputs/PAS/rescore
```

See the root guide for archive preparation and image replay.
