# Token position control

This project’s positional control.

Use the one-based position of the first token of the object name within the answer. Later mentions have higher risk. Same-position pairs tie, so position-matched AUROC is exactly 50% when at least one eligible pair exists.

The settings in `config.yaml` document the fixed LLaVA-1.5-7B implementation in `run.py` and the shared replay code. The method has no trainable neural probe. The shared runner calls the scorer on the same COCO first mentions as ONP. It reports the [five main metrics](../../README.md#results-for-the-fixed-protocol) and resamples test images 2,000 times.

```bash
python -m experiments.main.run --method TokenPosition --mode scores --output outputs/TokenPosition/archive
python -m experiments.main.run --method TokenPosition --mode fit --cache cache --output outputs/TokenPosition/rescore
```

See the root guide for archive preparation and image replay.
