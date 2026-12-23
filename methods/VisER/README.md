# VisER

[VisER](https://github.com/AfsanehEB/VisER), COCO LLaVA-1.5-7B implementation. The calibration sample is drawn with Python Random(0) from the ordered detector training image IDs. Average mass over first mentions in these images, round to one decimal, and use 1 if the rounded value is nonpositive. Calibration is repeated for each new caption or feature set.

Compute the similarity of the final prompt position to the first-token prediction query at hidden-state index 31. Scale by the sigmoid of target probability mass over the image divided by τ. Combine this score with the ratio of probability-weighted visual similarity to the sum of visual and top-10 prefix similarities. The mixture weights are 0.4 and 0.6. Negate the resulting score for hallucination ranking.

The settings in `config.yaml` document the fixed LLaVA-1.5-7B implementation in `run.py` and the shared replay code. The method has no trainable neural probe. The shared runner calls the scorer on the same COCO first mentions as ONP. It reports the [five main metrics](../../README.md#results-for-the-fixed-protocol) and resamples test images 2,000 times.

```bash
python -m experiments.main.run --method VisER --mode scores --output outputs/VisER/archive
python -m experiments.main.run --method VisER --mode fit --cache cache --output outputs/VisER/rescore
```

See the root guide for archive preparation and image replay.
