# T-VHD

Project adaptation of [He et al., Cracking the Code of Hallucination in LVLMs with Vision-aware Head Divergence](https://aclanthology.org/2025.acl-long.175/) (ACL 2025), equations 4 and 5.

Replay the caption with the image and once more with only the 576 visual tokens removed. At the query predicting the first subtoken, read the input to each attention output projection. For each layer compute the Euclidean norm of each head’s difference, sum the largest four, then sum over layers. Higher risk corresponds to a smaller change.

The settings in `config.yaml` document the fixed LLaVA-1.5-7B implementation in `run.py` and the shared replay code. The method has no trainable neural probe. The shared runner calls the scorer on the same COCO first mentions as ONP. It reports the [five main metrics](../../README.md#results-for-the-fixed-protocol) and resamples test images 2,000 times.

```bash
python -m experiments.main.run --method T-VHD --mode scores --output outputs/T-VHD/archive
python -m experiments.main.run --method T-VHD --mode fit --cache cache --output outputs/T-VHD/rescore
```

See the root guide for archive preparation and image replay.
