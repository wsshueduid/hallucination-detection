# IC

[IC implementation](https://github.com/nickjiang2378/vlm-hallucinations) in the upstream algorithms and LLaVA utilities.

Project all 576 image states from each of the 33 returned tensors with the output head. Keep the top 50 token probabilities with ties and renormalize. Take the maximum probability across patches, layers and candidate subwords, then negate it for risk. No extra RMSNorm is applied.

The historical LLaVA run tokenizes the lowercased matched surface with the LLaVA tokenizer and removes its BOS token. The first candidate ID can differ from the generated ID (49 of 8,454 mentions). This intentional compatibility choice applies only to this LLaVA table. Reusing it with tokenizers that handle initial spaces differently can alter the baseline substantially.

The settings in `config.yaml` document the fixed LLaVA-1.5-7B implementation in `run.py` and the shared replay code. The method has no trainable neural probe. The shared runner calls the scorer on the same COCO first mentions as ONP. It reports the [five main metrics](../../README.md#results-for-the-fixed-protocol) and resamples test images 2,000 times.

```bash
python -m experiments.main.run --method IC --mode scores --output outputs/IC/archive
python -m experiments.main.run --method IC --mode fit --cache cache --output outputs/IC/rescore
```

See the root guide for archive preparation and image replay.
