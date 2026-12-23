# COCO first mentions

The reference run uses the LLaVA-1.5-7B descriptions generated for this project. The input images come from COCO val2014. The training and test IDs refer to the **detectors**.

| Split | Images | Images with a mention | First mentions | Hallucinated | Multi-token names |
|---|---:|---:|---:|---:|---:|
| Train | 2,500 | 2,490 | 8,496 | 2,214 | 4,125 |
| Test | 2,498 | 2,486 | 8,454 | 2,175 | 4,144 |

The fixed lists in `splits/train.json` and `splits/test.json` preserve the original split order. We removed IDs 2299 and 3553 from the original 2,500-image test split because the JAMES J-List uses those images. All methods use the remaining 2,498 test images. The manifests include all 22 images with no matched names. The bootstrap includes the 12 such images in the test split. See the [evaluation protocol](../../README.md#results-for-the-fixed-protocol) for how the splits were used.

## Files

- `splits/images.csv` lists the 4,998 JPEG paths and SHA-256 digests in the original **generation order**. Its `fold` column gives the original training fold (0 to 4) or −1 for test. Use the per-method configuration for any method-specific cross-validation.
- `reference/prompt.json` holds the exact prompt and input token IDs, including 576 image positions.
- `reference/captions.json.gz` contains the prefix, prompt and generated answer tokens for every active image. Answer tokens exclude the input prefix and final EOS. The descriptions come from the model. No original JPEGs, human reference captions, model weights or NLTK resources are bundled.
- `reference/mentions.csv` stores the first occurrence of each canonical category per image. The `word` field follows the lowercased surface form. `position` starts at 1 in the generated answer. The slice in Python is `tokens[position-1 : position-1+n_tokens]`. Its first ID equals `token_id`. `hallucinated=1` denotes absence of that category from the annotation union.
- `row_id` follows the original all-mention enumeration. Repeats leave holes, as do the removed images (3553 occupied rows 1281–1288 and 2299 occupied 27218–27223). IDs only join rows for an identical generation. If generated text changes, compare captions by image ID first and align mentions by image ID, category, and token span before comparing scores.

## Prepare local files

Run commands from the repository root. The examples use a POSIX shell. Set `COCO` to a local directory containing the files below and `VLM` to the local Hugging Face checkpoint directory for `llava-hf/llava-1.5-7b-hf`.

```text
$COCO/
├── val2014/
│   ├── COCO_val2014_000000000042.jpg
│   └── ...
├── annotations_trainval2014.zip
└── annotations_trainval2017.zip
```

Use [COCO downloads](https://cocodataset.org/#download) for [val2014 images](https://images.cocodataset.org/zips/val2014.zip), [2014 annotations](https://images.cocodataset.org/annotations/annotations_trainval2014.zip) and [2017 annotations](https://images.cocodataset.org/annotations/annotations_trainval2017.zip). Extract the images. The annotation reader accepts the original ZIPs or extracted files in `$COCO/annotations/`. For an extracted setup, provide `captions_val2014.json`, `instances_train2017.json` and `instances_val2017.json`.

Only the 4,998 JPEGs in the manifest are required for replay. If you only want to check the shipped mentions, the CPU tests require no downloads.

```bash
python -m unittest tests.test_dataset_coco
python -m datasets.COCO.prepare --data-root "$COCO" --images-only
```

## Rebuild the mention table from archived token IDs

For annotation reconstruction use `nltk==3.9.1`, `ijson==3.5.1` and `tokenizers==0.22.2`. Install the NLTK data once or point `NLTK_DATA` to a populated local directory.

```bash
export NLTK_DATA="$PWD/data/nltk"
python -m nltk.downloader -d "$NLTK_DATA" punkt_tab averaged_perceptron_tagger_eng wordnet
python -m datasets.COCO.prepare --model-path "$VLM" --data-root "$COCO" \
    --output outputs/rebuilt/mentions.csv --check-reference
```

We apply the PAS CHAIR synonym list, word lemmatization and compound rules to reference and generated text. Image-level presence is the union of the COCO 2017 train and validation instance categories and those found in COCO 2014 validation reference captions, joined by image ID. Using only the 2014 instances or only the validation subset of the 2017 instances changes the labels. We identify mentions without image labels, align ordered surface forms against the original SentencePiece tokens, then label the first mention of each category. Alignment errors stop the run. The extractor neither silently discards failed spans nor substitutes the first occurrence of a token ID.

The reference tokenizer file `tokenizer.json` has SHA-256 `30e1294abd835edfebb24618fce6f47c21ffb2b2802520d150bdee0b808b47cb`. The expected byte digest for the rebuilt `mentions.csv` is `536c7c5794e684b73ca6e4805428e3c7edb8d78ccc52ac951176bfe81a6ca125` (UTF-8, LF).

## Regenerate captions

```bash
python -m common.generation --model-path "$VLM" --data-root "$COCO" \
    --device cuda:0 --output outputs/fresh/captions.json.gz
python -m datasets.COCO.prepare --model-path "$VLM" --data-root "$COCO" \
    --captions outputs/fresh/captions.json.gz --output outputs/fresh/mentions.csv
```

The original run used a single image per call, torchvision RGB decoding, FP16, greedy decoding and at most 512 new tokens. The user prompt was “Please describe this image in detail.” Transformers 4.57.1 selected the slow `CLIPImageProcessor` and the fast `LlamaTokenizerFast`. Setting `use_fast=False` on the combined processor can also switch the text tokenizer and change the prompt prefix.

The generator verifies the input prefix before decoding. It saves a checkpoint every 25 images next to the output. Rerun the same command to resume an interrupted job. Choose a fresh destination when changing settings or devices. Keep the newly generated captions and the corresponding rebuilt table together throughout extraction and scoring.

## Attribution

The synonym list and compound handling in `chair_synonyms.txt` and `annotations.py` are adapted from [PAS](https://github.com/lanl/PAS), `src/pas/evaluate/chair.py`, which in turn credits [SPIN](https://github.com/YUECHE77/SPIN/blob/34c0565c9bda5ee46a39c9be90e584605e22c72c/chair.py). PAS copyright and terms are in [LICENSE.PAS](LICENSE.PAS). This package evaluates individual mentions. CHAIR caption-level metrics are outside this protocol.
