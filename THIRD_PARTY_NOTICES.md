# Sources and notices

The project-specific code, generated reference outputs, and separate feature bundles are being prepared for review. The new code has no project-wide license assigned yet. The original notices for adapted material remain in place.

- [PAS](https://github.com/lanl/PAS) provided the CHAIR vocabulary and matching rules adapted in [datasets/COCO](datasets/COCO). See [the original PAS copyright notice and BSD terms](datasets/COCO/LICENSE.PAS) and the [SPIN source credited by PAS](https://github.com/YUECHE77/SPIN/blob/34c0565c9bda5ee46a39c9be90e584605e22c72c/chair.py).
- The [COCO images and annotation archives](https://cocodataset.org/#download) must be obtained separately. The reproduction package contains the selected image IDs and their hashes, the model's generated token sequences, first-mention annotations, and numerical reference outputs. It omits source JPEGs and human-written captions.
- The [LLaVA-1.5-7B checkpoint](https://huggingface.co/llava-hf/llava-1.5-7b-hf) and tokenizer files are supplied by the user. Check the model card and the applicable upstream terms.
- [JAMES](methods/JAMES/README.md) uses the authors' external Python package and released J-List. Follow the linked upstream code, weight and notice files. This repository contains the adapter and the classifier fitting code for our common protocol.
- [PAS](methods/PAS/README.md), [SVAR](methods/SVAR/README.md), [T-VHD](methods/T-VHD/README.md), [IC](methods/IC/README.md), [GLSim](methods/GLSim/README.md), [VisER](methods/VisER/README.md), [HaloProbe](methods/HaloProbe/README.md) and [VIB-Probe](methods/VIB-Probe/README.md) are project implementations or adaptations. The method notes link their sources and document the evaluation choices.

Please check the terms for source models, data, third-party implementations and derived artifacts before redistributing any of the optional bundles.
