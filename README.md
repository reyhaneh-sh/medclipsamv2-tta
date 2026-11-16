# Test-Time Augmentation for MedCLIP-SAMv2

This repository adds test-time augmentation (TTA) to the zero-shot segmentation pipeline of
[MedCLIP-SAMv2](https://github.com/HealthX-Lab/MedCLIP-SAMv2) (commit `07047e3`, MIT license). Each test image is
transformed into multiple augmented copies, the unchanged pipeline segments every copy, and the resulting masks are
mapped back to the original image and merged into a single prediction. The method is evaluated on breast tumor
ultrasound and brain tumor MRI.

For details on the base pipeline, see [README_MedCLIP-SAMv2_original.md](README_MedCLIP-SAMv2_original.md).

## Installation

```bash
git clone <repository-url>
cd medclipsamv2-tta
conda env create -f medclipsamv2_tta_env.yml
conda activate medclipsamv2_tta
cd segment-anything && pip install -e . && cd ..
```

## Model files and data

Download the following files and place them at the given paths:

- SAM ViT-H checkpoint ([download](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)):
  `segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth`
- Fine-tuned BiomedCLIP ([download](https://drive.google.com/file/d/1jjnZabUlc9_gpcP0d2nz_GNS-EGX0lq5/view?usp=sharing)):
  `saliency_maps/model/pytorch_model.bin`
- Datasets ([download](https://drive.google.com/file/d/1uYtyg3rClE-XXPNuEz7s6gYq2p48Z08p/view?usp=sharing)):
  `data/breast_tumors/` and `data/brain_tumors/`. The pipeline reads the `test_images/` and `test_masks/` folders of
  each dataset. For the full list of datasets and their sources, see the original README.

## Usage

Run the original MedCLIP-SAMv2 zero-shot pipeline (saliency maps, post-processing, SAM, evaluation) from the
repository root:

```bash
bash zeroshot_scripts/zeroshot_breast_tumors.sh data/breast_tumors
bash zeroshot_scripts/zeroshot_brain_tumors.sh data/brain_tumors
```

## License and citation

MIT, see [LICENSE](LICENSE). If you use this code, please cite MedCLIP-SAMv2:

```bibtex
@article{koleilat2024medclipsamv2,
  title={MedCLIP-SAMv2: Towards Universal Text-Driven Medical Image Segmentation},
  author={Koleilat, Taha and Asgariandehkordi, Hojat and Rivaz, Hassan and Xiao, Yiming},
  journal={arXiv preprint arXiv:2409.19483},
  year={2024}
}
```
