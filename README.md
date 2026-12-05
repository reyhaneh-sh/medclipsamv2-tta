[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/reyhaneh-sh/medclipsamv2-tta/blob/main/MedCLIP-SAMv2_TTA.ipynb)

<div align="center">
  <h1>Test-Time Augmentation for MedCLIP-SAMv2</h1>
  <h3>Does averaging over transformed copies make zero-shot medical image segmentation more accurate?</h3>
</div>

## Overview

[MedCLIP-SAMv2](https://github.com/HealthX-Lab/MedCLIP-SAMv2) segments medical images zero-shot: a text prompt and
BiomedCLIP give a saliency map, the map is turned into a coarse mask, and the box around it prompts SAM. This project
adds **test-time augmentation (TTA)** around that frozen pipeline: each test image is segmented several times, as
differently transformed copies, the masks are mapped back to the original image when needed, and they are combined by
pixel-wise majority voting. We test whether this improves the segmentation, and at what cost, on **breast tumour
ultrasound** and **brain tumour MRI**, with the metrics of the original paper (DSC and NSD).

**Result in short:** the effect of TTA was inconclusive. Mild intensity transformations kept the DSC close to the
baseline, and a few slightly exceeded it, while every spatial transformation lowered the DSC when used alone. Combined
by majority vote, they did not significantly change the average DSC on either dataset, while the run time grows with
the number of copies.

## Method

<br>
<div align="center">
  <img src="assets/Test%20Time%20Augmentation%20on%20MedClip-SAMv2.png" width="65%" alt="TTA around the frozen MedCLIP-SAMv2 model"/>
</div>
<br>

1. **Transform.** Each test image is turned into copies with seven single-parameter transformations: brightness,
   contrast, Gaussian blur, flip, rotation, scale and translation. The unchanged image is always included as one of
   the copies.
2. **Segment.** Every copy goes through the unchanged MedCLIP-SAMv2 pipeline, with the original settings.
3. **Map back.** Masks of copies that moved pixels (flip, rotation, scale, translation) are moved back to the frame of
   the original image with the inverse transformation, using nearest-neighbour sampling so they stay binary.
4. **Aggregate.** Each pixel becomes tumour if more copies mark it as tumour than as background; when equal, it keeps the
   original's value. A copy only votes on the pixels it covers: e.g. the strip that a translation pushed out of the
   frame gets no vote from that copy.

Each transformation is one small module with a fixed interface (`SPATIAL`, `IDENTITY_VALUE`, `forward`, `inverse`),
so a new transformation needs no change to the pipeline. Forward and inverse are checked by unit tests on synthetic
images. Exploratory sweeps on small subsets of the test sets (10 images) showed that only small perturbations keep the
DSC close to the baseline; the complete datasets were run with small, general values, the same for both datasets:

| Type | Low magnitudes | High magnitudes |
|---|---|---|
| Flip | horizontal | horizontal |
| Translation | ±2 % of the image size | ±5 % |
| Rotation | ±5° | ±15° |
| Scale | 0.95, 1.05 | 0.9, 1.1 |
| Contrast (factor) | 0.87, 1.15 | 0.8, 1.25 |
| Brightness (factor) | 0.87, 1.15 | 0.8, 1.25 |
| Gaussian blur | σ = 0.5 | σ = 1.0 |

Three settings are compared with the unchanged pipeline (the **baseline**): **TTA low** (original + 12 copies),
**TTA high** (original + 12 copies) and **TTA low and high** (original + 23 copies).

## 📊 Results

Mean DSC and NSD (%) over the test images (breast: 113 images; brain: 600 images). Change vs. the baseline in
brackets, in percentage points. p: paired t-test of the per-image DSC vs. the baseline, Holm-adjusted over the three
settings of a dataset.

| Dataset | Setting | Copies | DSC (%) | p (DSC) | NSD (%) | Run time |
|:--|:--|:--:|:--:|:--:|:--:|:--:|
| **Breast tumours (US)** | Paper [1] | 1 | 78.42 | | 82.69 | |
| | Baseline (this work) | 1 | 83.15 | | 87.65 | ×1 |
| | TTA low | 13 | 83.11 (−0.04) | 1.00 | 87.30 (−0.35) | ×13 |
| | TTA high | 13 | 82.23 (−0.92) | 1.00 | 86.36 (−1.30) | ×13 |
| | TTA low and high | 24 | 82.83 (−0.32) | 1.00 | 86.99 (−0.66) | ×24 |
| **Brain tumours (MRI)** | Paper [1] | 1 | 77.12 | | 83.18 | |
| | Baseline (this work) | 1 | 74.90 | | 80.54 | ×1 |
| | TTA low | 13 | 75.49 (+0.59) | 0.21 | 81.11 (+0.58) | ×13 |
| | TTA high | 13 | 75.89 (+0.99) | 0.19 | 81.60 (+1.06) | ×13 |
| | TTA low and high | 24 | 75.92 (+1.02) | 0.12 | 81.60 (+1.06) | ×24 |

**Key findings**

- **Intensity transformations.** Used alone, mild brightness, contrast and Gaussian blur changes keep the DSC close to
  the baseline; a few slightly exceed it (breast: brightness and contrast 0.87–0.93, up to +1.3 points; brain:
  Gaussian blur σ 0.5, +0.7 points).
- **Spatial transformations.** Used alone, every flip, rotation, scale and translation lowers the DSC on both datasets,
  by 4 to 35 points.
- **Majority vote.** Combined, the transformations do not significantly change the average DSC: on brain MRI it rises
  by 0.6 to 1.0 points, on breast ultrasound it drops by up to 0.9 points (p ≥ 0.12).
- **Cost.** Every copy needs one full pass of the pipeline, so the run time grows linearly with the number of copies
  (×13 and ×24). Transforming, mapping back and aggregating take less than 1 % of the run time.

<br>
<div align="center">
  <img src="assets/fig1_setting_change.png" width="85%" alt="DSC and NSD change of each setting"/>
  <p><b>Figure 1.</b> Mean change in DSC and NSD of each setting vs. the baseline, with 95 % bootstrap confidence
  intervals and the paired t-test.</p>
  <br>
  <img src="assets/fig4_per_image_dsc.png" width="85%" alt="Per-image DSC, baseline vs. TTA"/>
  <p><b>Figure 2.</b> DSC of each test image, baseline against TTA; points above the diagonal improved.</p>
  <br>
  <img src="assets/fig7_copy_change.png" width="95%" alt="DSC change of each copy alone"/>
  <p><b>Figure 3.</b> Mean DSC change of each transformed copy segmented alone (mapped back, no aggregation); stars mark
  changes significant in the paired t-test.</p>
  <br>
  <img src="assets/fig5_examples_breast_tumors.png" width="75%" alt="Qualitative examples, breast tumours"/>
  <br><br>
  <img src="assets/fig5_examples_brain_tumors.png" width="75%" alt="Qualitative examples, brain tumours"/>
  <p><b>Figure 4.</b> Test images with the largest gain, the median change and the largest loss of TTA low and high
  (top: breast, bottom: brain). Green: ground truth, red: baseline, blue: TTA.</p>
</div>
<br>

All figures and tables, with how to read each: [`test_time_augmentation/results/`](test_time_augmentation/results/).

## Discussion

MedCLIP-SAMv2 is fairly robust to small perturbations: small rotations, translations and intensity changes keep its
DSC close to the baseline, while larger geometric changes and stronger blur lower it. Large spatial transformations
can push image content out of the frame, add black borders, or crop and resample the tumour region. Most single copies
score below the original, and their majority vote stays close to the baseline. A possible next step is to compare
black padding with reflection or replication padding at the image borders.

**Conclusion.** TTA was added to MedCLIP-SAMv2 as a modular framework (seven transformations with their inverse
mappings, pixel-wise majority voting). On these two datasets it did not significantly improve the average
segmentation, while multiplying the run time by the number of copies.

## Getting started

Tested on Ubuntu 22.04 (WSL 2) with an NVIDIA GPU. The environment file pins every package (Python 3.9.12,
PyTorch 2.4.1 and torchvision 0.19.1 for CUDA 12.1):

```bash
git clone https://github.com/reyhaneh-sh/medclipsamv2-tta.git
cd medclipsamv2-tta
conda env create -f medclipsamv2_tta_env.yml
conda activate medclipsamv2_tta
cd segment-anything && pip install -e . && cd ..
```

Download the model files and data and place them at these paths (they are not in the repository):

| File | Path |
|---|---|
| [SAM ViT-H checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) | `segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth` |
| [Fine-tuned BiomedCLIP](https://drive.google.com/file/d/1jjnZabUlc9_gpcP0d2nz_GNS-EGX0lq5/view?usp=sharing) | `saliency_maps/model/pytorch_model.bin` |
| [Datasets](https://drive.google.com/file/d/1uYtyg3rClE-XXPNuEz7s6gYq2p48Z08p/view?usp=sharing) | `data/breast_tumors/`, `data/brain_tumors/` (`test_images/`, `test_masks/`) |

## Usage

All commands run from the repository root. The baseline (the original zero-shot pipeline):

```bash
bash zeroshot_scripts/zeroshot_breast_tumors.sh data/breast_tumors
```

TTA with any set of copies, written as `<type>=<value>[,<value>...]`, aggregated by majority vote:

```bash
bash test_time_augmentation/zeroshot_tta_breast_tumors.sh data/breast_tumors majority_vote my_setting flip=h rotation=-5,5
```

Results go to `runs/<dataset>/`; a run never overwrites earlier results. The transformation types and their values:
[test_time_augmentation/transformations/README.md](test_time_augmentation/transformations/README.md).

<details>
<summary><b>Reproduce all experiments, the results table and the figures</b></summary>

For each dataset: the original and the flip, every other copy, the three settings, the scores of each image. Only the
TTA script segments the original, and it needs at least one transformation, so the first run segments the original and
the horizontal flip together; each other copy is then segmented alone, and the three settings only aggregate copies
already segmented:

```bash
D=breast_tumors   # then brain_tumors
bash test_time_augmentation/zeroshot_tta_$D.sh data/$D majority_vote original_and_flip flip=h
for COPY in "translation -0.02" "translation 0.02" "rotation -5" "rotation 5" "scale 0.95" "scale 1.05" \
            "contrast 0.87" "contrast 1.15" "brightness 0.87" "brightness 1.15" "gaussian_blur 0.5" \
            "translation -0.05" "translation 0.05" "rotation -15" "rotation 15" "scale 0.9" "scale 1.1" \
            "contrast 0.8" "contrast 1.25" "brightness 0.8" "brightness 1.25" "gaussian_blur 1.0"; do
    bash test_time_augmentation/zeroshot_transformed_$D.sh data/$D $COPY
done
LOW="flip=h translation=-0.02,0.02 rotation=-5,5 scale=0.95,1.05 contrast=0.87,1.15 brightness=0.87,1.15 gaussian_blur=0.5"
HIGH="flip=h rotation=-15,15 translation=-0.05,0.05 scale=0.9,1.1 contrast=0.8,1.25 brightness=0.8,1.25 gaussian_blur=1.0"
ALL="flip=h translation=-0.02,0.02,-0.05,0.05 rotation=-5,5,-15,15 scale=0.95,1.05,0.9,1.1 contrast=0.87,1.15,0.8,1.25 brightness=0.87,1.15,0.8,1.25 gaussian_blur=0.5,1.0"
bash test_time_augmentation/aggregate_and_evaluate.sh data/$D majority_vote original_flip_h_low_magnitudes $LOW
bash test_time_augmentation/aggregate_and_evaluate.sh data/$D majority_vote original_flip_h_high_magnitudes $HIGH
bash test_time_augmentation/aggregate_and_evaluate.sh data/$D majority_vote original_flip_h_low_and_high_magnitudes $ALL
bash test_time_augmentation/save_image_scores.sh data/$D
```

Then the results table and the figures of both datasets:

```bash
python test_time_augmentation/summarise_results.py
```

The saliency step uses the original settings (including `--seed 12`); results can differ slightly between GPU models.

</details>

<details>
<summary><b>Changes to the original code</b></summary>

| Part | Change |
|---|---|
| `test_time_augmentation/` | New: transformation types, map back, majority vote, run scripts, unit tests, results summary |
| `checks/` | New: reproducibility checks, see [checks/README.md](checks/README.md) |
| `evaluation/eval.py` | New optional argument `--save_csv <file>` that saves the DSC and NSD of each image; the scores are unchanged |
| `medclipsamv2_tta_env.yml` | New: the exact conda environment used for all runs |
| `README.md` | This file; the original README is kept as [README_MedCLIP-SAMv2_original.md](README_MedCLIP-SAMv2_original.md) |

The saliency, post-processing and SAM steps and their settings are unchanged.

Unit tests (synthetic images, no data, model or GPU):

```bash
python3 -m unittest discover -s test_time_augmentation -v
```

</details>

## Acknowledgements

Claude (Anthropic) was used as an assistant for polishing the wording of the documentation and for routine code such as
file handling, folder structure and command-line arguments.

## License

MIT, see [LICENSE](LICENSE). Based on [MedCLIP-SAMv2](https://github.com/HealthX-Lab/MedCLIP-SAMv2) (commit
`07047e3`, MIT license).

## Citation

[1] If you use this code, please cite MedCLIP-SAMv2:

```bibtex
@article{koleilat2024medclipsamv2,
  title={MedCLIP-SAMv2: Towards Universal Text-Driven Medical Image Segmentation},
  author={Koleilat, Taha and Asgariandehkordi, Hojat and Rivaz, Hassan and Xiao, Yiming},
  journal={arXiv preprint arXiv:2409.19483},
  year={2024}
}
```
