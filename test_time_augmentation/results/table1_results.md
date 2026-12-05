# Results: test-time augmentation (majority vote) vs. the baseline

| Dataset                     | Setting                     | Copies | DSC (%) | ΔDSC  | p (paired t-test) | NSD (%) | ΔNSD  |
|-----------------------------|-----------------------------|--------|---------|-------|-------------------|---------|-------|
| Breast tumours (ultrasound) | Paper                       | 1      | 78.42   | —     | —                 | 82.69   | —     |
| Breast tumours (ultrasound) | Baseline                    | 1      | 83.15   | —     | —                 | 87.65   | —     |
| Breast tumours (ultrasound) | TTA low magnitudes          | 13     | 83.11   | -0.04 | 1.000             | 87.30   | -0.35 |
| Breast tumours (ultrasound) | TTA high magnitudes         | 13     | 82.23   | -0.92 | 1.000             | 86.36   | -1.30 |
| Breast tumours (ultrasound) | TTA low and high magnitudes | 24     | 82.83   | -0.32 | 1.000             | 86.99   | -0.66 |
| Brain tumours (MRI)         | Paper                       | 1      | 77.12   | —     | —                 | 83.18   | —     |
| Brain tumours (MRI)         | Baseline                    | 1      | 74.90   | —     | —                 | 80.54   | —     |
| Brain tumours (MRI)         | TTA low magnitudes          | 13     | 75.49   | +0.59 | 0.208             | 81.11   | +0.58 |
| Brain tumours (MRI)         | TTA high magnitudes         | 13     | 75.89   | +0.99 | 0.187             | 81.60   | +1.06 |
| Brain tumours (MRI)         | TTA low and high magnitudes | 24     | 75.92   | +1.02 | 0.121             | 81.60   | +1.06 |

How to read:
- DSC, NSD: mean over the test images, in %; higher is better.
- Paper: the values reported in arXiv:2409.19483v3, Table 1. Baseline: the same pipeline, run here.
- ΔDSC, ΔNSD: mean change per image vs. the baseline, in percentage points; positive = better.
- p: paired t-test of the per-image DSC vs. the baseline, Holm-adjusted over the three settings; p < 0.05 means the change is unlikely to be due to chance.
