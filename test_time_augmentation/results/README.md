# Results

Every result compares test-time augmentation (TTA) with the baseline (the unchanged pipeline) on the same test images. Δ = TTA minus baseline, in percentage points: above 0 means better than the baseline. Error bars: 95 % bootstrap confidence interval of the mean change; if it does not cross 0, the change is unlikely to be due to chance.

| File | Shows | How to read |
|---|---|---|
| `table1_results.md` | DSC, NSD and their change for each setting, with a paired t-test | p < 0.05: the change is unlikely to be due to chance |
| `fig1_setting_change.png` | Mean change in DSC and NSD of each setting, with its paired t-test | Bar above 0: better; error bar crossing 0 or p ≥ 0.05: no clear change |
| `fig2_copy_change_ci.png` | Mean DSC change of each copy segmented alone | Dot left of 0: that copy alone is worse than the baseline |
| `fig3_setting_dsc.png` | Mean DSC of the baseline and each setting | Dot above the dashed line: better than the baseline |
| `fig4_per_image_dsc.png` | DSC of each test image, baseline (x) against a setting (y) | Point above the diagonal: that image improved |
| `fig5_examples_<dataset>.png` | Images with the largest gain, the median change and the largest loss | Green: ground truth, red: baseline, blue: TTA |
| `fig6_copy_dsc.png` | Mean DSC of each copy alone and of each setting | Bar below the dashed line of its colour: worse than the baseline of that dataset |
| `fig7_copy_change.png` | Mean DSC change of each copy alone, by transformation type and value, with its paired t-test | Green: better, red: worse than the baseline; stars: the change is unlikely to be due to chance (* p < 0.05, ** p < 0.01, *** p < 0.001) |
| `fig8_setting_comparison.png` | Every aggregation, with and without flip v and hv, and the oracle | Hatched bar lower than plain: adding flip v and hv hurts; oracle: upper bound, not a method |
| `table1_results.csv`, `copies.csv`, `setting_comparison.csv` | All numbers behind the table and the figures | |
