"""Summarise the test-time augmentation results of both datasets in one results table and figures.

Every result is compared with the baseline (the copy "original": the unchanged pipeline) on the same test images.
Reads, for each dataset, the per-image scores (scores/), the copies of each aggregation (timing/) and the masks of
runs/<dataset>/, and the test images and ground truth masks of data/<dataset>/.

Writes to test_time_augmentation/results/, next to this file:
  README.md                     what each file shows and how to read it
  table1_results.md, .csv       paper, baseline and each TTA setting: DSC, NSD, change vs. the baseline, paired t-test
  copies.csv                    each transformed copy alone vs. the baseline: DSC, NSD, change with its confidence
                                interval, paired t-test
  setting_comparison.csv        every aggregation of figure 8 vs. the baseline: DSC, NSD, change with its confidence
                                interval, paired t-test
  fig1_setting_change.png       DSC and NSD change of each setting
  fig2_copy_change_ci.png       DSC change of each copy alone, with confidence intervals
  fig3_setting_dsc.png          mean DSC of the baseline and each setting
  fig4_per_image_dsc.png        per-image DSC, baseline against each setting
  fig5_examples_<dataset>.png   images with the largest gain, the median change and the largest loss
  fig6_copy_dsc.png             DSC of each copy alone and of each setting
  fig7_copy_change.png          DSC change of each copy alone, sorted by transformation type and value
  fig8_setting_comparison.png   every aggregation: each setting with and without flip v and hv, and the oracle

Run from the repo root, after the runs of both datasets:
    `python test_time_augmentation/summarise_results.py`
Other folders can be given with --runs, --data and --output.
"""
import argparse
import re
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)

OUTPUT_FOLDER = Path(__file__).parent / "results"  # test_time_augmentation/results/, next to this file
DATASETS = {"breast_tumors": "Breast tumours (ultrasound)", "brain_tumors": "Brain tumours (MRI)"}
# Mean DSC and NSD (%) of MedCLIP-SAMv2 in Table 1 of arXiv:2409.19483v3
PAPER = {"breast_tumors": (78.42, 82.69), "brain_tumors": (77.12, 83.18)}
# The TTA settings of the results table, and their labels
SETTINGS = {
    "original_flip_h_low_magnitudes": "TTA low magnitudes",
    "original_flip_h_high_magnitudes": "TTA high magnitudes",
    "original_flip_h_low_and_high_magnitudes": "TTA low and high magnitudes",
}
# Every aggregation of figure 8, in this order: each setting with and without flip v and hv, and the oracle (the 5
# copies that scored best alone on the test set: an upper bound, not a method)
COMPARED_AGGREGATIONS = {
    "original_flip_h_low_magnitudes": "low",
    "original_flip_h_v_hv_low_magnitudes": "low + flip v, hv",
    "original_flip_h_high_magnitudes": "high",
    "original_flip_h_v_hv_high_magnitudes": "high + flip v, hv",
    "original_flip_h_low_and_high_magnitudes": "low and high",
    "original_flip_h_v_hv_low_and_high_magnitudes": "low and high + flip v, hv",
    "original_top5_oracle": "top 5 copies (oracle)",
}
EXAMPLES_SETTING = "original_flip_h_low_and_high_magnitudes"  # the setting of figure 5
TYPE_LABELS = {"translation": "Translation", "rotation": "Rotation", "scale": "Scale", "flip": "Flip",
               "contrast": "Contrast", "brightness": "Brightness", "gaussian_blur": "Gaussian blur"}
METRICS = ("DSC", "NSD")
TUMOUR_THRESHOLD = 200  # a mask pixel is tumour above this value, as in evaluation/eval.py
BOOTSTRAP_RESAMPLES = 10000
DATASET_COLORS = {"breast_tumors": "#D6539A", "brain_tumors": "#3A6FB8"}  # pink, blue
COLORS = {"low": "#4C72B0", "high": "#DD8452", "all": "#55A868", "other": "#8C8C8C", "baseline": "#333333"}
CHANGE_COLORS = {"better": "#2E8B57", "worse": "#C0392B", "equal": "#8C8C8C"}  # green, red, grey


def parse_arguments():
    """Return the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"),
                        help="folder holding the <dataset>/ run folders of both datasets (default: runs)")
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="folder holding <dataset>/test_images and <dataset>/test_masks (default: data)")
    parser.add_argument("--output", type=Path, default=OUTPUT_FOLDER,
                        help=f"folder for the table and figures (default: {OUTPUT_FOLDER})")
    return parser.parse_args()


# ---------------------------------------------------------------- reading
def read_scores(run):
    """Return the per-image scores (%) of every copy and aggregation: {name: DataFrame indexed by image}."""
    scores = {}
    for kind in ("copies", "aggregated_masks"):
        for path in sorted((run / "scores" / kind).glob("*.csv")):
            scores[path.stem] = pd.read_csv(path).set_index("Name")[list(METRICS)] * 100
    return scores


def read_timing(run):
    """Return all timing rows of a run folder as one DataFrame."""
    return pd.concat([pd.read_csv(path) for path in sorted((run / "timing").glob("*/*.csv"))], ignore_index=True)


def parse_copy(name):
    """Return the type and value of a copy name, e.g. rotation_neg15 -> ("rotation", -15.0), flip_h -> ("flip", "h")."""
    match = re.fullmatch(r"(.+)_(neg)?([0-9.]+)", name)
    if match is None:
        return "flip", name.split("_")[1]
    return match.group(1), -float(match.group(3)) if match.group(2) else float(match.group(3))


def read_mask(path, shape):
    """Return a mask resized to the shape with nearest neighbour, as evaluation/eval.py does."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask


# ---------------------------------------------------------------- statistics
def compare(result, baseline, rng):
    """Return the paired comparison of a result with the baseline, per metric, on the images both have."""
    common = baseline.index.intersection(result.index)
    row = {"images": len(common)}
    for metric in METRICS:
        difference = (result.loc[common, metric] - baseline.loc[common, metric]).to_numpy()
        means = difference[rng.integers(0, len(difference), (BOOTSTRAP_RESAMPLES, len(difference)))].mean(axis=1)
        row[f"mean_{metric}"] = result.loc[common, metric].mean()
        row[f"diff_{metric}"] = difference.mean()
        row[f"ci_low_{metric}"], row[f"ci_high_{metric}"] = np.percentile(means, [2.5, 97.5])
        row[f"p_ttest_{metric}"] = (stats.ttest_rel(result.loc[common, metric], baseline.loc[common, metric]).pvalue
                                    if np.any(difference) else 1.0)
    return row


def holm(p_values):
    """Return the Holm-adjusted p-values, in the order given."""
    p_values = np.asarray(p_values, float)
    adjusted = np.empty_like(p_values)
    running_max = 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        running_max = max(running_max, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(running_max, 1.0)
    return adjusted


# ---------------------------------------------------------------- table
def format_p(p):
    """Return a p-value as text."""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def stars(p):
    """Return the significance stars of a p-value: * < 0.05, ** < 0.01, *** < 0.001."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def write_results_table(main, path):
    """Write the results table: the paper, the baseline and each setting, per dataset, with padded columns."""
    rows = [["Dataset", "Setting", "Copies", "DSC (%)", "ΔDSC", "p (paired t-test)", "NSD (%)", "ΔNSD"]]
    for dataset, label in DATASETS.items():
        rows.append([label, "Paper", "1", f"{PAPER[dataset][0]:.2f}", "—", "—", f"{PAPER[dataset][1]:.2f}", "—"])
        for row in main[main["dataset"] == dataset].itertuples():
            baseline = row.setting == "original"
            rows.append([label, "Baseline" if baseline else SETTINGS[row.setting], str(row.copies),
                         f"{row.mean_DSC:.2f}", "—" if baseline else f"{row.diff_DSC:+.2f}",
                         "—" if baseline else format_p(row.p_ttest_holm_DSC),
                         f"{row.mean_NSD:.2f}", "—" if baseline else f"{row.diff_NSD:+.2f}"])

    # Pad every column to its widest cell, so the table also reads well as plain text
    widths = [max(len(row[c]) for row in rows) for c in range(len(rows[0]))]
    lines = ["| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)) + " |" for row in rows]
    lines.insert(1, "|" + "|".join("-" * (width + 2) for width in widths) + "|")
    path.write_text(
        "# Results: test-time augmentation (majority vote) vs. the baseline\n\n" + "\n".join(lines) + "\n\n"
        "How to read:\n"
        "- DSC, NSD: mean over the test images, in %; higher is better.\n"
        "- Paper: the values reported in arXiv:2409.19483v3, Table 1. Baseline: the same pipeline, run here.\n"
        "- ΔDSC, ΔNSD: mean change per image vs. the baseline, in percentage points; positive = better.\n"
        "- p: paired t-test of the per-image DSC vs. the baseline, Holm-adjusted over the three settings; p < 0.05 means "
        "the change is unlikely to be due to chance.\n", encoding="utf-8")


def write_results_index(path):
    """Write the index of the output folder: what each file shows and how to read it."""
    path.write_text(
        "# Results\n\n"
        "Every result compares test-time augmentation (TTA) with the baseline (the unchanged pipeline) on the same test "
        "images. Δ = TTA minus baseline, in percentage points: above 0 means better than the baseline. Error bars: 95 % "
        "bootstrap confidence interval of the mean change; if it does not cross 0, the change is unlikely to be due to "
        "chance.\n\n"
        "| File | Shows | How to read |\n"
        "|---|---|---|\n"
        "| `table1_results.md` | DSC, NSD and their change for each setting, with a paired t-test | p < 0.05: the "
        "change is unlikely to be due to chance |\n"
        "| `fig1_setting_change.png` | Mean change in DSC and NSD of each setting, with its paired t-test | Bar above "
        "0: better; error bar crossing 0 or p ≥ 0.05: no clear change |\n"
        "| `fig2_copy_change_ci.png` | Mean DSC change of each copy segmented alone | Dot left of 0: that copy alone is "
        "worse than the baseline |\n"
        "| `fig3_setting_dsc.png` | Mean DSC of the baseline and each setting | Dot above the dashed line: better than "
        "the baseline |\n"
        "| `fig4_per_image_dsc.png` | DSC of each test image, baseline (x) against a setting (y) | Point above the "
        "diagonal: that image improved |\n"
        "| `fig5_examples_<dataset>.png` | Images with the largest gain, the median change and the largest loss | "
        "Green: ground truth, red: baseline, blue: TTA |\n"
        "| `fig6_copy_dsc.png` | Mean DSC of each copy alone and of each setting | Bar below the dashed line of its "
        "colour: worse than the baseline of that dataset |\n"
        "| `fig7_copy_change.png` | Mean DSC change of each copy alone, by transformation type and value, with its "
        "paired t-test | Green: better, red: worse than the baseline; stars: the change is unlikely to be due to chance "
        "(* p < 0.05, ** p < 0.01, *** p < 0.001) |\n"
        "| `fig8_setting_comparison.png` | Every aggregation, with and without flip v and hv, and the oracle | Hatched "
        "bar lower than plain: adding flip v and hv hurts; oracle: upper bound, not a method |\n"
        "| `table1_results.csv`, `copies.csv`, `setting_comparison.csv` | All numbers behind the table and the figures "
        "| |\n", encoding="utf-8")


# ---------------------------------------------------------------- figures
def setting_color(setting):
    """Return the colour of a setting: low, high, low and high, or other."""
    if "_low_and_high_" in setting:
        return COLORS["all"]
    for key in ("low", "high"):
        if f"_{key}_" in setting:
            return COLORS[key]
    return COLORS["other"]


def save(figure, path):
    """Save a figure and say so."""
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"  wrote {path}")


def plot_setting_change(main, path):
    """Figure 1: mean DSC and NSD change of each setting, per dataset, with 95 % confidence intervals."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for axis, (dataset, label) in zip(axes, DATASETS.items()):
        rows = main[(main["dataset"] == dataset) & (main["setting"] != "original")]
        x = np.arange(len(METRICS))
        width = 0.8 / len(rows)
        for i, row in enumerate(rows.itertuples()):
            values = [getattr(row, f"diff_{m}") for m in METRICS]
            errors = [[values[j] - getattr(row, f"ci_low_{m}") for j, m in enumerate(METRICS)],
                      [getattr(row, f"ci_high_{m}") - values[j] for j, m in enumerate(METRICS)]]
            bars = axis.bar(x + (i - (len(rows) - 1) / 2) * width, values, width, yerr=errors, capsize=3,
                            color=setting_color(row.setting), label=SETTINGS[row.setting])
            p_values = [getattr(row, f"p_ttest_holm_{m}") for m in METRICS]
            axis.bar_label(bars, labels=[f"{v:+.2f}\np={format_p(p)}" for v, p in zip(values, p_values)], padding=3,
                           fontsize=7)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, [f"{m} change" for m in METRICS])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Mean change vs. baseline (percentage points)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=len(labels))
    figure.suptitle("Test-time augmentation vs. baseline (95 % bootstrap CI; p: paired t-test, Holm-adjusted)")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    save(figure, path)


def plot_copy_change_ci(copies, path):
    """Figure 2: mean DSC change of each copy alone, per dataset, with 95 % confidence intervals."""
    order = copies[copies["dataset"] == list(DATASETS)[0]].sort_values(["type_order", "value_order"])["copy"].tolist()
    figure, axes = plt.subplots(1, 2, figsize=(11, 10), sharey=True)
    for axis, (dataset, label) in zip(axes, DATASETS.items()):
        rows = copies[copies["dataset"] == dataset].set_index("copy").loc[order]
        for i, row in enumerate(rows.itertuples()):
            axis.errorbar(row.diff_DSC, i, xerr=[[row.diff_DSC - row.ci_low_DSC], [row.ci_high_DSC - row.diff_DSC]],
                          fmt="o", color=COLORS.get(row.magnitude, COLORS["other"]), capsize=2)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(label)
        axis.set_xlabel("Mean DSC change vs. baseline (percentage points)")
        axis.grid(axis="x", alpha=0.3)
        types = rows["type"].to_numpy()
        for boundary in np.flatnonzero(types[1:] != types[:-1]):
            axis.axhline(boundary + 0.5, color="grey", linewidth=0.5, linestyle=":")
    axes[0].set_yticks(np.arange(len(order)), order, fontsize=8)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[key], label=text)
               for key, text in (("low", "in TTA low"), ("high", "in TTA high"), ("all", "in every setting"),
                                 ("other", "in no setting"))]
    figure.legend(handles=handles, frameon=False, fontsize=9, loc="lower center", ncol=len(handles))
    figure.suptitle("Each transformed copy alone (mapped back, no aggregation) vs. baseline, 95 % bootstrap CI")
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save(figure, path)


def short_label(setting):
    """Return the short, two-line label of the baseline or a setting, e.g. "TTA\nlow and high"."""
    return "Baseline" if setting == "original" else SETTINGS[setting].replace(" magnitudes", "").replace("TTA ", "TTA\n")


def plot_setting_dsc(main, path):
    """Figure 3: mean DSC of the baseline and each setting, per dataset."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, (dataset, label) in zip(axes, DATASETS.items()):
        rows = main[main["dataset"] == dataset].reset_index(drop=True)
        for i, row in enumerate(rows.itertuples()):
            color = COLORS["baseline"] if row.setting == "original" else setting_color(row.setting)
            axis.errorbar(i, row.mean_DSC, yerr=[[row.diff_DSC - row.ci_low_DSC], [row.ci_high_DSC - row.diff_DSC]],
                          fmt="o", color=color, capsize=4, markersize=8)
            axis.annotate(f"{row.mean_DSC:.2f}", (i, row.mean_DSC), textcoords="offset points", xytext=(10, -3),
                          fontsize=8)
        axis.axhline(rows.loc[0, "mean_DSC"], color=COLORS["baseline"], linewidth=0.8, linestyle="--")
        axis.set_xticks(range(len(rows)), [f"{short_label(s)}\n{c} cop{'y' if c == 1 else 'ies'}"
                                           for s, c in zip(rows["setting"], rows["copies"])], fontsize=8)
        axis.set_xlim(-0.5, len(rows) - 0.5)
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Mean DSC (%)  (bar: 95 % CI of the change)")
    figure.suptitle("Mean DSC of the baseline and each setting (dashed: baseline)")
    figure.tight_layout()
    save(figure, path)


def plot_per_image_dsc(scores_per_dataset, path):
    """Figure 4: per-image DSC of the baseline (x) against each setting (y)."""
    figure, axes = plt.subplots(len(DATASETS), len(SETTINGS), figsize=(12, 8), sharex=True, sharey=True)
    for r, (dataset, label) in enumerate(DATASETS.items()):
        baseline = scores_per_dataset[dataset]["original"]["DSC"]
        for c, (setting, setting_label) in enumerate(SETTINGS.items()):
            axis = axes[r, c]
            result = scores_per_dataset[dataset][setting]["DSC"].loc[baseline.index]
            difference = result - baseline
            axis.scatter(baseline, result, s=8, alpha=0.5, color=setting_color(setting))
            axis.plot([0, 100], [0, 100], color="black", linewidth=0.8)
            axis.set_title(f"{label}\n{setting_label}: {int((difference > 0).sum())} better, "
                           f"{int((difference < 0).sum())} worse", fontsize=9)
            axis.grid(alpha=0.3)
            if r == len(DATASETS) - 1:
                axis.set_xlabel("DSC baseline (%)")
            if c == 0:
                axis.set_ylabel("DSC with TTA (%)")
    figure.suptitle("Per-image DSC: points above the line improved with test-time augmentation")
    figure.tight_layout()
    save(figure, path)


def draw_overlay(axis, image, masks_and_colors, title):
    """Draw the test image with the outline of each mask."""
    axis.imshow(image, cmap="gray")
    for mask, color in masks_and_colors:
        axis.contour(mask > TUMOUR_THRESHOLD, levels=[0.5], colors=[color], linewidths=1.2)
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def plot_examples(dataset, run, data, scores, setting, path):
    """Figure 5: images with the largest DSC gain, the median change and the largest loss."""
    baseline = scores["original"]["DSC"]
    difference = (scores[setting]["DSC"].loc[baseline.index] - baseline).sort_values()
    picks = {"Largest gain": difference.index[-1], "Median change": difference.index[len(difference) // 2],
             "Largest loss": difference.index[0]}
    figure, axes = plt.subplots(len(picks), 3, figsize=(9, 3 * len(picks)))
    for r, (title, name) in enumerate(picks.items()):
        image = cv2.imread(str(data / dataset / "test_images" / name), cv2.IMREAD_GRAYSCALE)
        truth = read_mask(data / dataset / "test_masks" / name, image.shape)
        predicted = read_mask(run / "sam_masks" / "original" / name, image.shape)
        aggregated = read_mask(run / "aggregated_masks" / setting / name, image.shape)
        draw_overlay(axes[r, 0], image, [(truth, "lime")], f"{title}: {name}\nground truth")
        draw_overlay(axes[r, 1], image, [(truth, "lime"), (predicted, "red")], f"baseline  DSC {baseline[name]:.1f}")
        draw_overlay(axes[r, 2], image, [(truth, "lime"), (aggregated, "deepskyblue")],
                     f"{SETTINGS[setting]}  DSC {scores[setting]['DSC'][name]:.1f}  ({difference[name]:+.1f})")
    figure.suptitle(f"{DATASETS[dataset]}: green = ground truth, red = baseline, blue = test-time augmentation")
    figure.tight_layout()
    save(figure, path)


def plot_copy_dsc(copies, main, path):
    """Figure 6: mean DSC of each copy alone and of each setting, both datasets, with the baseline as dashed lines."""
    order = copies[copies["dataset"] == list(DATASETS)[0]].sort_values(["type_order", "value_order"])["copy"].tolist()
    copies_per_setting = main[main["dataset"] == list(DATASETS)[0]].set_index("setting").loc[list(SETTINGS), "copies"]
    setting_names = [f"{SETTINGS[s].replace(' magnitudes', '')} ({n})" for s, n in copies_per_setting.items()]
    figure, axis = plt.subplots(figsize=(15, 5.2))
    x = np.append(np.arange(len(order)), len(order) + 0.6 + np.arange(len(SETTINGS)))  # gap before the settings
    width = 0.4
    for i, (dataset, label) in enumerate(DATASETS.items()):
        rows = copies[copies["dataset"] == dataset].set_index("copy").loc[order]
        settings = main[main["dataset"] == dataset].set_index("setting").loc[list(SETTINGS), "mean_DSC"]
        baseline = main[(main["dataset"] == dataset) & (main["setting"] == "original")]["mean_DSC"].iloc[0]
        axis.bar(x + (i - 0.5) * width, np.append(rows["mean_DSC"].to_numpy(), settings.to_numpy()), width * 0.92,
                 color=DATASET_COLORS[dataset], label=label)
        axis.axhline(baseline, color=DATASET_COLORS[dataset], linestyle="--", linewidth=1.5,
                     label=f"{label}: baseline ({baseline:.2f})")
    types = copies[copies["dataset"] == list(DATASETS)[0]].set_index("copy").loc[order, "type"].to_numpy()
    for boundary in np.flatnonzero(types[1:] != types[:-1]):
        axis.axvline(boundary + 0.5, color="grey", linewidth=0.5, linestyle=":")
    axis.axvline(len(order) - 0.2, color="black", linewidth=1)  # copies | settings
    axis.set_xticks(x, order + setting_names, rotation=60, ha="right", fontsize=8)
    for tick in axis.get_xticklabels()[len(order):]:
        tick.set_fontweight("bold")
    axis.set_xlim(-0.6, x[-1] + 0.6)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Mean DSC (%)")
    axis.grid(axis="y", alpha=0.3)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    axis.set_title("Mean DSC of each transformed copy alone and of each majority-vote setting (bold, number of copies)")
    figure.tight_layout()
    save(figure, path)


def plot_copy_change(copies, path):
    """Figure 7: mean DSC change of each copy alone, per dataset, sorted by transformation type and value."""
    order = copies[copies["dataset"] == list(DATASETS)[0]].sort_values(["type_order", "value_order"])["copy"].tolist()
    types = copies[copies["dataset"] == list(DATASETS)[0]].set_index("copy").loc[order, "type"].to_numpy()
    x = np.arange(len(order))
    figure, axes = plt.subplots(len(DATASETS), 1, figsize=(15, 8), sharex=True)
    for axis, (dataset, label) in zip(axes, DATASETS.items()):
        rows = copies[copies["dataset"] == dataset].set_index("copy").loc[order]
        changes = rows["diff_DSC"].to_numpy()
        colors = [CHANGE_COLORS["better"] if change > 0 else CHANGE_COLORS["worse"] if change < 0
                  else CHANGE_COLORS["equal"] for change in changes]
        bars = axis.bar(x, changes, 0.8, color=colors)
        axis.bar_label(bars, labels=[f"{c:+.1f}{stars(p)}" for c, p in zip(changes, rows["p_ttest_holm_DSC"])],
                       padding=2, fontsize=6)
        axis.axhline(0, color="black", linewidth=0.8)
        for boundary in np.flatnonzero(types[1:] != types[:-1]):
            axis.axvline(boundary + 0.5, color="grey", linewidth=0.5, linestyle=":")
        axis.set_title(label)
        axis.set_ylabel("Mean DSC change vs.\nbaseline (percentage points)")
        axis.grid(axis="y", alpha=0.3)
        axis.set_axisbelow(True)
    axes[-1].set_xticks(x, order, rotation=60, ha="right", fontsize=8)
    axes[-1].set_xlim(-0.6, len(order) - 0.4)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CHANGE_COLORS[key], label=text)
               for key, text in (("better", "better than the baseline"), ("worse", "worse than the baseline"))]
    figure.legend(handles=handles, frameon=False, fontsize=9, loc="lower center", ncol=len(handles))
    figure.suptitle("Mean DSC change of each transformed copy alone (mapped back, no aggregation) vs. baseline\n"
                    "paired t-test, Holm-adjusted: * p < 0.05, ** p < 0.01, *** p < 0.001")
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save(figure, path)


def plot_setting_comparison(comparison, path):
    """Figure 8: mean DSC change of every aggregation, per dataset, with 95 % confidence intervals."""
    figure, axes = plt.subplots(len(DATASETS), 1, figsize=(11, 8))
    for axis, (dataset, label) in zip(axes, DATASETS.items()):
        rows = comparison[comparison["dataset"] == dataset].reset_index(drop=True)
        for i, row in enumerate(rows.itertuples()):
            hatch = "xx" if "oracle" in row.setting else "//" if "_v_hv_" in row.setting else None
            axis.bar(i, row.diff_DSC, 0.7, yerr=[[row.diff_DSC - row.ci_low_DSC], [row.ci_high_DSC - row.diff_DSC]],
                     capsize=3, color=setting_color(row.setting), hatch=hatch, edgecolor="black", linewidth=0.5)
            axis.annotate(f"{row.diff_DSC:+.2f}", (i, row.diff_DSC), textcoords="offset points",
                          xytext=(14, 3 if row.diff_DSC >= 0 else -10), fontsize=8)
        axis.axhline(0, color="black", linewidth=0.8)
        names = [r.label.replace(" + ", "\n+ ").replace(" (", "\n(") for r in rows.itertuples()]
        axis.set_xticks(range(len(rows)), [f"{n}\n{c} copies" for n, c in zip(names, rows["copies"])], fontsize=8)
        axis.set_xlim(-0.6, len(rows) - 0.4)
        axis.set_title(label)
        axis.set_ylabel("Mean DSC change vs.\nbaseline (percentage points)")
        axis.grid(axis="y", alpha=0.3)
        axis.set_axisbelow(True)
    figure.suptitle("Majority-vote aggregations vs. baseline (paired, 95 % bootstrap CI)\nhatched: with flip v and hv; "
                    "crossed: oracle = the 5 copies that scored best alone on the test set (upper bound, not a method)",
                    fontsize=10)
    figure.tight_layout()
    save(figure, path)


# ---------------------------------------------------------------- main
def main():
    arguments = parse_arguments()
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    comparison_rng = np.random.default_rng(1)  # own stream, so the other results keep their bootstrap draws

    main_rows, copy_rows, comparison_rows, scores_per_dataset = [], [], [], {}
    for dataset in DATASETS:
        run = arguments.runs / dataset
        print(f"{dataset}: reading the scores and aggregations of {run}")
        scores = read_scores(run)
        timing = read_timing(run)
        scores_per_dataset[dataset] = scores
        baseline = scores["original"]
        images = len(baseline)

        # Copies of each aggregation, as recorded by its aggregation step
        aggregation_rows = timing[timing["step"] == "aggregation"].set_index("name")
        set_copies = {name: aggregation_rows.loc[name, "copies"].split() for name in aggregation_rows.index}
        magnitude_of = {copy: key for setting, copies in set_copies.items() if setting in SETTINGS
                        for key in ("low", "high") if f"_{key}_" in setting and "_and_" not in setting
                        for copy in copies if copy not in ("original", "flip_h")}
        magnitude_of.update({copy: "all" for copy in set.intersection(*(set(set_copies[s]) for s in SETTINGS))
                             if copy != "original"})

        # Results table: baseline and each setting
        print(f"{dataset}: comparing the baseline and {len(SETTINGS)} settings ({images} test images)")
        dataset_rows = [{"dataset": dataset, "setting": "original", "copies": 1, **compare(baseline, baseline, rng)}]
        for setting in SETTINGS:
            dataset_rows.append({"dataset": dataset, "setting": setting, "copies": len(set_copies[setting]),
                                 **compare(scores[setting], baseline, rng)})
        for metric in METRICS:
            adjusted = holm([row[f"p_ttest_{metric}"] for row in dataset_rows[1:]])
            dataset_rows[0][f"p_ttest_holm_{metric}"] = np.nan
            for row, p in zip(dataset_rows[1:], adjusted):
                row[f"p_ttest_holm_{metric}"] = p
        main_rows += dataset_rows

        # Every aggregation of figure 8 that the run folder has: the settings as in the results table
        main_by_setting = {row["setting"]: row for row in dataset_rows}
        for setting, setting_label in COMPARED_AGGREGATIONS.items():
            if setting in main_by_setting:
                row = main_by_setting[setting]
            elif setting in scores and setting in set_copies:
                row = {"copies": len(set_copies[setting]), **compare(scores[setting], baseline, comparison_rng)}
            else:
                continue
            comparison_rows.append({**row, "dataset": dataset, "setting": setting, "label": setting_label})

        # Each transformed copy alone
        copies = [path.stem for path in sorted((run / "scores" / "copies").glob("*.csv")) if path.stem != "original"]
        print(f"{dataset}: comparing {len(copies)} copies with the baseline")
        rows = []
        for copy in copies:
            copy_type, value = parse_copy(copy)
            rows.append({"dataset": dataset, "copy": copy, "type": copy_type,
                         "magnitude": magnitude_of.get(copy, "other"), "type_order": list(TYPE_LABELS).index(copy_type),
                         "value_order": value if isinstance(value, float) else ["h", "v", "hv"].index(value),
                         **compare(scores[copy], baseline, rng)})
        for row, p in zip(rows, holm([row["p_ttest_DSC"] for row in rows])):
            row["p_ttest_holm_DSC"] = p
        copy_rows += rows

    main = pd.DataFrame(main_rows)
    copies = pd.DataFrame(copy_rows)
    comparison = pd.DataFrame(comparison_rows)

    # Table and result files
    print(f"Writing to {output}")
    write_results_index(output / "README.md")
    write_results_table(main, output / "table1_results.md")
    print(f"  wrote {output / 'README.md'}, table1_results.md")
    main.to_csv(output / "table1_results.csv", index=False)
    copies.drop(columns=["type_order", "value_order"]).to_csv(output / "copies.csv", index=False)
    comparison[["dataset", "setting", "label", "copies", "mean_DSC", "diff_DSC", "ci_low_DSC", "ci_high_DSC",
                "p_ttest_DSC", "mean_NSD", "diff_NSD", "ci_low_NSD", "ci_high_NSD", "p_ttest_NSD"]].to_csv(
        output / "setting_comparison.csv", index=False)
    print(f"  wrote {output / 'table1_results.csv'}, copies.csv, setting_comparison.csv")

    # Figures
    plot_setting_change(main, output / "fig1_setting_change.png")
    plot_copy_change_ci(copies, output / "fig2_copy_change_ci.png")
    plot_setting_dsc(main, output / "fig3_setting_dsc.png")
    plot_per_image_dsc(scores_per_dataset, output / "fig4_per_image_dsc.png")
    for dataset in DATASETS:
        plot_examples(dataset, arguments.runs / dataset, arguments.data, scores_per_dataset[dataset],
                      EXAMPLES_SETTING, output / f"fig5_examples_{dataset}.png")
    plot_copy_dsc(copies, main, output / "fig6_copy_dsc.png")
    plot_copy_change(copies, output / "fig7_copy_change.png")
    plot_setting_comparison(comparison, output / "fig8_setting_comparison.png")
    print("Done")


if __name__ == "__main__":
    main()
