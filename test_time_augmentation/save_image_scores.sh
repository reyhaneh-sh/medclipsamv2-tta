#!/bin/bash
# Save the scores of every test image, for every copy and every aggregated masks folder of a test-time augmentation
# run: evaluation/eval.py evaluates the saved masks again and writes its DSC and NSD of each image (rounded to 4
# decimals, the values its averages are computed from). One CSV file per copy, scores/copies/<copy>.csv (from
# mapped_back/<copy>), and per aggregated masks folder, scores/aggregated_masks/<aggregated masks folder name>.csv, in
# the run folder. Columns: Name (the test image), DSC, NSD.
#
# Run from the repo root, after the runs (also after merging copies run elsewhere); the run folder is runs/<dataset>
# unless another one is given, e.g. a debug run folder:
#   bash test_time_augmentation/save_image_scores.sh <dataset path> [<run folder>]
#
# Every run of this script scores all copies and aggregated masks folders again and replaces their score files, so the
# score file of a copy that was redone is never out of date. The score file of a removed copy is not removed: remove it
# together with the copy.

export PYTHONUNBUFFERED=1  # show the Python output as it comes

DATASET=$1
RUN=${2:-runs/$(basename "$DATASET")}

shopt -s nullglob  # a folder with no copies or no aggregated masks gives no loop round instead of a wrong path
mkdir -p "$RUN/scores/copies" "$RUN/scores/aggregated_masks"

# Score the mapped-back masks of every copy
for FOLDER in "$RUN"/mapped_back/*; do
    python evaluation/eval.py \
    --gt_path "$DATASET/test_masks" \
    --seg_path "$FOLDER" \
    --save_csv "$RUN/scores/copies/$(basename "$FOLDER").csv"
done

# Score every aggregated masks folder
for FOLDER in "$RUN"/aggregated_masks/*; do
    python evaluation/eval.py \
    --gt_path "$DATASET/test_masks" \
    --seg_path "$FOLDER" \
    --save_csv "$RUN/scores/aggregated_masks/$(basename "$FOLDER").csv"
done
