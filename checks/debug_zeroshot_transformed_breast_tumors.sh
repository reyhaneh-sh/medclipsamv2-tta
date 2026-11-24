#!/bin/bash
# Debug copy of test_time_augmentation/zeroshot_transformed_breast_tumors.sh, identical except for the output folder:
# every run writes to a new time-stamped folder debug_runs/<dataset>_<time stamp>/ (same layout as runs/<dataset>/), so
# it can be rerun (e.g. on a smoke subset) without deleting anything.
#
# Run from the repo root:
#   bash checks/debug_zeroshot_transformed_breast_tumors.sh <dataset path> <type> <value>

set -o pipefail  # the exit status reports a stopped run (without it, it is always the exit status of tee)
export PYTHONUNBUFFERED=1  # show and log the Python output as it comes

DATASET=$1
TYPE=$2
VALUE=$3
DATASET_NAME=$(basename "$DATASET")_$(date +%Y%m%d-%H%M%S)
COPY=${TYPE}_${VALUE/#-/neg}

mkdir -p "debug_runs/$DATASET_NAME/logs"

# Show everything the run prints and save it in its log (the braces group the whole run)
{

python test_time_augmentation/transform_images.py \
--input "$DATASET/test_images" \
--output "debug_runs/$DATASET_NAME/copy/$COPY" \
--type "$TYPE" \
--value="$VALUE" \
|| exit 1

python saliency_maps/generate_saliency_maps.py \
--input-path "debug_runs/$DATASET_NAME/copy/$COPY" \
--output-path "debug_runs/$DATASET_NAME/saliency_maps/$COPY" \
--model-name BiomedCLIP \
--finetuned \
--json-path saliency_maps/text_prompts/breast_tumors_testing.json \
--reproduce \
--vvar 1.0 \
--vbeta 1.0 \
--vlayer 9 \
--seed 12

python postprocessing/postprocess_saliency_maps.py \
--input-path "debug_runs/$DATASET_NAME/copy/$COPY" \
--output-path "debug_runs/$DATASET_NAME/coarse_masks/$COPY" \
--sal-path "debug_runs/$DATASET_NAME/saliency_maps/$COPY" \
--postprocess kmeans \
--filter

python segment-anything/prompt_sam.py \
--input "debug_runs/$DATASET_NAME/copy/$COPY" \
--mask-input "debug_runs/$DATASET_NAME/coarse_masks/$COPY" \
--output "debug_runs/$DATASET_NAME/sam_masks/$COPY" \
--model-type vit_h \
--checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts boxes

python test_time_augmentation/transform_images.py \
--input "debug_runs/$DATASET_NAME/sam_masks/$COPY" \
--output "debug_runs/$DATASET_NAME/mapped_back/$COPY" \
--type "$TYPE" \
--value="$VALUE" \
--inverse \
|| exit 1

python evaluation/eval.py \
--gt_path "$DATASET/test_masks" \
--seg_path "debug_runs/$DATASET_NAME/mapped_back/$COPY"
} 2>&1 | tee "debug_runs/$DATASET_NAME/logs/${COPY}_$(date +%Y%m%d-%H%M%S).log"
