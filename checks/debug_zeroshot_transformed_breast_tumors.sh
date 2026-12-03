#!/bin/bash
# Debug copy of test_time_augmentation/zeroshot_transformed_breast_tumors.sh, identical except for the output folder:
# every run writes to a new time-stamped folder debug_runs/<dataset>_<time stamp>/ (same layout as runs/<dataset>/), so
# it can be rerun (e.g. on a smoke subset) without deleting anything.
#
# Run from the repo root:
#   bash checks/debug_zeroshot_transformed_breast_tumors.sh <dataset path> <type> <value>

set -o pipefail  # the exit status reports a stopped run (without it, it is always the exit status of tee)
export PYTHONUNBUFFERED=1  # show and log the Python output as it comes
source test_time_augmentation/timing.sh  # time_step: adds the run time of a step to a timing file

DATASET=$1
TYPE=$2
VALUE=$3
DATASET_NAME=$(basename "$DATASET")_$(date +%Y%m%d-%H%M%S)
COPY=${TYPE}_${VALUE/#-/neg}
TIMING_FILE=debug_runs/$DATASET_NAME/timing/copies/$COPY.csv

# Stop if outputs of an earlier run of this copy exist (links and the timing file included): the saliency step would
# keep existing maps instead of making new ones, and the timing file would get the rows of two runs
FOUND_OUTPUTS=()
for OUTPUT in copy saliency_maps coarse_masks sam_masks mapped_back; do
    if [ -e "debug_runs/$DATASET_NAME/$OUTPUT/$COPY" ] || [ -L "debug_runs/$DATASET_NAME/$OUTPUT/$COPY" ]; then
        FOUND_OUTPUTS+=("debug_runs/$DATASET_NAME/$OUTPUT/$COPY")
    fi
done
if [ -e "$TIMING_FILE" ]; then
    FOUND_OUTPUTS+=("$TIMING_FILE")
fi
if [ ${#FOUND_OUTPUTS[@]} -gt 0 ]; then
    echo "FAILED: outputs of an earlier run exist (results are never overwritten):"
    printf '  %s\n' "${FOUND_OUTPUTS[@]}"
    echo "Remove or rename them and try again."
    exit 1
fi

mkdir -p "debug_runs/$DATASET_NAME/logs"

# Show everything the run prints and save it in its log (the braces group the whole run)
{

time_step "$TIMING_FILE" transform "$COPY" \
python test_time_augmentation/transform_images.py \
--input "$DATASET/test_images" \
--output "debug_runs/$DATASET_NAME/copy/$COPY" \
--type "$TYPE" \
--value="$VALUE" \
|| exit 1

time_step "$TIMING_FILE" saliency_maps "$COPY" \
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

time_step "$TIMING_FILE" coarse_masks "$COPY" \
python postprocessing/postprocess_saliency_maps.py \
--input-path "debug_runs/$DATASET_NAME/copy/$COPY" \
--output-path "debug_runs/$DATASET_NAME/coarse_masks/$COPY" \
--sal-path "debug_runs/$DATASET_NAME/saliency_maps/$COPY" \
--postprocess kmeans \
--filter

time_step "$TIMING_FILE" sam_masks "$COPY" \
python segment-anything/prompt_sam.py \
--input "debug_runs/$DATASET_NAME/copy/$COPY" \
--mask-input "debug_runs/$DATASET_NAME/coarse_masks/$COPY" \
--output "debug_runs/$DATASET_NAME/sam_masks/$COPY" \
--model-type vit_h \
--checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts boxes

time_step "$TIMING_FILE" map_back "$COPY" \
python test_time_augmentation/transform_images.py \
--input "debug_runs/$DATASET_NAME/sam_masks/$COPY" \
--output "debug_runs/$DATASET_NAME/mapped_back/$COPY" \
--type "$TYPE" \
--value="$VALUE" \
--inverse \
|| exit 1

time_step "$TIMING_FILE" evaluation "$COPY" \
python evaluation/eval.py \
--gt_path "$DATASET/test_masks" \
--seg_path "debug_runs/$DATASET_NAME/mapped_back/$COPY"
} 2>&1 | tee "debug_runs/$DATASET_NAME/logs/${COPY}_$(date +%Y%m%d-%H%M%S).log"
