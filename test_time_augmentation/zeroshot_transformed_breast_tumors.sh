#!/bin/bash
# Test-time augmentation, one transformed copy of the breast tumour test images: transform the test images with one
# transformation type and value, segment the copy with the zeroshot stages (settings of
# zeroshot_scripts/zeroshot_breast_tumors.sh), map the masks back to the frame of the original test images and
# evaluate them against the ground truth masks.
#
# Run from the repo root:
#   bash test_time_augmentation/zeroshot_transformed_breast_tumors.sh <dataset path> <type> <value>
#
# The copy is named <type>_<value> (a leading "-" in the value is written "neg"). Everything goes to runs/<dataset>/:
# copy/<copy>, saliency_maps/<copy>, coarse_masks/<copy>, sam_masks/<copy>, mapped_back/<copy>, the run's output in
# logs/<copy>_<time stamp>.log, and the run time of each step in timing/copies/<copy>.csv (columns:
# test_time_augmentation/timing.sh). Stops before anything runs if an output of an earlier run of the copy exists (one
# of its folders or its timing file), so a finished run is never overwritten. Stops if the copy step or the map-back
# step fails; the zeroshot stages run as in the original script.

set -o pipefail  # the exit status reports a stopped run (without it, it is always the exit status of tee)
export PYTHONUNBUFFERED=1  # show and log the Python output as it comes
source test_time_augmentation/timing.sh  # time_step: adds the run time of a step to a timing file

DATASET=$1
TYPE=$2
VALUE=$3
DATASET_NAME=$(basename "$DATASET")
COPY=${TYPE}_${VALUE/#-/neg}
TIMING_FILE=runs/$DATASET_NAME/timing/copies/$COPY.csv

# Stop if outputs of an earlier run of this copy exist (links and the timing file included): the saliency step would
# keep existing maps instead of making new ones, and the timing file would get the rows of two runs
FOUND_OUTPUTS=()
for OUTPUT in copy saliency_maps coarse_masks sam_masks mapped_back; do
    if [ -e "runs/$DATASET_NAME/$OUTPUT/$COPY" ] || [ -L "runs/$DATASET_NAME/$OUTPUT/$COPY" ]; then
        FOUND_OUTPUTS+=("runs/$DATASET_NAME/$OUTPUT/$COPY")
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

mkdir -p "runs/$DATASET_NAME/logs"

# Show everything the run prints and save it in its log (the braces group the whole run)
{

time_step "$TIMING_FILE" transform "$COPY" \
python test_time_augmentation/transform_images.py \
--input "$DATASET/test_images" \
--output "runs/$DATASET_NAME/copy/$COPY" \
--type "$TYPE" \
--value="$VALUE" \
|| exit 1

time_step "$TIMING_FILE" saliency_maps "$COPY" \
python saliency_maps/generate_saliency_maps.py \
--input-path "runs/$DATASET_NAME/copy/$COPY" \
--output-path "runs/$DATASET_NAME/saliency_maps/$COPY" \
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
--input-path "runs/$DATASET_NAME/copy/$COPY" \
--output-path "runs/$DATASET_NAME/coarse_masks/$COPY" \
--sal-path "runs/$DATASET_NAME/saliency_maps/$COPY" \
--postprocess kmeans \
--filter

time_step "$TIMING_FILE" sam_masks "$COPY" \
python segment-anything/prompt_sam.py \
--input "runs/$DATASET_NAME/copy/$COPY" \
--mask-input "runs/$DATASET_NAME/coarse_masks/$COPY" \
--output "runs/$DATASET_NAME/sam_masks/$COPY" \
--model-type vit_h \
--checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts boxes

time_step "$TIMING_FILE" map_back "$COPY" \
python test_time_augmentation/transform_images.py \
--input "runs/$DATASET_NAME/sam_masks/$COPY" \
--output "runs/$DATASET_NAME/mapped_back/$COPY" \
--type "$TYPE" \
--value="$VALUE" \
--inverse \
|| exit 1

time_step "$TIMING_FILE" evaluation "$COPY" \
python evaluation/eval.py \
--gt_path "$DATASET/test_masks" \
--seg_path "runs/$DATASET_NAME/mapped_back/$COPY"
} 2>&1 | tee "runs/$DATASET_NAME/logs/${COPY}_$(date +%Y%m%d-%H%M%S).log"
