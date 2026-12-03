#!/bin/bash
# Debug copy of test_time_augmentation/zeroshot_tta_breast_tumors.sh, identical except for the run folder: every run
# writes to a new time-stamped folder debug_runs/<dataset>_<time stamp>/ (same layout as runs/<dataset>/) instead of
# runs/<dataset>/, so it can be rerun (e.g. on a smoke subset) without removing anything.
#
# Test-time augmentation debug run on the breast tumour test images: transform the test images into one copy per
# transformation type and value of the transformation set, segment the original test images and every copy with the
# zeroshot steps (settings of zeroshot_scripts/zeroshot_breast_tumors.sh), map the masks of every copy back to the frame
# of the original test images, aggregate the masks of each test image into one mask with the aggregation method, and
# evaluate the masks of every copy and the aggregated masks against the ground truth masks.
#
# Run from the repo root:
#   bash checks/debug_zeroshot_tta_breast_tumors.sh <dataset path> <aggregation method> <aggregated masks folder name> <type>=<value>[,<value>...] ...
#
# Each value gives one copy, named <type>_<value> (a leading "-" in the value is written "neg"); the original test
# images take part as the copy "original", a link to the test images. Each step runs its script once per copy, for all
# copies, before the next step starts. Everything goes to the new folder debug_runs/<dataset>_<time stamp>/:
# copy/<copy>, saliency_maps/<copy>, coarse_masks/<copy>, sam_masks/<copy>, mapped_back/<copy>, the aggregated masks in
# aggregated_masks/<aggregated masks folder name>/, and everything the run prints in logs/<aggregated masks folder
# name>.log. The run time of each step goes to timing/copies/<copy>.csv for each copy and to
# timing/aggregated_masks/<aggregated masks folder name>.csv for the aggregation (columns:
# test_time_augmentation/timing.sh).
# Stops before anything runs if no transformation set is given (the original alone needs no aggregation) or if an
# argument is not <type>=<value>[,<value>...]; the check for outputs of an earlier run is kept as in the main script and
# finds nothing in the new folder. Stops if the copy step, the map-back step or the aggregation step fails; the
# zeroshot steps run as in the original script.

set -o pipefail  # the exit status reports a stopped run (without it, it is always the exit status of tee)
export PYTHONUNBUFFERED=1  # show and log the Python output as it comes
source test_time_augmentation/timing.sh  # time_step: adds the run time of a step to a timing file

DATASET=$1
METHOD=$2
AGGREGATED_FOLDER_NAME=$3
TRANSFORMATION_SET=("${@:4}")

DATASET_NAME=$(basename "$DATASET")
TIME_STAMP=$(date +%Y%m%d-%H%M%S)
RUN=debug_runs/${DATASET_NAME}_$TIME_STAMP
AGGREGATED_FOLDER=$RUN/aggregated_masks/$AGGREGATED_FOLDER_NAME

# Read the transformation set: the type, value and name of one transformed copy per value of each type
TYPES=()
VALUES=()
TRANSFORMED_COPY_NAMES=()
for ARGUMENT in "${TRANSFORMATION_SET[@]}"; do
    IFS=, read -ra ARGUMENT_VALUES <<< "${ARGUMENT#*=}"

    # Stop if the argument has no "=" or no value: it would give a wrong copy name, or silently no copy
    if [[ $ARGUMENT != *=* ]] || [ ${#ARGUMENT_VALUES[@]} -eq 0 ]; then
        echo "FAILED: $ARGUMENT is not <type>=<value>[,<value>...]"
        exit 1
    fi

    for VALUE in "${ARGUMENT_VALUES[@]}"; do
        TYPES+=("${ARGUMENT%%=*}")
        VALUES+=("$VALUE")
        TRANSFORMED_COPY_NAMES+=("${ARGUMENT%%=*}_${VALUE/#-/neg}")
    done
done
COPY_NAMES=(original "${TRANSFORMED_COPY_NAMES[@]}")

# Stop if no transformation set is given: the original alone needs no aggregation
if [ ${#TRANSFORMED_COPY_NAMES[@]} -eq 0 ]; then
    echo "FAILED: no transformation set given (<type>=<value>[,<value>...] ...)"
    exit 1
fi

# Stop if the aggregation method does not exist: the aggregation step runs only after every copy is segmented
if [ ! -f "test_time_augmentation/aggregation_methods/$METHOD.py" ]; then
    echo "FAILED: $METHOD is not a defined aggregation method in test_time_augmentation/aggregation_methods/"
    exit 1
fi

# Stop if outputs of an earlier run exist (links and timing files included): the saliency step would even keep
# existing maps instead of making new ones
FOUND_OUTPUTS=()
for COPY_NAME in "${COPY_NAMES[@]}"; do
    for OUTPUT in copy saliency_maps coarse_masks sam_masks mapped_back; do
        if [ -e "$RUN/$OUTPUT/$COPY_NAME" ] || [ -L "$RUN/$OUTPUT/$COPY_NAME" ]; then
            FOUND_OUTPUTS+=("$RUN/$OUTPUT/$COPY_NAME")
        fi
    done
    if [ -e "$RUN/timing/copies/$COPY_NAME.csv" ]; then
        FOUND_OUTPUTS+=("$RUN/timing/copies/$COPY_NAME.csv")
    fi
done
for AGGREGATED_OUTPUT in "$AGGREGATED_FOLDER" "$RUN/logs/$AGGREGATED_FOLDER_NAME.log" \
    "$RUN/timing/aggregated_masks/$AGGREGATED_FOLDER_NAME.csv"; do
    if [ -e "$AGGREGATED_OUTPUT" ]; then
        FOUND_OUTPUTS+=("$AGGREGATED_OUTPUT")
    fi
done
if [ ${#FOUND_OUTPUTS[@]} -gt 0 ]; then
    echo "FAILED: outputs of an earlier run exist (results are never overwritten):"
    printf '  %s\n' "${FOUND_OUTPUTS[@]}"
    echo "Remove or rename them and try again."
    exit 1
fi

mkdir -p "$RUN/logs" "$RUN/copy" "$RUN/mapped_back"

# Show everything the run prints and save it in its log (the braces group the whole run)
{

# Transform the test images into one copy per type and value; the original test images are linked, not copied
ln -sr "$DATASET/test_images" "$RUN/copy/original" || exit 1
for INDEX in "${!TRANSFORMED_COPY_NAMES[@]}"; do
    time_step "$RUN/timing/copies/${TRANSFORMED_COPY_NAMES[INDEX]}.csv" transform "${TRANSFORMED_COPY_NAMES[INDEX]}" \
    python test_time_augmentation/transform_images.py \
    --input "$DATASET/test_images" \
    --output "$RUN/copy/${TRANSFORMED_COPY_NAMES[INDEX]}" \
    --type "${TYPES[INDEX]}" \
    --value="${VALUES[INDEX]}" \
    || exit 1
done

for COPY_NAME in "${COPY_NAMES[@]}"; do
    time_step "$RUN/timing/copies/$COPY_NAME.csv" saliency_maps "$COPY_NAME" \
    python saliency_maps/generate_saliency_maps.py \
    --input-path "$RUN/copy/$COPY_NAME" \
    --output-path "$RUN/saliency_maps/$COPY_NAME" \
    --model-name BiomedCLIP \
    --finetuned \
    --json-path saliency_maps/text_prompts/breast_tumors_testing.json \
    --reproduce \
    --vvar 1.0 \
    --vbeta 1.0 \
    --vlayer 9 \
    --seed 12
done

for COPY_NAME in "${COPY_NAMES[@]}"; do
    time_step "$RUN/timing/copies/$COPY_NAME.csv" coarse_masks "$COPY_NAME" \
    python postprocessing/postprocess_saliency_maps.py \
    --input-path "$RUN/copy/$COPY_NAME" \
    --output-path "$RUN/coarse_masks/$COPY_NAME" \
    --sal-path "$RUN/saliency_maps/$COPY_NAME" \
    --postprocess kmeans \
    --filter
done

for COPY_NAME in "${COPY_NAMES[@]}"; do
    time_step "$RUN/timing/copies/$COPY_NAME.csv" sam_masks "$COPY_NAME" \
    python segment-anything/prompt_sam.py \
    --input "$RUN/copy/$COPY_NAME" \
    --mask-input "$RUN/coarse_masks/$COPY_NAME" \
    --output "$RUN/sam_masks/$COPY_NAME" \
    --model-type vit_h \
    --checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
    --prompts boxes
done

# Map the SAM masks of every copy back to the original frame; the masks of the original are linked, not copied
ln -sr "$RUN/sam_masks/original" "$RUN/mapped_back/original" || exit 1
for INDEX in "${!TRANSFORMED_COPY_NAMES[@]}"; do
    time_step "$RUN/timing/copies/${TRANSFORMED_COPY_NAMES[INDEX]}.csv" map_back "${TRANSFORMED_COPY_NAMES[INDEX]}" \
    python test_time_augmentation/transform_images.py \
    --input "$RUN/sam_masks/${TRANSFORMED_COPY_NAMES[INDEX]}" \
    --output "$RUN/mapped_back/${TRANSFORMED_COPY_NAMES[INDEX]}" \
    --type "${TYPES[INDEX]}" \
    --value="${VALUES[INDEX]}" \
    --inverse \
    || exit 1
done

for COPY_NAME in "${COPY_NAMES[@]}"; do
    time_step "$RUN/timing/copies/$COPY_NAME.csv" evaluation "$COPY_NAME" \
    python evaluation/eval.py \
    --gt_path "$DATASET/test_masks" \
    --seg_path "$RUN/mapped_back/$COPY_NAME"
done

# Aggregate the masks of each test image over all copies into one mask
time_step "$RUN/timing/aggregated_masks/$AGGREGATED_FOLDER_NAME.csv" aggregation "${COPY_NAMES[*]}" \
python test_time_augmentation/aggregate_masks.py \
--input "$RUN/mapped_back" \
--test-images "$DATASET/test_images" \
--copy-names "${TRANSFORMED_COPY_NAMES[@]}" \
--types "${TYPES[@]}" \
--values "${VALUES[@]}" \
--method "$METHOD" \
--output "$AGGREGATED_FOLDER" \
|| exit 1

# Evaluate the aggregated masks; eval.py names them by their folder, so say first which aggregation they are
echo "Evaluation of the aggregated masks $AGGREGATED_FOLDER_NAME ($METHOD over ${COPY_NAMES[*]}):"
time_step "$RUN/timing/aggregated_masks/$AGGREGATED_FOLDER_NAME.csv" evaluation "${COPY_NAMES[*]}" \
python evaluation/eval.py \
--gt_path "$DATASET/test_masks" \
--seg_path "$AGGREGATED_FOLDER"
} 2>&1 | tee "$RUN/logs/$AGGREGATED_FOLDER_NAME.log"
