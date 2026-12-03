#!/bin/bash
# Debug copy of test_time_augmentation/aggregate_and_evaluate.sh, identical except for the run folder: it reads and
# writes the newest debug run of the dataset, debug_runs/<dataset>_<time stamp>/ (written by
# checks/debug_zeroshot_tta_<dataset>.sh), instead of runs/<dataset>/, and stops if the dataset has no debug run. When
# masks are missing, its hint names checks/debug_zeroshot_tta_<dataset>.sh instead of the main script.
#
# Aggregate and evaluate the masks of a finished test-time augmentation debug run, e.g. with another aggregation method
# or with only some of its transformations: only the aggregation and evaluation steps of
# checks/debug_zeroshot_tta_<dataset>.sh, on the mapped-back masks that debug run wrote, without running the earlier
# steps again.
#
# Run from the repo root:
#   bash checks/debug_aggregate_and_evaluate.sh <dataset path> <aggregation method> <aggregated masks folder name> <type>=<value>[,<value>...] ...
#
# The copies are named as in debug_zeroshot_tta_<dataset>.sh and read from the masks it mapped back,
# debug_runs/<dataset>_<time stamp>/mapped_back/<copy>; the original is always included. Writes the aggregated masks to
# debug_runs/<dataset>_<time stamp>/aggregated_masks/<aggregated masks folder name>/ and everything the run prints
# (aggregation and evaluation) to debug_runs/<dataset>_<time stamp>/logs/<aggregated masks folder name>.log. The run
# time of both steps goes to debug_runs/<dataset>_<time stamp>/timing/aggregated_masks/<aggregated masks folder
# name>.csv (columns: test_time_augmentation/timing.sh).
# Stops before anything runs if the dataset has no debug run, if no transformation set is given, if an argument is not
# <type>=<value>[,<value>...], if the masks of a copy are missing, or if the aggregated masks folder, its log or its
# timing file exists, so a finished result is never overwritten. Stops if the aggregation step fails (e.g. a copy does
# not hold one mask per test image).

set -o pipefail  # the exit status reports a stopped run (without it, it is always the exit status of tee)
export PYTHONUNBUFFERED=1  # show and log the Python output as it comes
source test_time_augmentation/timing.sh  # time_step: adds the run time of a step to a timing file

DATASET=$1
METHOD=$2
AGGREGATED_FOLDER_NAME=$3
TRANSFORMATION_SET=("${@:4}")

DATASET_NAME=$(basename "$DATASET")
RUN=$(ls -d debug_runs/"$DATASET_NAME"_* 2>/dev/null | tail -n 1)  # time stamps sort by date: the last is the newest
AGGREGATED_FOLDER=$RUN/aggregated_masks/$AGGREGATED_FOLDER_NAME

# Stop if the dataset has no debug run
if [ -z "$RUN" ]; then
    echo "FAILED: no debug run of $DATASET_NAME in debug_runs/"
    exit 1
fi
echo "Debug run: $RUN"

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

# Stop if the aggregation method does not exist
if [ ! -f "test_time_augmentation/aggregation_methods/$METHOD.py" ]; then
    echo "FAILED: $METHOD is not a defined aggregation method in test_time_augmentation/aggregation_methods/"
    exit 1
fi

# Stop if the masks of a copy are missing. For the original and the non-spatial types, mapped_back/<copy> is a link to
# sam_masks/<copy>; -d follows the link, so the check fails if the link or the SAM masks it points to are missing
MISSING_INPUTS=()
for COPY_NAME in "${COPY_NAMES[@]}"; do
    if [ ! -d "$RUN/mapped_back/$COPY_NAME" ]; then
        MISSING_INPUTS+=("$RUN/mapped_back/$COPY_NAME")
    fi
done
if [ ${#MISSING_INPUTS[@]} -gt 0 ]; then
    echo "FAILED: masks to aggregate are missing (a link counts as missing if the SAM masks it points to are missing):"
    printf '  %s\n' "${MISSING_INPUTS[@]}"
    echo "Run checks/debug_zeroshot_tta_<dataset>.sh with these copies first."
    exit 1
fi

# Stop if the aggregated masks folder, its log or its timing file exists
FOUND_OUTPUTS=()
for AGGREGATED_OUTPUT in "$AGGREGATED_FOLDER" "$RUN/logs/$AGGREGATED_FOLDER_NAME.log" \
    "$RUN/timing/aggregated_masks/$AGGREGATED_FOLDER_NAME.csv"; do
    if [ -e "$AGGREGATED_OUTPUT" ]; then
        FOUND_OUTPUTS+=("$AGGREGATED_OUTPUT")
    fi
done
if [ ${#FOUND_OUTPUTS[@]} -gt 0 ]; then
    echo "FAILED: outputs of an earlier run exist (results are never overwritten):"
    printf '  %s\n' "${FOUND_OUTPUTS[@]}"
    echo "Remove or rename them, or choose another aggregated masks folder name, and try again."
    exit 1
fi

mkdir -p "$RUN/logs"

# Show everything the run prints and save it in its log (the braces group the whole run)
{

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
