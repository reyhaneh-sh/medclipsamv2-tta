# Run time of the steps of a test-time augmentation run, written as rows of CSV timing files. Sourced by the run
# scripts, which run from the repo root and hold the dataset path in DATASET.
#
# Each copy has its own timing file, timing/copies/<copy>.csv, and each aggregated masks folder its own,
# timing/aggregated_masks/<aggregated masks folder name>.csv, in the run folder (runs/<dataset>/, or the debug run
# folder). A copy or an aggregation that is removed and run again thus takes its run times with it, and the timing
# files of copies run separately (in other runs or on other computers) can be put together like their masks.
#
# Columns, one row per step:
#   dataset      the dataset folder name, e.g. breast_tumors
#   name         the copy, or the aggregated masks folder (the name of the timing file)
#   step         transform, saliency_maps, coarse_masks, sam_masks, map_back, evaluation or aggregation (the original
#                has no transform and map_back rows: its test images and masks are linked)
#   copies       the copies the step worked on: the copy itself, or, for the aggregation and the evaluation of the
#                aggregated masks, the original and the transformed copies, separated by spaces
#   images       the number of test images of the dataset
#   seconds      the wall-clock time of the whole script call, so starting Python and loading the model are included
#   exit_status  the exit status of the script call (0 = no error)
#   host         the computer that ran the step
#   code_version the commit of the code that ran the step, with "-modified" if tracked files differ from it (empty
#                outside a Git repository)
#   start_time   the local date and time when the step started

TIMING_COLUMNS=dataset,name,step,copies,images,seconds,exit_status,host,code_version,start_time

# Read the code version once, when a run script loads this file
CODE_VERSION=$(git rev-parse --short HEAD 2>/dev/null)
if [ -n "$CODE_VERSION" ] && ! git diff --quiet HEAD 2>/dev/null; then
    CODE_VERSION+=-modified
fi

# Run a command unchanged and add its run time to a timing file, as one row; write the header if the file is new.
#   time_step <timing file> <step> <copies> <command> [<argument> ...]
# Return the command's exit status, so `|| exit 1` after it still stops the run when the command fails.
time_step() {
    local timing_file=$1 step=$2 copies=$3
    shift 3

    # Run the command between two clock readings in microseconds (EPOCHREALTIME without its decimal separator, which
    # is a comma in some locales)
    local start_time start end exit_status
    printf -v start_time '%(%Y-%m-%dT%H:%M:%S)T' -1
    start=${EPOCHREALTIME/[.,]/}
    "$@"
    exit_status=$?
    end=${EPOCHREALTIME/[.,]/}

    # Add the row, in seconds with 3 decimals
    local name=${timing_file##*/}
    local test_images=("$DATASET"/test_images/*)
    local seconds
    printf -v seconds '%d.%03d' $(((end - start) / 1000000)) $(((end - start) % 1000000 / 1000))
    mkdir -p "$(dirname "$timing_file")"
    if [ ! -e "$timing_file" ]; then
        echo "$TIMING_COLUMNS" > "$timing_file"
    fi
    local row
    row="$(basename "$DATASET"),${name%.csv},$step,$copies,${#test_images[@]},$seconds,$exit_status"
    echo "$row,$HOSTNAME,$CODE_VERSION,$start_time" >> "$timing_file"

    return $exit_status
}
