"""Run the original zeroshot pipeline and compare its scores with the reference recorded from the unedited code
(developers only).

For each set: runs zeroshot_scripts/zeroshot_<dataset>.sh on data/<set>, shows its output and saves it in
logs/<set>_<time stamp>.log, then compares its average DSC and NSD with those in the reference log
logs/reference/ref_<set>_run.log. Identical scores = the code still gives the original results.

Run from the repo root (conda environment active):
    `python3 checks/check_run_against_reference.py --smoke`                              both smoke sets
    `python3 checks/check_run_against_reference.py breast_tumors|brain_tumors|both`      full test set(s)
"""
import argparse
import re
import subprocess
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from repo_layout import DATASETS, data_dir, print_status, reference_log, run_tool, saliency_output_dir, zeroshot_script

LOG_DIR = Path("logs")

# The score lines evaluation/eval.py prints, e.g. "Average DSC for test_masks: 0.8315..."
SCORE_LINE = re.compile(r"Average (DSC|NSD) for [^:\n]*: (\S+)")

# The run time line bash's `time` prints at the end of a run, e.g. "real    0m41.204s"
RUN_TIME_LINE = re.compile(r"^real\s+((\d+)m([\d.]+)s)", re.MULTILINE)


def find_problems_before_running(set_name):
    """Return the problems that block a run of one set, each as (text, hint); an empty list means ready."""
    problems = []

    # Require a reference log with both scores to compare with
    if not reference_log(set_name).is_file():
        problems.append((f"{reference_log(set_name)}: not found", "record the reference first"))
    elif len(read_log(reference_log(set_name))[0]) != 2:
        problems.append((f"{reference_log(set_name)}: no DSC and NSD scores", "record the reference again"))

    # Refuse saliency maps of an earlier run: the saliency step skips images that already have a map
    if saliency_output_dir(set_name).exists():
        problems.append((f"{saliency_output_dir(set_name)}: exists (saliency maps of an earlier run)",
                         "a new run would reuse them; rename or delete this folder first"))

    return problems


def run_pipeline(dataset, set_name, log_path):
    """Run the original zeroshot script on data/<set> with its run time, show its output and save it in log_path."""
    # Time the run with bash's `time` (real / user / sys at the end, as in the reference log). The data path must
    # stay relative to the repo root: the zeroshot scripts build their output paths from it.
    script_call = f"bash {zeroshot_script(dataset)} {data_dir(set_name)}"
    command = ["bash", "-c", f"time {script_call}"]
    print(f"=== {set_name}: {script_call}  (log: {log_path})")

    with open(log_path, "xb") as log:  # "x": never overwrite
        # Show each piece of output as it comes and save it in the log (like tee)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for chunk in iter(lambda: process.stdout.read1(65536), b""):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            log.write(chunk)
        process.wait()


def read_log(log_path):
    """Return what a run printed: the average DSC and NSD exactly as printed, as {"DSC": text, "NSD": text} (empty
    if the run did not finish), and its run time as printed and in seconds (None and None if missing)."""
    text = log_path.read_bytes().decode("utf-8", errors="replace")
    scores = dict(SCORE_LINE.findall(text))
    run_time = RUN_TIME_LINE.search(text)
    if not run_time:
        return scores, None, None
    return scores, run_time.group(1), int(run_time.group(2)) * 60 + float(run_time.group(3))


def describe_score(metric, value, reference_value):
    """Return one score as a detail line: its value and whether it equals the reference to the last digit; if not,
    the reference value and the difference, both in full (the difference is exact and written out in decimals)."""
    if value == reference_value:
        return f"{metric} {value} (equal)"
    if value is None:
        return f"{metric} missing (reference {reference_value})"
    return f"{metric} {value} (reference {reference_value}, difference {Decimal(value) - Decimal(reference_value):+f})"


def compare_with_reference(set_name, scores, run_time):
    """Return the result of one set as (status, text, hint, details) for print_status, with no hint: OK only if both
    scores are exactly as in the reference log, to the last digit, FAILED otherwise; one detail line per score."""
    reference_scores = read_log(reference_log(set_name))[0]
    time_text = f"; run time {run_time}" if run_time else ""

    # No scores at all: the run did not finish
    if not scores:
        return "FAILED", f"{set_name}: no scores, the run did not finish{time_text}", None, []

    # Compare each score as printed, digit by digit
    details = [describe_score(metric, scores.get(metric), value) for metric, value in reference_scores.items()]
    if scores == reference_scores:
        return "OK", f"{set_name}: both scores equal the reference{time_text}", None, details
    return "FAILED", f"{set_name}: scores differ from the reference{time_text}", None, details


def main():
    # Read the options: --smoke runs both smoke sets; a full run must name its set(s), since it takes long
    parser = argparse.ArgumentParser(description="Run the original pipeline and compare it with the reference.")
    parser.add_argument("--smoke", action="store_true", help="run both smoke sets data/smoke_<dataset>")
    parser.add_argument("full_sets", nargs="?", choices=(*DATASETS, "both"),
                        help="full run: one dataset, or both (required without --smoke)")
    args = parser.parse_args()
    if args.smoke == bool(args.full_sets):
        parser.error("give either --smoke or the full set(s) to run: breast_tumors, brain_tumors or both")
    if args.smoke:
        sets = [(dataset, f"smoke_{dataset}") for dataset in DATASETS]
    else:
        sets = [(dataset, dataset) for dataset in (DATASETS if args.full_sets == "both" else [args.full_sets])]

    # Check every set before running anything
    problems = [problem for _, set_name in sets for problem in find_problems_before_running(set_name)]
    if problems:
        for text, hint in problems:
            print_status("FAILED", text, hint)
        print("\nrun check: FAILED (nothing was run; see above)")
        return 1

    # Run and compare each set, showing its result right after its run
    LOG_DIR.mkdir(exist_ok=True)
    results = []
    total_seconds = 0
    for dataset, set_name in sets:
        log_path = LOG_DIR / f"{set_name}_{datetime.now():%Y%m%d-%H%M%S}.log"
        run_pipeline(dataset, set_name, log_path)
        scores, run_time, seconds = read_log(log_path)
        if seconds is not None:
            total_seconds += seconds
        results.append(compare_with_reference(set_name, scores, run_time))
        print()
        print_status(*results[-1])

    # Show the results of all sets together, since the run output in between is long
    print("\nResults")
    for result in results:
        print_status(*result)

    # Print the overall result with the total run time, and return the exit code
    failed = sum(result[0] == "FAILED" for result in results)
    total_run_time = f"total run time {int(total_seconds // 60)}m{total_seconds % 60:.3f}s"
    print()
    if failed == 0:
        print(f"run check: OK (all {len(results)} set(s) equal the reference; {total_run_time})")
        return 0
    print(f"run check: FAILED ({failed} of {len(results)} set(s) differ from the reference; {total_run_time}; "
          "see above)")
    return 1


if __name__ == "__main__":
    run_tool(main)
