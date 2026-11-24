"""Run every transformation type that has an identity value through the zeroshot script for a transformed copy and
compare the scores with the reference recorded from the unedited code.

A transformation with an identity value changes nothing, but the image still goes through every step (copy, saliency map,
coarse, SAM, map back, eval), so the scores must equal logs/reference/ref_<set>_run.log to the last digit. Types
without an identity value are listed and not run. Each run writes to a new time-stamped folder under debug_runs/
(checks/debug_zeroshot_transformed_<dataset>.sh).

The result is one line per type, with one of three statuses: SAME (the scores of all its runs equal the reference),
DIFFERS (a run finished, but its scores differ) or CRASHED (a run stopped before it produced scores). Below a type that
is not SAME, each such run is shown: the score differences, or the last line of the run's log. A crash does not stop
the other types. The exit code is 1 if any type DIFFERS or CRASHED.

Run from the repo root (conda environment active):
    `python3 checks/check_identity_value_against_reference.py --smoke`                          both smoke subsets
    `python3 checks/check_identity_value_against_reference.py breast_tumors|brain_tumors|both`  full test set(s)
"""
import argparse
import importlib
import subprocess
import sys
from pathlib import Path

from check_run_against_reference import describe_score, read_log
from repo_layout import DATASETS, print_status, reference_log, run_tool

sys.path.insert(0, "test_time_augmentation")

# One file per transformation type; the file name is the type name
TRANSFORMATIONS_FOLDER = Path("test_time_augmentation/transformations")


class Status:
    """The status words shown in the result list."""
    SAME = "SAME"
    DIFFERS = "DIFFERS"
    CRASHED = "CRASHED"
    NOT_RUN = "WARNING"


def transformation_types():
    """Return the names of the transformation types: the file names in TRANSFORMATIONS_FOLDER."""
    return sorted(path.stem for path in TRANSFORMATIONS_FOLDER.glob("*.py") if not path.stem.startswith("_"))


def run_zeroshot_transformed(type_name, identity_value, dataset, set_name):
    """Run the debug zeroshot script for a transformed copy on data/<set> with the type at its identity value; return
    the scores as printed in its log (empty if the run did not finish) and the path of the log (None if no log was
    written)."""
    subprocess.run(["bash", f"checks/debug_zeroshot_transformed_{dataset}.sh", f"data/{set_name}", type_name,
                    identity_value])

    # The log of the newest debug run of this set and copy (the folder names end with the time stamp)
    run_logs = sorted(Path("debug_runs").glob(f"{set_name}_*/logs/{type_name}_{identity_value}_*.log"))
    if not run_logs:
        return {}, None
    return read_log(run_logs[-1])[0], run_logs[-1]


def last_line(log_path):
    """Return the last non-empty line of a log: for a crashed run, the error."""
    lines = [line.strip() for line in log_path.read_text(errors="replace").splitlines() if line.strip()]
    return lines[-1] if lines else "(empty log)"


def main():
    # Read the options: --smoke runs both smoke subsets; a full run must name its set(s), since it takes long
    parser = argparse.ArgumentParser(description="Run the transformation types at their identity value and compare "
                                                 "with the reference.")
    parser.add_argument("--smoke", action="store_true", help="run both smoke subsets data/smoke_<dataset>")
    parser.add_argument("full_sets", nargs="?", choices=(*DATASETS, "both"),
                        help="full run: one dataset, or both (required without --smoke)")
    args = parser.parse_args()
    if args.smoke == bool(args.full_sets):
        parser.error("give either --smoke or the full set(s) to run: breast_tumors, brain_tumors or both")
    if args.smoke:
        sets = [(dataset, f"smoke_{dataset}") for dataset in DATASETS]
    else:
        sets = [(dataset, dataset) for dataset in (DATASETS if args.full_sets == "both" else [args.full_sets])]

    # Check every reference log before running anything
    missing = [reference_log(set_name) for _, set_name in sets if not reference_log(set_name).is_file()]
    if missing:
        for path in missing:
            print_status("FAILED", f"{path}: not found", "record the reference first")
        print("\nidentity check: FAILED (nothing was run; see above)")
        return 1

    # Run every type that has an identity value on every set
    results = []
    for type_name in transformation_types():
        transformation = importlib.import_module(f"transformations.{type_name}")
        identity_value = transformation.IDENTITY_VALUE
        if identity_value is None:
            results.append((Status.NOT_RUN, f"{type_name}: no identity value, not run", None, []))
            continue

        # The status of every run, and for a run that is not the same what to look at
        statuses = []
        details = []
        for dataset, set_name in sets:
            scores, run_log = run_zeroshot_transformed(type_name, identity_value, dataset, set_name)

            # No scores: the run stopped before the evaluation; the last line of its log tells why
            if not scores:
                statuses.append(Status.CRASHED)
                reason = last_line(run_log) if run_log else "no log was written"
                details.append(f"{set_name}: crashed, {reason}")
                continue

            # Scores: equal to the reference to the last digit, or not
            reference_scores = read_log(reference_log(set_name))[0]
            if scores == reference_scores:
                statuses.append(Status.SAME)
                continue
            statuses.append(Status.DIFFERS)
            details += [f"{set_name}: " + describe_score(metric, scores.get(metric), value)
                        for metric, value in reference_scores.items()]

        # The status of the type is the worst of its runs
        status = next(s for s in (Status.CRASHED, Status.DIFFERS, Status.SAME) if s in statuses)
        results.append((status, type_name, None, details))

    # Show the result of every type together, since the run output in between is long
    print("\nResults")
    for result in results:
        print_status(*result)
    print("\nThe log of each run is in debug_runs/<set>_<time stamp>/logs/.")

    # The exit code is 1 if any type differs from the reference or crashed
    return 1 if any(result[0] in (Status.DIFFERS, Status.CRASHED) for result in results) else 0


if __name__ == "__main__":
    run_tool(main)
