# Checks

Run from the repo root, in Ubuntu / WSL. Each result line starts with a status: `OK`, `WARNING` or `FAILED` (in the
identity check `SAME`, `DIFFERS` or `CRASHED`), with a hint (`->`) below where useful. The last line sums up, except in
the identity check. The exit code is 0 (passed) or 1 (failed).

| Command | What it does |
|---|---|
| `python3 checks/check_workspace.py` | Data (folders, only images, 113 / 600 test images, image and mask names), model files, saliency maps of earlier runs. Changes nothing. |
| `python3 checks/check_run_against_reference.py --smoke` | Runs the original pipeline on both smoke sets and compares the average DSC / NSD with those in the reference log `logs/reference/ref_<set>_run.log`. |
| `python3 checks/check_run_against_reference.py breast_tumors\|brain_tumors\|both` | The same on the full test sets; the set(s) must be named, since a full run takes long. |
| `python3 checks/make_smoke_subsets.py N` | Builds `data/smoke_<dataset>/` from the first N test images (names sorted descending) of each dataset. |
| `python3 checks/check_identity_value_against_reference.py --smoke` | Runs every transformation type that has an identity value (the value at which it changes nothing) through the debug zeroshot script for a transformed copy on both smoke subsets; the scores must equal the reference logs. One line per type: SAME (scores equal), DIFFERS (a run finished, scores differ) or CRASHED (a run produced no scores; the last line of its log is shown); types without an identity value are listed and not run. |
| `python3 checks/check_identity_value_against_reference.py breast_tumors\|brain_tumors\|both` | The same on the full test sets; the set(s) must be named, since a full run takes long. |
| `bash checks/debug_zeroshot_transformed_<dataset>.sh data/smoke_<dataset> <type> <value>` | The same as `test_time_augmentation/zeroshot_transformed_<dataset>.sh`, but each run writes to a new folder `debug_runs/<dataset>_<time stamp>/`, so it can be rerun without deleting anything. |
| `bash checks/debug_zeroshot_tta_<dataset>.sh data/smoke_<dataset> <aggregation method> <aggregated masks folder name> <type>=<value>[,<value>...] ...` | The same as `test_time_augmentation/zeroshot_tta_<dataset>.sh`, but each run writes to a new folder `debug_runs/<dataset>_<time stamp>/`, so it can be rerun without deleting anything. |
| `bash checks/debug_aggregate_and_evaluate.sh data/smoke_<dataset> <aggregation method> <aggregated masks folder name> <type>=<value>[,<value>...] ...` | The same as `test_time_augmentation/aggregate_and_evaluate.sh`, but on the newest debug run of the dataset, `debug_runs/<dataset>_<time stamp>/`, instead of `runs/<dataset>/`. |

The reference logs `logs/reference/ref_<set>_run.log` are recorded on each computer by running the original,
unmodified pipeline once per set. `repo_layout.py` holds the paths shared by the checks.
