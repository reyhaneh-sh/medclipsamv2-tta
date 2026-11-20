# Checks

Run from the repo root, in Ubuntu / WSL. Each result line starts with `OK`, `WARNING` or `FAILED`, with a hint
(`->`) below where useful; the last line sums up, and the exit code is 0 (passed) or 1 (failed).

| Command | What it does |
|---|---|
| `python3 checks/check_workspace.py` | Data (folders, only images, 113 / 600 test images, image and mask names), model files, saliency maps of earlier runs. Changes nothing. |
| `python3 checks/check_run_against_reference.py --smoke` | Developers, conda environment active; runs the original pipeline on both smoke sets and compares the average DSC / NSD with those in the reference log `logs/reference/ref_<set>_run.log`. |
| `python3 checks/check_run_against_reference.py breast_tumors\|brain_tumors\|both` | The same on the full test sets; the set(s) must be named, since a full run takes long. |
| `python3 checks/make_smoke_subsets.py N` | Developers; builds `data/smoke_<dataset>/` from the first N test images (names sorted descending) of each dataset. |

The reference logs `logs/reference/ref_<set>_run.log` are recorded on each computer by running the original,
unmodified pipeline once per set. `repo_layout.py` holds the paths shared by the checks.
