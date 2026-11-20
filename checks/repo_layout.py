"""The expected repo structure, shared by the check tools.

The tools are run from the repo root (`python3 checks/<tool>.py`), so every path here is relative to it.
"""
import sys
from pathlib import Path

# The datasets and the two input folders of each set
DATASETS = ("breast_tumors", "brain_tumors")
INPUT_FOLDERS = ("test_images", "test_masks")

# The image file endings evaluation/eval.py reads
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def data_dir(set_name):
    return Path("data") / set_name


def zeroshot_script(dataset):
    return Path("zeroshot_scripts") / f"zeroshot_{dataset}.sh"


def saliency_output_dir(set_name):
    """Return the saliency step's output folder for one set, e.g. saliency_map_outputs/data/smoke_brain_tumors.

    It is the only output folder that must not exist before a run: the saliency step skips images that already have
    a map, while the later steps overwrite their outputs (leftovers of a different set would change the scores)."""
    return Path("saliency_map_outputs") / "data" / set_name


def reference_log(set_name):
    """Return the log of the reference run of the original code (everything it printed, with scores and run time)."""
    return Path("logs") / "reference" / f"ref_{set_name}_run.log"


def image_names(folder):
    """Return the sorted names of the image files directly in a folder."""
    return sorted(item.name for item in folder.iterdir()
                  if item.is_file() and item.name.endswith(IMAGE_EXTENSIONS))


def print_status(status, text, hint=None, details=()):
    """Print one result line: the status (OK, WARNING, FAILED) in a fixed-width column, then the text; detail lines
    and a hint go on their own lines below."""
    print(f"  {status:<8} {text}")
    for detail in details:
        print(f"  {'':<8} {detail}")
    if hint:
        print(f"  {'':<8} -> {hint}")


def run_tool(main):
    """Run a tool's main() and exit with its exit code. A missing or unreadable file (e.g. the tool was not started
    from the repo root) or Ctrl-C ends with one FAILED line instead of a crash."""
    try:
        sys.exit(main())
    except OSError as error:
        print(f"file access: FAILED ({error}; run the tools from the repo root)")
        sys.exit(1)
    except KeyboardInterrupt:
        print("run: FAILED (interrupted with Ctrl-C)")
        sys.exit(130)
