"""Check that the workspace is ready to run the zeroshot scripts. Changes nothing.

Prints the results in sections (model files, then each set), one line per result: OK, WARNING or FAILED, with a
hint below where useful. Ends with "workspace check: OK" (exit code 0) or "workspace check: FAILED" (exit code 1).

Run from the repo root: `python3 checks/check_workspace.py`
"""
from pathlib import Path

from repo_layout import (DATASETS, IMAGE_EXTENSIONS, INPUT_FOLDERS, data_dir, image_names, print_status, run_tool,
                         saliency_output_dir)

# The test-set sizes reported in the MedCLIP-SAMv2 paper (arXiv v3, p. 5)
EXPECTED_TEST_IMAGES = {"breast_tumors": 113, "brain_tumors": 600}

# The downloaded model files, at the paths the README gives
MODEL_FILES = ("segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth", "saliency_maps/model/pytorch_model.bin")


class Report:
    """The printed results, in sections, with counts of the failed checks and the warnings."""

    def __init__(self):
        self.failures = 0
        self.warnings = 0

    def section(self, title):
        print(f"\n{title}")

    def ok(self, text):
        print_status("OK", text)

    def failed(self, text, hint=None):
        print_status("FAILED", text, hint)
        self.failures += 1

    def warning(self, text, hint=None):
        print_status("WARNING", text, hint)
        self.warnings += 1


def check_test_set(report, set_name, expected_count=None):
    """Report on data/<set>: both input folders exist, hold only image files with the same names in both, and,
    if expected_count is given, hold that many images."""
    folder = data_dir(set_name)

    # Stop if an input folder is missing
    if not all((folder / input_folder).is_dir() for input_folder in INPUT_FOLDERS):
        report.failed(f"{folder}: test_images or test_masks not found", "see the README, 'Model files and data'")
        return
    failures_before = report.failures

    # Flag anything that is not an image: the pipeline reads every file in test_images
    not_images = [item.name for input_folder in INPUT_FOLDERS for item in (folder / input_folder).iterdir()
                  if not item.name.endswith(IMAGE_EXTENSIONS)]
    if not_images:
        report.failed(f"{folder}: {len(not_images)} item(s) that are not images, e.g. {', '.join(not_images[:3])}",
                      f"Windows Zone.Identifier files? Delete them; in the shell run: "
                      f"`find {folder} -name '*Zone.Identifier' -delete`")

    # Count the images, and compare with the expected number if given
    images = image_names(folder / "test_images")
    masks = image_names(folder / "test_masks")
    if not images:
        report.failed(f"{folder}: no images in test_images")
    elif expected_count is not None and len(images) != expected_count:
        report.failed(f"{folder}: {len(images)} images, expected {expected_count}")

    # Compare image and mask names: eval.py reads, for each output, the mask with the same name
    images_without_mask = sorted(set(images) - set(masks))
    masks_without_image = sorted(set(masks) - set(images))
    for names, problem in ((images_without_mask, "image(s) without a mask"),
                           (masks_without_image, "mask(s) without an image")):
        if names:
            report.failed(f"{folder}: {len(names)} {problem}, e.g. {', '.join(names[:3])}")

    # Report OK only if this set had no failure
    if report.failures == failures_before:
        report.ok(f"{folder}: {len(images)} images and masks, same names")


def main():
    report = Report()

    # Require both model files, present and not empty
    report.section("Model files")
    for model_file in MODEL_FILES:
        if Path(model_file).is_file() and Path(model_file).stat().st_size > 0:
            report.ok(model_file)
        else:
            report.failed(f"{model_file}: not found or empty", "see the README, 'Model files and data'")

    # Go through each full test set, then its smoke set
    for set_name in [name for dataset in DATASETS for name in (dataset, f"smoke_{dataset}")]:
        report.section(set_name)

        # Check the input data; a missing smoke set is only a warning (only the smoke comparison needs it)
        if set_name.startswith("smoke_") and not data_dir(set_name).is_dir():
            report.warning(f"{data_dir(set_name)}: not found",
                           "build it with: `python3 checks/make_smoke_subsets.py N`")
        else:
            check_test_set(report, set_name, EXPECTED_TEST_IMAGES.get(set_name))

        # Warn about saliency maps of an earlier run: the saliency step would reuse them
        if saliency_output_dir(set_name).exists():
            report.warning(f"{saliency_output_dir(set_name)}: exists (saliency maps of an earlier run)",
                           "a new run would reuse them; rename or delete this folder first")

    # Print the overall result and return the exit code
    print()
    if report.failures == 0:
        print(f"workspace check: OK ({report.warnings} warning(s))")
        return 0
    print(f"workspace check: FAILED ({report.failures} failed check(s), {report.warnings} warning(s); see above)")
    return 1


if __name__ == "__main__":
    run_tool(main)
