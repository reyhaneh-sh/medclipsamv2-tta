"""Build the smoke subsets data/smoke_<dataset>/ from the full test sets (developers only).

For each dataset, the test image names are sorted in descending order and the first N are kept. Those images
and their masks (same file name) are copied into data/smoke_<dataset>/test_images/ and test_masks/.
Nothing is overwritten.

Run from the repo root: `python3 checks/make_smoke_subsets.py N`
"""
import argparse
import shutil
import sys

from repo_layout import DATASETS, INPUT_FOLDERS, data_dir, image_names, run_tool


def fail(detail):
    print(f"smoke subsets: FAILED ({detail}; nothing was copied)")
    sys.exit(1)


def copy_images(dataset, names):
    """Copy the given test images of a dataset and their masks into data/smoke_<dataset>/."""
    source = data_dir(dataset)
    target = data_dir(f"smoke_{dataset}")
    for folder in INPUT_FOLDERS:
        (target / folder).mkdir(parents=True)
        for name in names:
            shutil.copy2(source / folder / name, target / folder / name)


def main():
    # Read N from the command line
    parser = argparse.ArgumentParser(description="Build data/smoke_<dataset>/ from the full test sets.")
    parser.add_argument("num_images", type=int, help="number of test images per dataset")
    num_images = parser.parse_args().num_images
    if num_images < 3:
        fail("N must be at least 3")

    # Check both datasets before copying: no smoke folder yet, and enough images in the full set
    selections = {}
    for dataset in DATASETS:
        target = data_dir(f"smoke_{dataset}")
        if target.exists():
            fail(f"{target} already exists; rename or delete it first")
        names = sorted(image_names(data_dir(dataset) / "test_images"), reverse=True)
        if len(names) < num_images:
            fail(f"{data_dir(dataset)}/test_images has only {len(names)} images")
        selections[dataset] = names[:num_images]

    # Copy the first N images of each dataset and their masks
    for dataset, names in selections.items():
        copy_images(dataset, names)

    print(f"smoke subsets: OK ({num_images} images + masks each, in data/smoke_<dataset>/)")
    return 0


if __name__ == "__main__":
    run_tool(main)
