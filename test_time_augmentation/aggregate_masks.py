"""Aggregate the segmentation masks of each test image over the copies of a test-time augmentation run into one mask.

The input is the folder of mapped-back masks of a run (runs/<dataset>/mapped_back): one folder per copy, named after
the copy, holding that copy's segmentation masks in the frame of the original test images, named like the test
images. The copy "original" is always included in the aggregation, as the first mask; --copy-names gives the names of
the transformed copies (at least one), and --types and --values give the transformation type and value of each, in the
same order, so the aggregation method knows how each copy was made (e.g. which pixels of a translated copy lie outside
the image and carry no prediction). Every copy must hold a mask for every test image.

For each test image, its mask is read from every copy (unchanged: same channels and data type), the masks and the
transformations of the copies are passed to the aggregate function of the aggregation method (a file in
test_time_augmentation/aggregation_methods/), and the result is written under the same name, so evaluation/eval.py
finds it by name.

Run from the repo root:
    `python test_time_augmentation/aggregate_masks.py --input runs/<dataset>/mapped_back
    --test-images data/<dataset>/test_images --copy-names <copy> ... --types <type> ... --values <value> ...
    --method <method> --output <new path>`
"""
import argparse
import importlib
import sys
from pathlib import Path

import cv2

# One file per aggregation method and per transformation type; the file name is the method or type name
AGGREGATION_METHODS_FOLDER = Path("test_time_augmentation/aggregation_methods")
TRANSFORMATIONS_FOLDER = Path("test_time_augmentation/transformations")


def module_names(folder):
    """Return the names of the method or type files in the folder, without .py."""
    return sorted(path.stem for path in folder.glob("*.py") if not path.stem.startswith("_"))


def parse_arguments():
    """Return the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True,
                        help="mapped-back masks of the run: one folder per copy, named after the copy")
    parser.add_argument("--test-images", type=Path, required=True,
                        help="test images of the dataset; every copy must hold a mask for each of them")
    parser.add_argument("--copy-names", nargs="+", required=True,
                        help="names of the transformed copies, separated by spaces; the original is always included")
    parser.add_argument("--types", nargs="+", required=True, choices=module_names(TRANSFORMATIONS_FOLDER),
                        help="transformation type of each transformed copy, in the order of --copy-names")
    parser.add_argument("--values", nargs="+", required=True,
                        help="transformation value of each transformed copy, in the order of --copy-names")
    parser.add_argument("--method", required=True, choices=module_names(AGGREGATION_METHODS_FOLDER),
                        help="aggregation method")
    parser.add_argument("--output", type=Path, required=True,
                        help="path to write the aggregated masks; must not exist")
    return parser.parse_args()


def file_names(folder):
    """Return the sorted names of the images or masks in the folder."""
    return sorted(item.name for item in folder.iterdir() if item.is_file())


def main():
    arguments = parse_arguments()

    # Every transformed copy needs its type and value
    if not len(arguments.copy_names) == len(arguments.types) == len(arguments.values):
        sys.exit("FAILED: --copy-names, --types and --values must give the same number of items")

    # The transformation of each copy, in the order of the masks: None for the original
    method = importlib.import_module(f"aggregation_methods.{arguments.method}")
    folders = [arguments.input / copy_name for copy_name in ["original"] + arguments.copy_names]
    transformations = [None] + [
        (importlib.import_module(f"transformations.{type_name}"), value)
        for type_name, value in zip(arguments.types, arguments.values)
    ]

    # Avoid writing an empty output folder if the test images or the masks of a copy are missing
    for folder in [arguments.test_images] + folders:
        if not folder.is_dir():
            sys.exit(f"FAILED: {folder} is not a folder")

    # Every copy must hold a mask for every test image, so no image is aggregated over fewer copies
    names = file_names(arguments.test_images)
    for folder in folders:
        if file_names(folder) != names:
            sys.exit(f"FAILED: the masks in {folder} do not match the test images in {arguments.test_images}")

    # Create the output path; an existing one is never overwritten
    if arguments.output.exists():
        sys.exit(
            f"FAILED: {arguments.output} exists (results are never overwritten). "
            "Remove or rename the folder and try again."
        )
    arguments.output.mkdir(parents=True)

    # Aggregate the masks of every test image and write the result under the same name
    for name in names:
        masks = [cv2.imread(str(folder / name), cv2.IMREAD_UNCHANGED) for folder in folders]

        # cv2.imwrite reports a failed write by returning False
        if not cv2.imwrite(str(arguments.output / name), method.aggregate(masks, transformations)):
            sys.exit(f"FAILED: {arguments.output / name} could not be written")

    print(f"{arguments.method}: {len(names)} masks aggregated over {len(folders)} copies, "
          f"written to {arguments.output}")


if __name__ == "__main__":
    main()
