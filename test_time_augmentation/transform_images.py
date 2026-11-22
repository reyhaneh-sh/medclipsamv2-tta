"""Transform every test image with one transformation type, or map the masks segmented on the transformed images back
to the frame of the original test images (--inverse).

Each image or mask is read unchanged (same channels and data type), passed through the forward or inverse function of
the transformation type (a file in test_time_augmentation/transformations/) and written under the same name, so the
zeroshot stages and evaluation/eval.py find it by name as they do for the original test images.

For non-spatial types the masks are already in the original frame: --inverse then makes the
output a link to the input instead of a second copy.

Run from the repo root:
    `python test_time_augmentation/transform_images.py --input <path> --output <new path> --type <type> --value <value>`
Add `--inverse` to map segmentation masks back.
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import cv2

# One file per transformation type; the file name is the type name
TRANSFORMATIONS_FOLDER = Path("test_time_augmentation/transformations")


def parse_arguments():
    """Return the command-line arguments."""
    types = sorted(path.stem for path in TRANSFORMATIONS_FOLDER.glob("*.py") if not path.stem.startswith("_"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True,
                        help="test images to transform (with --inverse: segmentation masks to map back)")
    parser.add_argument("--output", type=Path, required=True,
                        help="path to write the transformed images or masks; must not exist")
    parser.add_argument("--type", required=True, choices=types, help="transformation type")
    parser.add_argument("--value", required=True, help="transformation value, in the form the type expects")
    parser.add_argument("--inverse", action="store_true", help="map segmentation masks back")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    transformation = importlib.import_module(f"transformations.{arguments.type}")

    # Avoid writing an empty output folder if the input is missing
    if not arguments.input.is_dir():
        sys.exit(f"FAILED: {arguments.input} is not a folder")

    # Create the output path; an existing one is never overwritten
    if arguments.output.exists():
        sys.exit(
            f"FAILED: {arguments.output} exists (results are never overwritten). "
            "Remove or rename the folder and try again."
        )

    # Map back for non-spatial types: the masks are already in the original frame, so link to them
    if arguments.inverse and not transformation.SPATIAL:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.symlink_to(os.path.relpath(arguments.input, arguments.output.parent), target_is_directory=True)
        print(f"{arguments.type} {arguments.value} (inverse): non-spatial type; the masks are already in the original "
              f"frame; {arguments.output} links to {arguments.input}")
        return

    transform = transformation.inverse if arguments.inverse else transformation.forward
    arguments.output.mkdir(parents=True)

    # Transform every image (or mask) and write it under the same name
    names = sorted(item.name for item in arguments.input.iterdir() if item.is_file())
    for name in names:
        image = cv2.imread(str(arguments.input / name), cv2.IMREAD_UNCHANGED)

        # cv2.imwrite reports a failed write by returning False
        if not cv2.imwrite(str(arguments.output / name), transform(image, arguments.value)):
            sys.exit(f"FAILED: {arguments.output / name} could not be written")

    direction = "inverse" if arguments.inverse else "forward"
    print(f"{arguments.type} {arguments.value} ({direction}): {len(names)} images written to {arguments.output}")


if __name__ == "__main__":
    main()
