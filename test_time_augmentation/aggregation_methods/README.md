# Aggregation methods

One file per method in this folder; the file name is the method name. `../aggregate_masks.py` loads the method given by
`--method` and applies it to the masks of each test image. A new method is a new file here with the function below.

## What a method provides

| Name | Meaning |
|---|---|
| `aggregate(masks, transformations)` | the aggregated mask of one test image. `masks` is a list with that image's mask from every copy, the original first and then the transformed copies in the order of `--copy-names`, all in the frame of the original test image, binary (0 or 255) and of the same size and data type. `transformations` gives, in the same order, the transformation of each copy: `None` for the original, otherwise `(transformation, value)`, the type's module in `../transformations/` and its value as text, as `../validity_mask.py` takes them. Returns one mask of the same size and data type, binary (0 or 255) |

## Methods

| Method | Rule |
|---|---|
| `majority_vote` | each pixel takes the value (0 or 255) that most copies give it. Only the copies that cover the pixel (their validity mask) vote on it; on equal votes, the pixel takes the original's value |
