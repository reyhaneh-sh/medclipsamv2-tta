# Transformation types

One file per type in this folder; the file name is the type name. `../transform_images.py` loads the type given by
`--type` and applies it with `--value`. A new type is a new file here with the names below.

## What a type provides

| Name | Meaning |
|---|---|
| `SPATIAL` | `True` if the type moves pixels, so masks segmented on a copy are mapped back with `inverse`; `False` if it changes only pixel values, so the masks are already in the original image frame |
| `IDENTITY_VALUE` | the value, as text, at which the image stays unchanged; `None` if there is none |
| `forward(image, value)` | the transformed copy of a test image: same size, channels and data type |
| `inverse(mask, value)` | spatial types only; maps a mask back to the original frame: same size and data type, binary (0 or 255), pixels without a source in the copy set to 0 |

Values are text: they come from the command line and name the copy (`translation_0.04`).

## Types and their values

| Type | Value | Identity value | Spatial |
|---|---|---|---|
| `flip` | direction: `h` (left-right), `v` (up-down) or `hv` (both) | none | yes |
| `rotation` | angle in degrees, positive = counter-clockwise; about the centre, size kept, empty corners black | `0` | yes |
| `translation` | fraction of the width and height, positive = right and down; each shift rounded to whole pixels separately; black border | `0` | yes |
| `scale` | zoom factor about the centre, size kept; above 1 enlarges, below 1 shrinks; uncovered area black | `1` | yes |
| `contrast` | factor for blending with the mean grey level; above 1 more contrast, below 1 less | `1` | no |
| `brightness` | factor multiplying every pixel value; above 1 brighter, below 1 darker | `1` | no |
| `gaussian_blur` | standard deviation sigma of the Gaussian filter, in pixels | `0` | no |
