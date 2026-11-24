"""Translation: shift the image by a fraction of its width and height, in whole pixels, with a black border.

The value is the fraction: positive moves right and down, negative left and up. The shift is round(value x width)
columns and round(value x height) rows, each rounded separately, so an image that is not square moves by a different
number of pixels along each side. Pixels that stay inside the frame keep their values; those pushed out are lost.
"""

SPATIAL = True
IDENTITY_VALUE = "0"


def forward(image, value):
    """Return the image shifted by the value."""
    raise NotImplementedError


def inverse(mask, value):
    """Return the mask shifted back by the same number of pixels."""
    raise NotImplementedError
