"""Scale: zoom the image about its centre, keeping its size; where the zoomed image does not cover the frame, black.

The value is the zoom factor (1 = no change, above 1 = enlarge, below 1 = shrink).
"""

SPATIAL = True
IDENTITY_VALUE = "1"


def forward(image, value):
    """Return the image zoomed by the factor in the value."""
    raise NotImplementedError


def inverse(mask, value):
    """Return the mask zoomed back by the inverse factor."""
    raise NotImplementedError
