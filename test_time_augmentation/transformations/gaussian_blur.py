"""Gaussian blur: smooth the image with a Gaussian filter; no pixel moves.

The value is the standard deviation sigma of the filter, in pixels.
"""

SPATIAL = False
IDENTITY_VALUE = "0"


def forward(image, value):
    """Return the image blurred with the sigma in the value."""
    raise NotImplementedError
