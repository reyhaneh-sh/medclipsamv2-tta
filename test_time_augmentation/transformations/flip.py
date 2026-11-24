"""Flip: mirror the image.

The value is the flip direction: h (left-right), v (up-down) or hv (both).
"""

SPATIAL = True
IDENTITY_VALUE = None


def forward(image, value):
    """Return the image flipped as the value says."""
    raise NotImplementedError


def inverse(mask, value):
    """Return the mask flipped back."""
    raise NotImplementedError
