"""Rotation: rotate the image about its centre, keeping its size; the corners left empty are black.

The value is the angle in degrees (positive = counter-clockwise).
"""

SPATIAL = True
IDENTITY_VALUE = "0"


def forward(image, value):
    """Return the image rotated by the angle in the value."""
    raise NotImplementedError


def inverse(mask, value):
    """Return the mask rotated back by minus the angle."""
    raise NotImplementedError
