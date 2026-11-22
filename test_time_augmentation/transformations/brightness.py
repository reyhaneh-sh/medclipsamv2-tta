"""Brightness: multiply every pixel value by a factor; no pixel moves.

The value is the brightness factor (1 = no change, above 1 = brighter, below 1 = darker).
"""

SPATIAL = False
IDENTITY_VALUE = "1"


def forward(image, value):
    """Return the image with its brightness changed by the factor in the value."""
    raise NotImplementedError
