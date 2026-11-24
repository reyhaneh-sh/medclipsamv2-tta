"""Contrast: blend the image with its mean grey level; no pixel moves.

The value is the contrast factor (1 = no change, above 1 = more contrast, below 1 = less).
"""

SPATIAL = False
IDENTITY_VALUE = "1"


def forward(image, value):
    """Return the image with its contrast changed by the factor in the value."""
    raise NotImplementedError
