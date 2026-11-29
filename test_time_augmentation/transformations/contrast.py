"""Contrast: blend the image with its mean grey level; no pixel moves.

The value is the contrast factor (1 = no change, above 1 = more contrast, below 1 = less).
"""
import numpy as np
import cv2

SPATIAL = False
IDENTITY_VALUE = "1"


def forward(image, value):
    """Return the image with its contrast changed by the factor in the value."""
    
    if isinstance(image, (str, bytes)):
        img = cv2.imread(image)
    else:
        img = np.asarray(image)

    dtype = img.dtype
    if np.issubdtype(dtype, np.bool_):
        min_value, max_value = 0, 1
    elif np.issubdtype(dtype, np.integer):
        dtype_range = np.iinfo(dtype)
        min_value, max_value = dtype_range.min, dtype_range.max
    elif np.issubdtype(dtype, np.floating):
        dtype_range = np.finfo(dtype)
        min_value, max_value = 0, dtype_range.max
    else:
        raise TypeError(f"Unsupported image dtype: {dtype}")

    f = float(value)
    m = image.mean()
    contrast_image = np.clip((img - m) * f + m, min_value, max_value).astype(dtype)
    return contrast_image
