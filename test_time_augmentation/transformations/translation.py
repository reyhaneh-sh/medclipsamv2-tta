"""Translation: shift the image by a fraction of its width and height, in whole pixels, with a black border.

The value is the fraction: positive moves right and down, negative left and up. The shift is round(value x width)
columns and round(value x height) rows, each rounded separately, so an image that is not square moves by a different
number of pixels along each side. Pixels that stay inside the frame keep their values; those pushed out are lost.
"""
import cv2
import numpy as np

SPATIAL = True
IDENTITY_VALUE = "0"


def forward(image, value):
    """Return the image translated by the value."""
    tx, ty = _px(image, value)
    h, w = image.shape[:2]
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    image_translated = cv2.warpAffine(image, M, (w, h))
    return image_translated


def inverse(mask, value):
    """Return the mask translated back by the same number of pixels."""
    tx, ty = _px(mask, value)
    h, w = mask.shape[:2]
    M = np.float32([[1, 0, -tx], [0, 1, -ty]])
    mask_translated = cv2.warpAffine(mask, M, (w, h))
    return mask_translated

def _px(image, value):
    """Return the number of pixels to shift in x and y, given the fraction value."""
    h, w = image.shape[:2]
    parts = str(value).split(",")
    fx = float(parts[0])
    fy = float(parts[1]) if len(parts) > 1 else fx
    return round(fx * w), round(fy * h)
