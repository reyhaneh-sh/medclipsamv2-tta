"""Flip: mirror the image.

The value is the flip direction: h (left-right), v (up-down) or hv (both).
"""
import cv2

SPATIAL = True
IDENTITY_VALUE = None


def forward(image, value):
    """Return the image flipped as the value says."""
    if value == "h":
        image_flipped = cv2.flip(image, 1)
    elif value == "v":
        image_flipped = cv2.flip(image, 0)
    elif value == "hv":
        image_flipped = cv2.flip(cv2.flip(image, 0), 1)
    else:
        raise ValueError(f"Invalid flip value: {value}. Must be 'h', 'v' or 'hv'.")
    return image_flipped


def inverse(mask, value):
    """Return the mask flipped back."""
    if value == "h":
        mask_flipped = cv2.flip(mask, 1)
    elif value == "v":
        mask_flipped = cv2.flip(mask, 0)
    elif value == "hv":
        mask_flipped = cv2.flip(cv2.flip(mask, 0), 1)
    else:
        raise ValueError(f"Invalid flip value: {value}. Must be 'h', 'v' or 'hv'.")
    return mask_flipped
