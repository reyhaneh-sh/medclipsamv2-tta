"""Rotation: rotate the image about its centre, keeping its size; the corners left empty are black.

The value is the angle in degrees (positive = counter-clockwise).
"""
import cv2

SPATIAL = True
IDENTITY_VALUE = "0"


def forward(image, value):
    """Return the image rotated by the angle in the value."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(value), 1)
    image_rot = cv2.warpAffine(image, M, (w, h))
    return image_rot


def inverse(mask, value):
    """Return the mask rotated back by minus the angle; nearest-neighbour sampling keeps it binary (0 or 255)."""
    h, w = mask.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -float(value), 1)
    mask_rot = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    return mask_rot
