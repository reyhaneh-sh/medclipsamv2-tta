"""Scale: zoom the image about its centre, keeping its size; where the zoomed image does not cover the frame, black.

The value is the zoom factor (1 = no change, above 1 = enlarge, below 1 = shrink).
"""
import cv2

SPATIAL = True
IDENTITY_VALUE = "1"


def forward(image, value):
    """Return the image scaled by the factor in the value."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 0, float(value))
    image_scaled = cv2.warpAffine(image, M, (w, h))
    return image_scaled


def inverse(mask, value):
    """Return the mask scaled back by the inverse factor; nearest-neighbour sampling keeps it binary (0 or 255)."""
    h, w = mask.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 0, 1.0/float(value))
    mask_scaled = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    return mask_scaled