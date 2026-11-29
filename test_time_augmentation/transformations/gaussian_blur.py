"""Gaussian blur: smooth the image with a Gaussian filter; no pixel moves.

The value is the standard deviation sigma of the filter, in pixels.
"""
import cv2


SPATIAL = False
IDENTITY_VALUE = "0"


def forward(image, value):
    """Return the image blurred with the sigma in the value."""
    sigma = float(value)
    k = int(2 * round(3 * sigma) + 1)  # kernel size, odd and >= 3
    image_blurred = cv2.GaussianBlur(image, (k, k), sigmaX=sigma, sigmaY=sigma)
    return image_blurred
