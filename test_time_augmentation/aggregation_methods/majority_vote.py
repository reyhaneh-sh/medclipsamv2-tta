"""Majority vote: each pixel of the aggregated mask is tumour (255) if more copies mark it as tumour than as
background (0), and background if more copies mark it as background.

If the votes are equal, the pixel takes the value of the original.

Only the copies that cover a pixel vote on it. A copy covers a pixel if the pixel is inside the copy's validity mask
(test_time_augmentation/validity_mask.py), i.e. the copy has a prediction for it: e.g. a translated copy has no
prediction for the strip of the image that the translation moved outside the frame. The original covers every pixel,
so every pixel has at least one vote.
"""
import numpy as np

from validity_mask import validity_mask


def aggregate(masks, transformations):
    """Return the majority vote of the masks, over only the copies that saw each pixel."""
    original = masks[0]

    # Count, for each pixel, the votes for tumour and for background, from the copies that cover it
    tumour_votes = np.zeros(original.shape, np.int32)
    background_votes = np.zeros(original.shape, np.int32)
    for mask, transformation in zip(masks, transformations):
        if transformation is None:  # the original covers every pixel
            covered = np.ones(original.shape, bool)
        else:
            transformation_type, value = transformation
            covered = validity_mask(transformation_type, original.shape, value) == 255
        tumour_votes += covered & (mask == 255)
        background_votes += covered & (mask == 0)

    # Tumour where it has more votes, background where background has more, the original's value on equal votes
    aggregated = np.where(tumour_votes > background_votes, 255, 0)
    aggregated = np.where(tumour_votes == background_votes, original, aggregated)
    return aggregated.astype(original.dtype)
