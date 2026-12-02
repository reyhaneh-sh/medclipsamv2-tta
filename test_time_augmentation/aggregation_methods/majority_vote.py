"""Majority vote: each pixel of the aggregated mask is tumour (255) if more copies mark it as tumour than as
background (0), and background if more copies mark it as background.

If the votes are equal, the pixel takes the value of the original.

Only the copies that cover a pixel vote on it. A copy covers a pixel if the pixel is inside the copy's validity mask
(test_time_augmentation/validity_mask.py), i.e. the copy has a prediction for it: e.g. a translated copy has no
prediction for the strip of the image that the translation moved outside the frame. The original covers every pixel,
so every pixel has at least one vote.
"""


def aggregate(masks, transformations):
    """Return the majority vote of the masks, over only the copies that saw each pixel."""
    raise NotImplementedError
