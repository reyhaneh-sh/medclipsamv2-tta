"""The validity mask of a transformed copy: which pixels of the original image frame the copy covers."""
import numpy as np


def validity_mask(transformation, shape, value):
    """Return the validity mask of a copy made with this transformation type and value, for images of this shape:
    255 where a pixel of the original image frame is covered by the copy, 0 where it was pushed out of the frame.

    For a spatial type it is the inverse transformation of an all-255 mask (pixels that have no source in the copy
    come back as 0); a type that moves no pixel covers the whole frame."""
    full_mask = np.full(shape[:2], 255, np.uint8)
    if not transformation.SPATIAL:
        return full_mask
    return transformation.inverse(full_mask, value)
