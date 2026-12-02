"""Tests of the majority vote aggregation method (test_time_augmentation/aggregation_methods/majority_vote.py).

Each mask is one row of 4 pixels (0 = background, 255 = tumour); each column is a separate case. The first mask is
always the original's, the others are the copies'.

A copy may vote on a pixel only if it covers it: if the copy holds a prediction for that pixel of the original image.
A copy made by a type that only changes pixel values (e.g. brightness) covers every pixel. A copy made by a type that
moves pixels (e.g. translation) does not cover the pixels pushed out of its frame; its validity mask
(test_time_augmentation/validity_mask.py) marks the covered pixels with 255.

The copies use stand-in transformation types with a fixed coverage instead of the real types, so the tests depend
only on the voting rule.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from aggregation_methods import majority_vote

# Stand-in for a type that only changes pixel values: its copies cover all 4 pixels
COVERS_ALL = (SimpleNamespace(SPATIAL=False), "1")

# Stand-in for a type that moves pixels: its validity mask is fixed at 255 255 0 0, so its copies cover only the two
# left pixels (as a copy shifted right by half the image would: the two right pixels fell out of its frame)
COVERS_LEFT_HALF = (SimpleNamespace(SPATIAL=True, inverse=lambda mask, value: np.array([[255, 255, 0, 0]], np.uint8)),
                    "1")


def mask(*values):
    """Return a mask of one row with the given pixel values."""
    return np.array([values], np.uint8)


class TestMajorityVote(unittest.TestCase):

    def test_majority_wins(self):
        # All copies cover every pixel. In each column, 2 of the 3 masks agree, and their value must win, also where
        # the original is outvoted (columns 1 and 2)
        masks = [
            mask( 0,  255,  0,  255),  # original
            mask(255,  0,   0,  255),  # copy 1
            mask(255,  0,  255,  0 ),  # copy 2
        ]
        expected = mask(255, 0, 0, 255)
        result = majority_vote.aggregate(masks, [None, COVERS_ALL, COVERS_ALL])
        np.testing.assert_array_equal(result, expected)

    def test_equal_votes_keep_the_original(self):
        # One copy, covering every pixel, disagrees with the original in columns 1 and 2: 1 vote against 1, so the
        # original's value must stay everywhere
        masks = [
            mask( 0,  255,  0, 255),  # original
            mask(255,  0,   0, 255),  # copy 1
        ]
        expected = masks[0]
        result = majority_vote.aggregate(masks, [None, COVERS_ALL])
        np.testing.assert_array_equal(result, expected)

    def test_uncovered_pixels_do_not_vote(self):
        # Both copies cover only the two left pixels; on the two right pixels their mapped-back masks are 0, as they
        # are in a real run (the segmentation never saw those pixels).
        #   columns 1-2: original + 2 copies vote, tumour wins 2 to 1 -> 255
        #   columns 3-4: only the original votes, its value stays     -> 0, 255
        # If the copies voted on pixels they do not cover, column 4 would be outvoted 2 to 1 and become 0
        masks = [
            mask(255,  0,   0, 255),  # original
            mask(255, 255,  0,  0 ),  # copy 1, covers the left half
            mask( 0,  255,  0,  0 ),  # copy 2, covers the left half
        ]
        expected = mask(255, 255, 0, 255)
        result = majority_vote.aggregate(masks, [None, COVERS_LEFT_HALF, COVERS_LEFT_HALF])
        np.testing.assert_array_equal(result, expected)
