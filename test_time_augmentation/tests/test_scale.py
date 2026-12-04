"""Tests of the scale transformation (test_time_augmentation/transformations/scale.py)."""
import unittest

import numpy as np

from tests.transformation_tests import TransformationTests
from transformations import scale


class TestScale(TransformationTests, unittest.TestCase):
    transformation = scale
    values = ["2"]
    round_trip_tolerance = 0

    expected_images = {
        "2": [
            np.array(
                [
                    [ 30,  33,  35,  38,  40],
                    [ 43,  45,  48,  50,  53],
                    [ 55,  58,  60,  63,  65],
                    [ 68,  70,  73,  75,  78],
                    [ 80,  83,  85,  88,  90],
                ],
                dtype=np.uint8,
            ),
            # Enlarged 2 times about (width // 2, height // 2) = (3, 2): column x, row y of the copy shows the image at
            # column 1.5 + x / 2, row 1 + y / 2, where the grey level 20 r + 4 c is 26 + 2 x + 10 y
            np.array(
                [
                    [26, 28, 30, 32, 34, 36],
                    [36, 38, 40, 42, 44, 46],
                    [46, 48, 50, 52, 54, 56],
                    [56, 58, 60, 62, 64, 66],
                ],
                dtype=np.uint8,
            ),
        ],
    }

    def setUp(self):
        self.images = [
            np.array(
                [[0, 5, 10, 15, 20], 
                 [25, 30, 35, 40, 45], 
                 [50, 55, 60, 65, 70], 
                 [75, 80, 85, 90, 95], 
                 [100, 105, 110, 115, 120]],
                dtype=np.uint8,
            ),
            # Not square, so a mix-up of width and height shows: 4 x 6, row r and column c hold 20 r + 4 c
            np.array(
                [
                    [0, 4, 8, 12, 16, 20],
                    [20, 24, 28, 32, 36, 40],
                    [40, 44, 48, 52, 56, 60],
                    [60, 64, 68, 72, 76, 80],
                ],
                dtype=np.uint8,
            ),
        ]
        self.masks = [
            np.array(
                [[0, 0, 0, 0], [0, 255, 255, 0], [0, 255, 255, 0], [0, 0, 0, 0]],
                dtype=np.uint8,
            ),
            # Not square, so a mix-up of width and height shows
            np.array(
                [[0, 0, 0, 0, 0, 0], [0, 255, 255, 255, 0, 0], [0, 255, 255, 255, 0, 0], [0, 0, 0, 0, 0, 0]],
                dtype=np.uint8,
            ),
        ]

    def test_forward_matches_expected_image(self):
        for value in self.values:
            expected_images = self.expected_images[value]
            self.assertEqual(len(self.images), len(expected_images))
            for image, expected in zip(self.images, expected_images):
                with self.subTest(value=value, dtype=image.dtype, shape=image.shape):
                    np.testing.assert_array_equal(
                        self.transformation.forward(image, value),
                        expected,
                    )

    def test_inverse_keeps_mask_binary_at_fractional_factor(self):
        # Unlike a whole-number factor such as 2, a fractional one (here 1.05) moves pixels to positions between
        # pixels, so the mask is resampled
        for mask in self.masks:
            with self.subTest(shape=mask.shape):
                self.assertTrue(np.isin(self.transformation.inverse(mask, "1.05"), (0, 255)).all())
