"""Tests of the rotation transformation (test_time_augmentation/transformations/rotation.py)."""
import unittest

import numpy as np

from tests.transformation_tests import TransformationTests
from transformations import rotation


class TestRotation(TransformationTests, unittest.TestCase):
    transformation = rotation
    values = ["90"]
    round_trip_tolerance = 0
    expected_images = {
        "90": [
            np.array(
                [[0, 0, 0, 0], [60, 140, 220, 10], [40, 120, 200, 30], [20, 100, 180, 255]],
                dtype=np.uint8,
            ),
            # Turned counter-clockwise about (width / 2, height / 2) = (3, 2): the pixel at column x, row y moves to
            # column y + 1, row 5 - x, so image columns 5 to 2 become rows 0 to 3
            np.array(
                [
                    [0, 6, 16, 26, 36, 0],
                    [0, 5, 15, 25, 35, 0],
                    [0, 4, 14, 24, 34, 0],
                    [0, 3, 13, 23, 33, 0],
                ],
                dtype=np.uint8,
            ),
        ],
    }

    def setUp(self):
        self.images = [
            np.array(
                [[0, 20, 40, 60], [80, 100, 120, 140], [160, 180, 200, 220], [240, 255, 30, 10]],
                dtype=np.uint8,
            ),
            # Not square, so a mix-up of width and height shows: 4 x 6, row r and column c hold 10 r + c + 1
            np.array(
                [
                    [1, 2, 3, 4, 5, 6],
                    [11, 12, 13, 14, 15, 16],
                    [21, 22, 23, 24, 25, 26],
                    [31, 32, 33, 34, 35, 36],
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

    def test_inverse_keeps_mask_binary_at_angle_not_multiple_of_90(self):
        # Unlike a multiple of 90 degrees, any other angle (here 5) moves pixels to positions between pixels, so the
        # mask is resampled
        for mask in self.masks:
            with self.subTest(shape=mask.shape):
                self.assertTrue(np.isin(self.transformation.inverse(mask, "5"), (0, 255)).all())
