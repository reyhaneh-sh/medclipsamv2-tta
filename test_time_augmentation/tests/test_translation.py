"""Tests of the translation transformation (test_time_augmentation/transformations/translation.py)."""
import unittest

import numpy as np

from tests.transformation_tests import TransformationTests
from transformations import translation


class TestTranslation(TransformationTests, unittest.TestCase):
    transformation = translation
    values = ["0.25", "-0.25"]
    round_trip_tolerance = 0
    expected_images = {
        "0.25": [
            np.array(
                [[0, 0, 0, 0], [0, 0, 20, 40], [0, 80, 100, 120], [0, 160, 180, 200]],
                dtype=np.uint8,
            ),
            # 2 columns right (0.25 x width 8) and 1 row down (0.25 x height 4)
            np.array(
                [
                    [0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 1, 2, 3, 4, 5, 6],
                    [0, 0, 11, 12, 13, 14, 15, 16],
                    [0, 0, 21, 22, 23, 24, 25, 26],
                ],
                dtype=np.uint8,
            ),
        ],
        "-0.25": [
            np.array(
                [[100, 120, 140, 0], [180, 200, 220, 0], [255, 30, 10, 0], [0, 0, 0, 0]],
                dtype=np.uint8,
            ),
            # 2 columns left and 1 row up
            np.array(
                [
                    [13, 14, 15, 16, 17, 18, 0, 0],
                    [23, 24, 25, 26, 27, 28, 0, 0],
                    [33, 34, 35, 36, 37, 38, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0],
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
            # Not square, so a mix-up of width and height shows: 4 x 8, row r and column c hold 10 r + c + 1
            np.array(
                [
                    [1, 2, 3, 4, 5, 6, 7, 8],
                    [11, 12, 13, 14, 15, 16, 17, 18],
                    [21, 22, 23, 24, 25, 26, 27, 28],
                    [31, 32, 33, 34, 35, 36, 37, 38],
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
