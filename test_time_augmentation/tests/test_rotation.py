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
            )
        ],
    }

    def setUp(self):
        self.images = [
            np.array(
                [[0, 20, 40, 60], [80, 100, 120, 140], [160, 180, 200, 220], [240, 255, 30, 10]],
                dtype=np.uint8,
            )
        ]
        self.masks = [
            np.array(
                [[0, 0, 0, 0], [0, 255, 255, 0], [0, 255, 255, 0], [0, 0, 0, 0]],
                dtype=np.uint8,
            )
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
