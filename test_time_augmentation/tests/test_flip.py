"""Tests of the flip transformation (test_time_augmentation/transformations/flip.py)."""
import unittest

import numpy as np

from tests.transformation_tests import TransformationTests
from transformations import flip


class TestFlip(TransformationTests, unittest.TestCase):
    transformation = flip
    values = ["h", "v", "hv"]
    round_trip_tolerance = 0
    expected_images = {
        "h": [
            np.array([[3, 2, 1], [6, 5, 4]], dtype=np.uint8),
            np.array(
                [
                    [[6, 7, 8], [3, 4, 5], [0, 1, 2]],
                    [[15, 16, 17], [12, 13, 14], [9, 10, 11]],
                ],
                dtype=np.uint8,
            ),
            np.array([[40000, 20000, 1000], [60000, 50000, 3000]], dtype=np.uint16),
            np.array([[0.5, 0.25, 0.0], [1.0, 0.75, 0.5]], dtype=np.float32),
        ],
        "v": [
            np.array([[4, 5, 6], [1, 2, 3]], dtype=np.uint8),
            np.array(
                [
                    [[9, 10, 11], [12, 13, 14], [15, 16, 17]],
                    [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
                ],
                dtype=np.uint8,
            ),
            np.array([[3000, 50000, 60000], [1000, 20000, 40000]], dtype=np.uint16),
            np.array([[0.5, 0.75, 1.0], [0.0, 0.25, 0.5]], dtype=np.float32),
        ],
        "hv": [
            np.array([[6, 5, 4], [3, 2, 1]], dtype=np.uint8),
            np.array(
                [
                    [[15, 16, 17], [12, 13, 14], [9, 10, 11]],
                    [[6, 7, 8], [3, 4, 5], [0, 1, 2]],
                ],
                dtype=np.uint8,
            ),
            np.array([[60000, 50000, 3000], [40000, 20000, 1000]], dtype=np.uint16),
            np.array([[1.0, 0.75, 0.5], [0.5, 0.25, 0.0]], dtype=np.float32),
        ],
    }

    def setUp(self):
        self.images = [
            np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8),
            np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
            np.array([[1000, 20000, 40000], [3000, 50000, 60000]], dtype=np.uint16),
            np.array([[0.0, 0.25, 0.5], [0.5, 0.75, 1.0]], dtype=np.float32),
        ]
        self.masks = [
            np.array([[0, 255, 0], [255, 0, 255]], dtype=np.uint8),
            np.array([[255, 0, 255], [0, 255, 0]], dtype=np.uint8),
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
