"""Tests of the brightness transformation (test_time_augmentation/transformations/brightness.py)."""
import unittest

import numpy as np

from tests.transformation_tests import TransformationTests
from transformations import brightness


class TestBrightness(TransformationTests, unittest.TestCase):
    transformation = brightness
    values = ["0.5", "1.5"]

    # should be pixel * value, but we clamp to the valid range for each dtype
    expected_images = {
        "0.5": [
            np.array([[0, 32, 64, 127]], dtype=np.uint8),
            np.array([[[10, 50, 100], [30, 80, 120]]], dtype=np.uint8),
            np.array([[500, 10000, 20000, 30000]], dtype=np.uint16),
            np.array([[[0.05, 0.125, 0.25], [0.2, 0.375, 0.5]]], dtype=np.float32),
        ],
        "1.5": [
            np.array([[0, 96, 192, 255]], dtype=np.uint8),
            np.array([[[30, 150, 255], [90, 240, 255]]], dtype=np.uint8),
            np.array([[1500, 30000, 60000, 65535]], dtype=np.uint16),
            np.array([[[0.15, 0.375, 0.75], [0.6, 1.125, 1.5]]], dtype=np.float32),
        ],
    }

    def setUp(self):
        self.images = [
            np.array([[0, 64, 128, 255]], dtype=np.uint8),
            np.array([[[20, 100, 200], [60, 160, 240]]], dtype=np.uint8),
            np.array([[1000, 20000, 40000, 60000]], dtype=np.uint16),
            np.array([[[0.1, 0.25, 0.5], [0.4, 0.75, 1.0]]], dtype=np.float32),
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
