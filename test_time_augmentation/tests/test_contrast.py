"""Tests of the contrast transformation (test_time_augmentation/transformations/contrast.py)."""
import unittest

import numpy as np

from tests.transformation_tests import TransformationTests
from transformations import contrast


class TestContrast(TransformationTests, unittest.TestCase):
    transformation = contrast
    values = ["0.5", "1.5"]

    # should be (pixel - mean) * value + mean, but we clamp to the valid range for each dtype
    expected_images = {
        "0.5": [
            np.array([[55, 87, 119, 183]], dtype=np.uint8),
            np.array([[[75, 115, 165], [95, 145, 185]]], dtype=np.uint8),
            np.array([[15625, 25125, 35125, 45125]], dtype=np.uint16),
            np.array([[[0.25, 0.375, 0.5], [0.5, 0.625, 0.75]]], dtype=np.float32),
        ],
        "1.5": [
            np.array([[0, 40, 136, 255]], dtype=np.uint8),
            np.array([[[0, 85, 235], [25, 175, 255]]], dtype=np.uint8),
            np.array([[0, 14875, 44875, 65535]], dtype=np.uint16),
            np.array([[[0.0, 0.125, 0.5], [0.5, 0.875, 1.25]]], dtype=np.float32),
        ],
    }

    def setUp(self):
        self.images = [
            np.array([[0, 64, 128, 255]], dtype=np.uint8), # mean = 111.75
            np.array([[[20, 100, 200], [60, 160, 240]]], dtype=np.uint8), # mean = 130
            np.array([[1000, 20000, 40000, 60000]], dtype=np.uint16), # mean = 30250.0
            np.array([[[0.0, 0.25, 0.5], [0.5, 0.75, 1.0]]], dtype=np.float32), # mean = 0.5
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
