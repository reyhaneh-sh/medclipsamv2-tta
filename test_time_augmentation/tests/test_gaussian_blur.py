"""Tests of the Gaussian blur transformation (test_time_augmentation/transformations/gaussian_blur.py)."""
import unittest

import numpy as np

from tests.transformation_tests import TransformationTests
from transformations import gaussian_blur


class TestGaussianBlur(TransformationTests, unittest.TestCase):
    transformation = gaussian_blur
    values = ["0.5", "1.0"]
    
    # should be a Gaussian blur with the given sigma, but we clamp to the valid range for each dtype
    # guassian pixel = sum of (pixel * gaussian kernel) / sum of gaussian kernel
    # a bit more complicated to generate expected images for gaussian blur, the values where determined by running the gaussian blur transformation on the images and saving the results
    expected_images = {
        "0.5": [
            np.array([[11, 42, 11], [42, 159, 42], [11, 42, 11]], dtype=np.uint8),
            np.array(
                [[2971, 10983, 2971], [10983, 40598, 10983], [2971, 10983, 2971]],
                dtype=np.uint16,
            ),
            np.array(
                [
                    [0.045327067375183105, 0.16757448017597198, 0.045327067375183105],
                    [0.16757448017597198, 0.6195240020751953, 0.16757448017597198],
                    [0.045327067375183105, 0.16757448017597198, 0.045327067375183105],
                ],
                dtype=np.float32,
            ),
        ],
        "1.0": [
            np.array([[62, 64, 62], [64, 66, 64], [62, 64, 62]], dtype=np.uint8),
            np.array(
                [[15925, 16380, 15925], [16380, 16849, 16380], [15925, 16380, 15925]],
                dtype=np.uint16,
            ),
            np.array(
                [
                    [0.24298839271068573, 0.249950110912323, 0.24298839271068573],
                    [0.249950110912323, 0.2571113109588623, 0.249950110912323],
                    [0.24298839271068573, 0.249950110912323, 0.24298839271068573],
                ],
                dtype=np.float32,
            ),
        ],
    }

    def setUp(self):
        self.images = [
            np.array([[0, 0, 0], [0, 255, 0], [0, 0, 0]], dtype=np.uint8),
            np.array([[0, 0, 0], [0, 65535, 0], [0, 0, 0]], dtype=np.uint16),
            np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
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
