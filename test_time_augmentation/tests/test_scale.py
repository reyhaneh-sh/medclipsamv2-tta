"""Tests of the scale transformation (test_time_augmentation/transformations/scale.py)."""
import unittest

import numpy as np

from tests.transformation_tests import TransformationTests
from transformations import scale


class TestScale(TransformationTests, unittest.TestCase):
    transformation = scale
    values = ["2"]
    round_trip_tolerance = 0
    
    # fails on the scale .5 since the reverse mapping of the mask is will
    # not be exact (loss of information), but the forward mapping of the image is exact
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
            )
        ],
        "0.5": [
            np.array(
                [
                    [  0,   0,   0,   0,   0],
                    [  0,   0,  10,  20,   0],
                    [  0,  50,  60,  70,   0],
                    [  0, 100, 110, 120,   0],
                    [  0,   0,   0,   0,   0],
                ],
                dtype=np.uint8,
            )
        ]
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
