"""Tests of the Gaussian blur transformation (test_time_augmentation/transformations/gaussian_blur.py)."""
import unittest

from tests.transformation_tests import TransformationTests
from transformations import gaussian_blur


class TestGaussianBlur(TransformationTests, unittest.TestCase):
    transformation = gaussian_blur
    values = None

    def test_forward_matches_expected_image(self):
        raise NotImplementedError
