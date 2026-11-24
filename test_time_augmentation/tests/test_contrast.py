"""Tests of the contrast transformation (test_time_augmentation/transformations/contrast.py)."""
import unittest

from tests.transformation_tests import TransformationTests
from transformations import contrast


class TestContrast(TransformationTests, unittest.TestCase):
    transformation = contrast
    values = None

    def test_forward_matches_expected_image(self):
        raise NotImplementedError
