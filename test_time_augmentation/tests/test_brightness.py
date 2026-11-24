"""Tests of the brightness transformation (test_time_augmentation/transformations/brightness.py)."""
import unittest

from tests.transformation_tests import TransformationTests
from transformations import brightness


class TestBrightness(TransformationTests, unittest.TestCase):
    transformation = brightness
    values = None

    def test_forward_matches_expected_image(self):
        raise NotImplementedError
