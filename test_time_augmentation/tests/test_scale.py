"""Tests of the scale transformation (test_time_augmentation/transformations/scale.py)."""
import unittest

from tests.transformation_tests import TransformationTests
from transformations import scale


class TestScale(TransformationTests, unittest.TestCase):
    transformation = scale
    values = None
    round_trip_tolerance = None

    def test_forward_matches_expected_image(self):
        raise NotImplementedError
