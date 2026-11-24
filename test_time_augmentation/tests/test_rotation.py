"""Tests of the rotation transformation (test_time_augmentation/transformations/rotation.py)."""
import unittest

from tests.transformation_tests import TransformationTests
from transformations import rotation


class TestRotation(TransformationTests, unittest.TestCase):
    transformation = rotation
    values = None
    round_trip_tolerance = None

    def test_forward_matches_expected_image(self):
        raise NotImplementedError
