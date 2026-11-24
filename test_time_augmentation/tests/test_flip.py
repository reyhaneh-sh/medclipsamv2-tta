"""Tests of the flip transformation (test_time_augmentation/transformations/flip.py)."""
import unittest

from tests.transformation_tests import TransformationTests
from transformations import flip


class TestFlip(TransformationTests, unittest.TestCase):
    transformation = flip
    values = None
    round_trip_tolerance = None

    def test_forward_matches_expected_image(self):
        raise NotImplementedError
