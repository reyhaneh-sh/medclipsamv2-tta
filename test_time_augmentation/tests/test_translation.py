"""Tests of the translation transformation (test_time_augmentation/transformations/translation.py)."""
import unittest

from tests.transformation_tests import TransformationTests
from transformations import translation


class TestTranslation(TransformationTests, unittest.TestCase):
    transformation = translation
    values = None
    round_trip_tolerance = None

    def test_forward_matches_expected_image(self):
        raise NotImplementedError
