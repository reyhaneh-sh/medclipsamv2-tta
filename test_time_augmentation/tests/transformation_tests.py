"""Tests every transformation type must pass, regardless of its algorithm.

A type's test class (tests/test_<type>.py) inherits TransformationTests together with unittest.TestCase, sets the
attributes described below and adds its own test of the expected forward result. The tests of masks mapped back run
only for spatial types.
"""
from pathlib import Path

import cv2
import numpy as np

from validity_mask import validity_mask

# The phantom set: test images and masks in the layout of the datasets (<dataset>/test_images, <dataset>/test_masks)
PHANTOM_SET_FOLDER = Path("data/phantom_set")


def read_phantoms(folder_name):
    """Return the phantom test images ("test_images") or test masks ("test_masks") of every dataset in the phantom set,
    read unchanged: a list of NumPy arrays."""
    paths = sorted(PHANTOM_SET_FOLDER.glob(f"*/{folder_name}/*.png"))
    if not paths:
        raise FileNotFoundError(f"no PNG files in {PHANTOM_SET_FOLDER}/<dataset>/{folder_name}")
    return [cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in paths]


class TransformationTests:
    """Tests shared by every transformation type.

    Attributes set by each type's test class:
      transformation: the type's module (test_time_augmentation/transformations/<type>.py)
      values: the transformation values to test, as text
      round_trip_tolerance: spatial types only; the largest share of valid mask pixels that may differ after forward
                            then inverse (0 = exact)
    """
    transformation = None
    values = None
    round_trip_tolerance = None

    def setUp(self):
        self.images = read_phantoms("test_images")
        self.masks = read_phantoms("test_masks")

    def skip_unless_spatial(self):
        if not self.transformation.SPATIAL:
            self.skipTest("only for spatial types: masks are not mapped back")

    # Tests for every type

    def test_forward_preserves_shape_and_dtype(self):
        for value in self.values:
            for image in self.images:
                with self.subTest(value=value, shape=image.shape):
                    copy = self.transformation.forward(image, value)
                    self.assertEqual(copy.shape, image.shape)
                    self.assertEqual(copy.dtype, image.dtype)

    def test_forward_changes_image(self):
        for value in self.values:
            for image in self.images:
                with self.subTest(value=value, shape=image.shape):
                    self.assertFalse(np.array_equal(self.transformation.forward(image, value), image))

    def test_identity_value_returns_input_unchanged(self):
        identity_value = self.transformation.IDENTITY_VALUE
        if identity_value is None:
            self.skipTest("the type has no identity value")
        for image in self.images:
            with self.subTest(shape=image.shape):
                np.testing.assert_array_equal(self.transformation.forward(image, identity_value), image)
        if self.transformation.SPATIAL:
            for mask in self.masks:
                with self.subTest(shape=mask.shape):
                    np.testing.assert_array_equal(self.transformation.inverse(mask, identity_value), mask)

    # Tests for spatial types only (their inverse maps masks back to the original image frame)

    def test_inverse_preserves_shape_and_dtype(self):
        self.skip_unless_spatial()
        for value in self.values:
            for mask in self.masks:
                with self.subTest(value=value, shape=mask.shape):
                    mapped_back = self.transformation.inverse(mask, value)
                    self.assertEqual(mapped_back.shape, mask.shape)
                    self.assertEqual(mapped_back.dtype, mask.dtype)

    def test_inverse_keeps_mask_binary(self):
        self.skip_unless_spatial()
        for value in self.values:
            for mask in self.masks:
                with self.subTest(value=value, shape=mask.shape):
                    self.assertTrue(np.isin(self.transformation.inverse(mask, value), (0, 255)).all())

    def test_round_trip_restores_mask_within_validity_mask(self):
        self.skip_unless_spatial()
        for value in self.values:
            for mask in self.masks:
                with self.subTest(value=value, shape=mask.shape):
                    # Make the mask of the copy binary, as a segmentation of the copy would be
                    copy_mask = np.where(self.transformation.forward(mask, value) >= 128, 255, 0).astype(np.uint8)
                    mapped_back = self.transformation.inverse(copy_mask, value)

                    # Compare only the pixels the copy covers
                    valid = validity_mask(self.transformation, mask.shape, value) == 255
                    differing_share = np.mean(mapped_back[valid] != mask[valid])
                    self.assertLessEqual(differing_share, self.round_trip_tolerance)
