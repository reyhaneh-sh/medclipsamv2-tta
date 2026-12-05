# Tests of the transformation types

Unit tests for the types in `../transformations/`. They use small synthetic test images, so they need no
dataset, model or GPU.

## Run

From the repository root, with the conda environment active:

```
python3 -m unittest discover -s test_time_augmentation -v                    # all types
python3 -m unittest discover -s test_time_augmentation -p "test_flip.py" -v  # one type
```

- `transformation_tests.py`: the tests shared by all types. It is not run on its own; each `test_<type>.py` inherits it.
- `test_<type>.py`: the test class of one type: its values to test, its test images and masks, and the check of its
  expected result (rotation and scale: also the check between pixels below).

## Tests

- Every type:
  - `forward` keeps the shape and data type of the image, changes it, and returns it unchanged at `IDENTITY_VALUE`.
  - The copy equals an expected image that the test computes in an independent way.
- Spatial types:
  - The test images and masks include a non-square one, so a mix-up of width and height shows.
  - `inverse` keeps the shape and data type of a mask and keeps the values 0 or 255; rotation and scale also at an
    angle that is not a multiple of 90 degrees and a factor that is not a whole number, which move pixels to positions
    between pixels.
  - Round trip: a mask moved by `forward` and then moved back by `inverse` equals the original mask on the pixels the
    copy covers (the validity mask, `../validity_mask.py`). `round_trip_tolerance` is the allowed share of differing
    pixels (0 = none).

# Tests of the aggregation methods

- `majority_vote`, on masks of a few pixels with stand-in transformation types (so only the voting rule is tested):
  - The value with more votes wins.
  - On equal votes, the pixel keeps the original's value.
  - Pixels a copy does not cover (outside its validity mask, where its mapped-back mask is 0) get no vote from it.
