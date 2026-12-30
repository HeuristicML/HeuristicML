import unittest
import numpy as np
from diagnose import reassign


class Reassignment(unittest.TestCase):
    def test_one_switch_and_partial_last_block(self):
        refs = np.arange(14, dtype=float).reshape(2, 7)
        y = refs.copy()
        y[:, 3:] = refs[::-1, 3:]
        np.testing.assert_array_equal(reassign(refs, y, 3), refs)
        self.assertFalse(np.array_equal(y, refs))
        np.testing.assert_array_equal(reassign(refs, refs, 8), refs)

    def test_never_increases_block_squared_error(self):
        rng = np.random.default_rng(29)
        refs = rng.normal(size=(2, 115))
        y = rng.normal(size=(2, 115))
        out = reassign(refs, y, 11)
        for i in range(0, 115, 11):
            direct, swapped, estimated = [
                ((a-refs)[:, i:i+11]**2).sum() for a in [y, y[::-1], out]]
            self.assertAlmostEqual(estimated, min(direct, swapped))
