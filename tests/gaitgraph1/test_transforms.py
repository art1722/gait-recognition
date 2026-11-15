import unittest
import numpy as np
from gaitrec.gaitgraph1.transforms import (
    GaitGraph2StylePadSequence,
    SafeRandomSelectSequence,
    SafeSelectSequenceCenter,
)


class TransformTests(unittest.TestCase):
    def test_center_crop_is_exact_and_does_not_mutate(self):
        data = np.arange(100 * 17 * 3, dtype=np.float32).reshape(100, 17, 3)
        result = SafeSelectSequenceCenter(60)(data)
        np.testing.assert_array_equal(result, data[20:80])
        result[:] = -1
        self.assertGreater(data[20].min(), 0)

    def test_padding_short_lengths_and_single_frame(self):
        for length in (1, 2, 3, 17, 59, 60, 61):
            with self.subTest(length=length):
                data = np.ones((length, 17, 3), dtype=np.float32)
                result = GaitGraph2StylePadSequence(60)(data)
                self.assertEqual(result.shape, (max(length, 60), 17, 3))
                np.testing.assert_array_equal(result, np.ones_like(result))
                self.assertFalse(np.shares_memory(data, result))

    def test_reflection_values(self):
        data = np.arange(59, dtype=np.float32)[:, None, None] * np.ones(
            (1, 17, 3), np.float32
        )
        out = GaitGraph2StylePadSequence(60)(data)
        # Existing adapter has no prefix for T=59 and appends the penultimate frame.
        np.testing.assert_array_equal(out[:, 0, 0], np.r_[np.arange(59), 57])

    def test_empty_and_short_crop_fail(self):
        with self.assertRaises(ValueError):
            GaitGraph2StylePadSequence(60)(np.empty((0, 17, 3)))
        for transform in (SafeSelectSequenceCenter(60), SafeRandomSelectSequence(60)):
            with self.assertRaises(ValueError):
                transform(np.zeros((59, 17, 3)))

    def test_random_crop_is_contiguous_and_includes_last_start(self):
        from unittest.mock import patch

        data = np.arange(61 * 17 * 3).reshape(61, 17, 3)
        with patch("numpy.random.randint", return_value=1) as random:
            result = SafeRandomSelectSequence(60)(data)
            random.assert_called_once_with(0, 2)
        np.testing.assert_array_equal(result, data[1:61])
