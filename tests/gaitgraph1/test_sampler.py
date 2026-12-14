import random
import unittest
from collections import Counter

from gaitrec.gaitgraph1.data import FixedIdentityBalancedBatchSampler


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.samples = [{"subject": f"{s:03d}"} for s in range(1, 20) for _ in range(8)]

    def test_fixed_composition_and_no_global_rng_change(self):
        state = random.getstate()
        sampler = FixedIdentityBalancedBatchSampler(self.samples, 15, 4, 16, 10000)
        self.assertEqual(state, random.getstate())
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        self.assertEqual(len(first), 16)
        for batch in first:
            counts = Counter(self.samples[i]["subject"] for i in batch)
            self.assertEqual(len(counts), 15)
            self.assertEqual(set(counts.values()), {4})
            self.assertEqual(len(set(batch)), 60)
        first[0].clear()
        self.assertEqual(len(list(sampler)[0]), 60)

    def test_full_identity_pool_and_seed(self):
        a = list(FixedIdentityBalancedBatchSampler(self.samples, 19, 4, 3, 1))
        b = list(FixedIdentityBalancedBatchSampler(self.samples, 19, 4, 3, 1))
        c = list(FixedIdentityBalancedBatchSampler(self.samples, 19, 4, 3, 2))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len({self.samples[i]["subject"] for i in a[0]}), 19)

    def test_insufficient_identities_or_clips(self):
        with self.assertRaises(ValueError):
            FixedIdentityBalancedBatchSampler(self.samples, 20, 4, 2, 0)
        with self.assertRaises(ValueError):
            FixedIdentityBalancedBatchSampler(self.samples, 15, 9, 2, 0)
