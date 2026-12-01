import unittest

import numpy as np
import torch

from research.benchmark_catalog_retention import measures
from research.benchmark_ilias_scale import positive_indices, rank_metrics, ranks_by_stage


class ExactRankTests(unittest.TestCase):
    def test_withdrawal_can_raise_eligible_ap_while_losing_original_coverage(self):
        order = np.arange(4)
        relevant = np.array([True,False,False,True])
        before = measures(order,relevant,np.ones(4,dtype=bool),2)
        after = measures(order,relevant,np.array([True,True,True,False]),2)
        self.assertAlmostEqual(before[0],.75)
        self.assertAlmostEqual(after[0],.5)
        self.assertAlmostEqual(after[2],1.)
        self.assertAlmostEqual(after[4],.5)
        unavailable = measures(order,relevant,~relevant,2)
        np.testing.assert_array_equal(unavailable,np.zeros(len(unavailable)))

    def test_positive_positions_match_full_stable_sort_with_ties(self):
        rng = np.random.default_rng(48)
        scores = rng.integers(0, 7, (10, 3050)).astype(np.float32)
        positives = [rng.choice(25, size=n, replace=False).tolist() for n in range(1, 11)]
        positions = positive_indices(positives)
        stages = (0, 25, 1000, 3025)
        actual = ranks_by_stage(torch.from_numpy(scores), torch.from_numpy(positions), 25, stages)
        for stage in stages:
            order = np.argsort(-scores[:, :25+stage], axis=-1, kind="stable")
            inverse = np.argsort(order, axis=-1)
            expected = np.take_along_axis(inverse, positions.clip(min=0), axis=1) + 1
            np.testing.assert_array_equal(actual[stage][positions>=0], expected[positions>=0])
        results = rank_metrics(actual[3025], positions)
        for i, truth in enumerate(positives):
            found = np.flatnonzero(np.isin(order[i], truth)) + 1
            exact_ap = (np.arange(1, len(found)+1) / found).mean()
            cutoff_ap = ((np.arange(1, len(found)+1) / found) * (found<=1000)).mean()
            self.assertAlmostEqual(results[i, 0], exact_ap)
            self.assertAlmostEqual(results[i, 1], cutoff_ap)


if __name__ == "__main__":
    unittest.main()
