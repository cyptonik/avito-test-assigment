import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ranking import grouped_ndcg, query_ndcg
from pack_submission import align_predictions, pack_submission
import pandas as pd
import base64
import zlib


class RankingTests(unittest.TestCase):
    def test_linear_gain_and_discount(self):
        expected = (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3))
        self.assertAlmostEqual(query_ndcg([3, 1], [0, 1]), expected)

    def test_ties_use_item_id(self):
        self.assertEqual(query_ndcg([0, 3], [1, 1], ['b', 'a']), 1)
        self.assertAlmostEqual(query_ndcg([0, 3], [1, 1]), 1 / np.log2(3))

    def test_cutoff_and_inactive_groups(self):
        target = np.array([0] * 10 + [3])
        self.assertEqual(query_ndcg(target, np.zeros(11)), 0)
        self.assertIsNone(query_ndcg([0, 0], [1, 2]))
        self.assertEqual(grouped_ndcg([0, 0, 3], [0, 0, 0], [2, 1]), 1)

    def test_perfect_and_invalid_predictions(self):
        self.assertEqual(query_ndcg([0, 1, 3], [0, 1, 2]), 1)
        for score in ([0, np.nan], [0, np.inf]):
            with self.assertRaises(ValueError):
                query_ndcg([0, 1], score)

    def test_packed_top10_matches_metric_tie_order(self):
        keys = pd.DataFrame({'search_id': ['s'] * 12, 'item_id': [f'{i:02}' for i in range(12)]})
        predictions = keys.iloc[::-1].copy()
        predictions['score'] = [1] * 11 + [2]
        aligned = align_predictions(keys, predictions)
        header, _, payload = pack_submission(aligned).splitlines()
        self.assertEqual(header, 'BOOTCAMP-TOP10-1')
        self.assertEqual(list(zlib.decompress(base64.b64decode(payload))), list(range(10)))
        for bad in (predictions.iloc[:-1], pd.concat([predictions.iloc[:-1], predictions.iloc[:1]])):
            with self.assertRaises(ValueError):
                align_predictions(keys, bad)


if __name__ == '__main__':
    unittest.main()

