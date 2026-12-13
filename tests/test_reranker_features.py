import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reranker_features import build_text_features


class RerankerFeaturesTests(unittest.TestCase):
    def test_pair_mapping_ties_and_search_isolation(self):
        scores = np.array([3., 1., 10.])
        result = build_text_features(scores, np.array([1, 0, 0, 2, 1]), np.array([3, 2]))
        np.testing.assert_allclose(result, [[1, 0, 2], [3, .75, 0], [3, .75, 0],
                                            [10, 1, 0], [1, 0, 9]])
        one = build_text_features(scores, np.array([2]), np.array([1]))
        np.testing.assert_array_equal(one, [[10, 0, 0]])

    def test_invalid_or_incomplete_key_mapping_rejected(self):
        for ids, sizes in [(np.array([-1]), np.array([1])),
                           (np.array([2]), np.array([1])),
                           (np.array([0]), np.array([2])),
                           (np.array([.5]), np.array([1]))]:
            with self.assertRaises(ValueError):
                build_text_features(np.array([1., 2.]), ids, sizes)
        with self.assertRaises(ValueError):
            build_text_features(np.array([np.nan]), np.array([0]), np.array([1]))


if __name__ == '__main__':
    unittest.main()
