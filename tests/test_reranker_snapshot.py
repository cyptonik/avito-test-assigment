import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reranker_snapshot import validate_scores


class FrozenTestScoresTests(unittest.TestCase):
    def test_correct_source_and_keys_required(self):
        metadata = {'version': 1, 'rows': 2, 'candidate_sha256': 'keys', 'test_sha256': 'source'}
        validate_scores(np.array([1., 2.]), metadata, 2, 'keys', 'source')
        for keys, source in [('other-order', 'source'), ('keys', 'modified-data')]:
            with self.assertRaises(ValueError):
                validate_scores(np.array([1., 2.]), metadata, 2, keys, source)

    def test_missing_and_nonfinite_scores_rejected(self):
        metadata = {'version': 1, 'rows': 2, 'candidate_sha256': 'keys', 'test_sha256': 'source'}
        for scores in [np.array([1.]), np.array([1., np.nan]), np.array([np.inf, 2.])]:
            with self.assertRaises(ValueError):
                validate_scores(scores, metadata, 2, 'keys', 'source')


if __name__ == '__main__':
    unittest.main()
