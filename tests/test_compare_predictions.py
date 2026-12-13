import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compare_predictions import compare


class ComparisonTests(unittest.TestCase):
    def test_paired_difference_and_id_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory)/'a.npz', Path(directory)/'b.npz'
            data = dict(target=[3, 0, 0, 1], group_sizes=[2, 2], search_ids=['a', 'b'])
            np.savez(a, **data, scores=[0, 1, 1, 0])
            np.savez(b, **data, scores=[1, 0, 0, 1])
            result = compare(a, b, samples=100)
            self.assertAlmostEqual(result['candidate_ndcg10'], 1)
            self.assertGreater(result['delta_95pct_paired_bootstrap'][0], 0)
            same = compare(a, a, samples=100)
            self.assertEqual(same['delta_95pct_paired_bootstrap'], [0, 0])
            data['search_ids'] = ['b', 'a']
            np.savez(b, **data, scores=[1, 0, 0, 1])
            with self.assertRaises(ValueError):
                compare(a, b, samples=100)


if __name__ == '__main__':
    unittest.main()
