import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from features import FEATURE_NAMES, NUMERIC, build_features, text_features


class FeatureTests(unittest.TestCase):
    def test_no_candidate_order_or_target_dependence(self):
        rows = []
        for price in (100, 200, 200):
            row = {name: '1' for name in NUMERIC}
            row.update(price=str(price), query='колёса r16', title='Колеса R16 зимние', target='3')
            rows.append(row)
        expected = build_features(rows)
        order = [2, 0, 1]
        shuffled = [{**rows[i], 'target': '0'} for i in order]
        np.testing.assert_allclose(build_features(shuffled), expected[order], equal_nan=True)
        self.assertEqual(expected.shape, (3, len(FEATURE_NAMES)))

    def test_missing_history_and_text(self):
        row = {name: '' for name in NUMERIC}
        row.update(query='', title='')
        features = build_features([row])
        self.assertFalse(np.isinf(features).any())
        self.assertEqual(features[0, FEATURE_NAMES.index('query_missing')], 1)
        self.assertEqual(features[0, FEATURE_NAMES.index('title_missing')], 1)


if __name__ == '__main__':
    unittest.main()
