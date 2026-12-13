import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pctr_features import PCTR_NAMES, build_pctr_features, check_context, code_hash, sha


class PctrFeatureTests(unittest.TestCase):
    def data(self):
        return pd.DataFrame(dict(item=[1, 2, 1, 1], search=[0, 0, 1, 2],
                                 day=[0, 0, 1, 1], pctr=np.array([.2, .4, .6, .1], dtype='float32')))

    def test_percentiles_relative_ranking_and_day_context(self):
        result = build_pctr_features(self.data())
        self.assertEqual(result.shape, (4, len(PCTR_NAMES)))
        np.testing.assert_allclose(result[:, 0], [.5, 1, 1, 1])
        np.testing.assert_allclose(result[:, 1], [1/3, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(result[:, 2], [2/3, 1, 1, 1/3])
        np.testing.assert_allclose(result[:, 3], [1, 1, 3, .5])
        np.testing.assert_allclose(result[:, 4], [1/3, 1, 1, 1/6])
        self.assertEqual(result[1, 5], 0)
        np.testing.assert_allclose(result[:, 6], [1, 1, 12/7, 2/7], rtol=1e-6)

    def test_order_label_independence_and_zero_variance(self):
        data = self.data()
        values = build_pctr_features(data)
        order = [3, 1, 0, 2]
        changed = data.iloc[order].copy()
        changed['target'] = [3, 3, 0, 0]
        np.testing.assert_allclose(build_pctr_features(changed), values[order], atol=1e-6)
        zero = data.iloc[:2].copy()
        zero['pctr'] = 0
        zero['item'] = 1
        result = build_pctr_features(zero)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result[:, 2], [.75, .75])
        np.testing.assert_array_equal(result[:, 3:], 0)

    def test_cache_rejects_changed_generator_or_base(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'cache/base/train/manifest.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({'test': 1}))
            context = {'generator_sha256': code_hash(), 'base_version': 'base',
                       'base_manifest_sha256': sha(path)}
            with patch('pctr_features.ROOT', root):
                check_context({'pctr_extension': context}, 'train')
                with self.assertRaises(ValueError):
                    check_context({'pctr_extension': {**context, 'generator_sha256': 'wrong'}}, 'train')
                path.write_text(json.dumps({'test': 2}))
                with self.assertRaises(ValueError):
                    check_context({'pctr_extension': context}, 'train')


if __name__ == '__main__':
    unittest.main()
