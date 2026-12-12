import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from global_features import build_window_features, load_model_features, code_hash, GLOBAL_NAMES, RAW_COLUMNS


class GlobalFeatureTests(unittest.TestCase):
    def setUp(self):
        # Search 2 has no action; it must still contribute to statistics.
        self.data = pd.DataFrame(dict(item=[10, 20, 10, 10], query=[0, 0, 0, 1],
                                     search=[0, 0, 1, 2], day=[0, 0, 1, 1],
                                     pctr=[.2, .4, .6, .1], price=[100., 200., 300., 100.],
                                     target=[1, 0, 0, 0]))

    def test_all_impressions_count_and_labels_and_order_do_not_matter(self):
        values = build_window_features(self.data, 2)
        self.assertAlmostEqual(values[0, GLOBAL_NAMES.index('global_item_log_shows_per_day')], np.log1p(3/2), places=6)
        self.assertEqual(values[0, GLOBAL_NAMES.index('global_item_share_in_query')], 1)
        self.assertEqual(values[1, GLOBAL_NAMES.index('global_item_share_in_query')], .5)
        changed = self.data.iloc[[3, 0, 2, 1]].copy()
        changed.target = [3, 3, 1, 1]
        np.testing.assert_allclose(build_window_features(changed, 2), values[[3, 0, 2, 1]], rtol=1e-6)
        self.assertNotIn('target', RAW_COLUMNS)

    def test_holdout_window_is_separate_and_counts_are_per_day(self):
        first = self.data[self.data.day == 0]
        before = build_window_features(first, 1)
        changed = self.data.copy()
        changed.loc[changed.day == 1, ['price', 'pctr', 'item']] = [999999, .99, 20]
        np.testing.assert_array_equal(before, build_window_features(changed[changed.day == 0], 1))
        repeated = pd.concat([first, first.assign(day=1, search=3)], ignore_index=True)
        after = build_window_features(repeated, 2)
        for name in ('global_item_log_shows_per_day', 'global_query_log_searches_per_day',
                     'global_query_item_log_shows_per_day', 'global_item_share_in_query'):
            np.testing.assert_allclose(after[:2, GLOBAL_NAMES.index(name)], before[:, GLOBAL_NAMES.index(name)])

    def test_feature_cache_rejects_another_fold_or_changed_generator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'cache' / 'experiment' / 'train'
            directory.mkdir(parents=True)
            manifest = {'global_context': {'code_sha256': code_hash(), 'validation_day': 4}}
            path = directory / 'manifest.json'
            path.write_text(json.dumps(manifest))
            with patch('global_features.ROOT', root), patch('global_features.load_enriched', return_value='ok'):
                self.assertEqual(load_model_features('train', 'experiment', 4), 'ok')
                with self.assertRaises(ValueError):
                    load_model_features('train', 'experiment', 3)
                with self.assertRaises(ValueError):
                    load_model_features('train', 'experiment', full=True)
                manifest['global_context']['code_sha256'] = 'outdated'
                path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    load_model_features('train', 'experiment', 4)


if __name__ == '__main__':
    unittest.main()
