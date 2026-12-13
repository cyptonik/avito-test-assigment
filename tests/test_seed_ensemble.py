import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from seed_ensemble import blend_csv, normalize_grouped


class SeedEnsembleTests(unittest.TestCase):
    def test_scale_invariance_and_constant_searches(self):
        a = normalize_grouped([1, 2, 3, 5, 5], [3, 2])
        b = normalize_grouped([12, 14, 16, -9, -9], [3, 2])
        np.testing.assert_allclose(a, b)
        np.testing.assert_array_equal(a[3:], 0)

    def test_csv_alignment_and_atomic_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write(path, items, scores):
                with path.open('w', newline='') as dest:
                    w = csv.writer(dest)
                    w.writerow(['search_id', 'item_id', 'score'])
                    w.writerows(('s', item, score) for item, score in zip(items, scores))
            a, b = root/'a.csv', root/'b.csv'
            write(a, ['a', 'b'], [1, 2])
            write(b, ['a', 'b'], [100, 200])
            output = root/'out.csv'
            blend_csv([a, b], output)
            with output.open() as source:
                self.assertEqual([float(r['score']) for r in csv.DictReader(source)], [-1, 1])
            write(b, ['b', 'a'], [100, 200])
            bad = root/'bad.csv'
            with self.assertRaises(ValueError):
                blend_csv([a, b], bad)
            self.assertFalse(bad.exists())
            self.assertFalse(bad.with_suffix('.csv.tmp').exists())


if __name__ == '__main__':
    unittest.main()
