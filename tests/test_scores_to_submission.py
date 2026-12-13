import base64
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from scores_to_submission import build_submission


class ScoresToSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'results').mkdir()
        self.output = self.root / 'submission'
        self.name = 'reproduced'
        self.items = self.root / 'items.bin'
        np.asarray([f'{i:02}' for i in range(12)] + ['z'], dtype='S24').tofile(self.items)
        self.meta = self.root / 'test_meta.npz'
        np.savez(self.meta, group_sizes=np.array([12, 1]),
                 search_ids=np.array(['q1', 'q2'], dtype='S24'))
        (self.root / 'base_test_full.json').write_text(json.dumps({
            'metadata_sha256': hashlib.sha256(self.meta.read_bytes()).hexdigest()}))
        self.candidates = self.root / 'test.csv'
        with self.candidates.open('w', newline='') as destination:
            writer = csv.writer(destination)
            writer.writerow(['search_id', 'item_id', 'day'])
            writer.writerows(('q1', f'{i:02}', 8) for i in range(12))
            writer.writerow(['q2', 'z', 8])
        self.save_scores([1.] * 11 + [2., -1.])

    def save_scores(self, values):
        self.scores = self.root / 'results' / f'{self.name}_test_scores.npy'
        np.save(self.scores, np.asarray(values))
        (self.root / 'results' / f'{self.name}_full.json').write_text(json.dumps({
            'config': {'name': self.name}, 'test_rows': len(values),
            'test_scores_sha256': hashlib.sha256(self.scores.read_bytes()).hexdigest()}))

    def build(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return build_submission(self.root, self.name, self.candidates, self.items, self.output)

    def assert_no_outputs(self):
        self.assertFalse((self.output / f'{self.name}.csv').exists())
        self.assertFalse((self.output / f'{self.name}-top10.txt').exists())

    def test_builds_verified_answer_with_ties_cutoff_and_multiple_searches(self):
        csv_path, packed_path = self.build()
        with csv_path.open(newline='') as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 13)
        self.assertEqual((rows[11]['item_id'], rows[11]['score']), ('11', '2'))
        self.assertEqual((rows[12]['search_id'], rows[12]['item_id']), ('q2', 'z'))
        header, _, payload = packed_path.read_text().splitlines()
        self.assertEqual(header, 'BOOTCAMP-TOP10-1')
        self.assertEqual(list(zlib.decompress(base64.b64decode(payload))), [11] + list(range(9)) + [0])

    def test_either_existing_output_is_preserved(self):
        self.output.mkdir()
        for suffix in ('.csv', '-top10.txt'):
            with self.subTest(suffix=suffix):
                path = self.output / f'{self.name}{suffix}'
                path.write_bytes(b'keep this file')
                with self.assertRaises(FileExistsError):
                    self.build()
                self.assertEqual(path.read_bytes(), b'keep this file')
                self.assertEqual(list(self.output.iterdir()), [path])
                path.unlink()

    def test_changed_metadata_or_scores_rejected(self):
        np.savez(self.meta, group_sizes=np.array([1, 12]),
                 search_ids=np.array(['q1', 'q2'], dtype='S24'))
        with self.assertRaisesRegex(ValueError, 'metadata fingerprint'):
            self.build()
        self.assert_no_outputs()

    def test_invalid_or_incomplete_scores_rejected(self):
        for scores in ([1.] * 12, [1.] * 12 + [float('nan')], [1.] * 12 + [float('inf')]):
            with self.subTest(scores=scores):
                self.save_scores(scores)
                with self.assertRaisesRegex(ValueError, 'finite score'):
                    self.build()
                self.assert_no_outputs()

    def test_stale_score_fingerprint_rejected(self):
        np.save(self.scores, np.zeros(13))
        with self.assertRaisesRegex(ValueError, 'training report'):
            self.build()
        self.assert_no_outputs()

    def test_wrong_item_order_rejected_and_partial_outputs_removed(self):
        items = np.fromfile(self.items, dtype='S24')
        items[[0, 1]] = items[[1, 0]]
        items.tofile(self.items)
        with self.assertRaisesRegex(ValueError, 'CSV key mismatch'):
            self.build()
        self.assert_no_outputs()


if __name__ == '__main__':
    unittest.main()
