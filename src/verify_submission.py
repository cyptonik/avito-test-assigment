"""Independently verify every packed top-10 against CSV scores and original test keys."""
import argparse
import base64
import csv
import hashlib
import zlib
from pathlib import Path

import numpy as np

from ranking import iter_searches


def verify(prediction_path, candidates_path, packed_path):
    header, fingerprint, payload = Path(packed_path).read_text(encoding='ascii').splitlines()
    if header != 'BOOTCAMP-TOP10-1':
        raise ValueError('Unexpected packet header')
    digest = hashlib.sha256()
    expected = []
    row_count = search_count = largest = 0
    with Path(prediction_path).open(encoding='utf-8', newline='') as source:
        predictions = csv.DictReader(source)
        if predictions.fieldnames != ['search_id', 'item_id', 'score']:
            raise ValueError('Unexpected CSV columns')
        for sid, rows in iter_searches(candidates_path):
            scores = []
            for candidate in rows:
                row = next(predictions, None)
                item = candidate['item_id']
                if row is None or (row['search_id'], row['item_id']) != (sid, item):
                    raise ValueError(f'CSV key mismatch at row {row_count}')
                score = float(row['score'])
                if not np.isfinite(score):
                    raise ValueError('Nonfinite score')
                scores.append(score)
                digest.update(f'{len(sid)}:{sid}{len(item)}:{item}'.encode('utf-8'))
                row_count += 1
            expected.extend(np.argsort(-np.asarray(scores), kind='stable')[:10].tolist())
            search_count += 1
            largest = max(largest, len(rows))
        if next(predictions, None) is not None:
            raise ValueError('Extra rows in CSV')
    if digest.hexdigest() != fingerprint:
        raise ValueError('Test fingerprint mismatch')
    dtype = 'u1' if largest <= 256 else '<u2' if largest <= 65536 else '<u4'
    if zlib.decompress(base64.b64decode(payload, validate=True)) != np.asarray(expected, dtype=dtype).tobytes():
        raise ValueError('Packed rankings differ from CSV rankings')
    print(f'OK: {row_count:,} candidates, {search_count:,} searches, {len(expected):,} top positions; '
          'all keys, scores, fingerprint and rankings verified.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('submission', type=Path)
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--packed', required=True, type=Path)
    args = parser.parse_args()
    verify(args.submission, args.candidates, args.packed)
