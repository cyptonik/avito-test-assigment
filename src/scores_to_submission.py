"""Build and verify a new CSV/TXT answer from cluster_final_ranker.py scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions, pack_submission
from ranking import ROOT
from verify_submission import verify


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def build_submission(directory, name, candidates, items_path, output_dir):
    if not name or Path(name).name != name or name in ('.', '..') or '\\' in name:
        raise ValueError('Name must be a filename stem')
    csv_path = output_dir / f'{name}.csv'
    packed_path = output_dir / f'{name}-top10.txt'
    for path in (csv_path, packed_path):
        if path.exists():
            raise FileExistsError(path)

    scores_path = directory / 'results' / f'{name}_test_scores.npy'
    report = json.loads((directory / 'results' / f'{name}_full.json').read_text())
    if report['config']['name'] != name or sha(scores_path) != report['test_scores_sha256']:
        raise ValueError('Scores do not match the training report')
    meta_path = directory / 'test_meta.npz'
    manifest = json.loads((directory / 'base_test_full.json').read_text())
    if sha(meta_path) != manifest['metadata_sha256']:
        raise ValueError('Test metadata fingerprint mismatch')
    scores = np.load(scores_path, allow_pickle=False)
    with np.load(meta_path, allow_pickle=False) as meta:
        sizes, search_ids = meta['group_sizes'], meta['search_ids']
    if (sizes.ndim != 1 or sizes.dtype.kind not in 'iu' or not len(sizes)
            or (sizes <= 0).any() or search_ids.shape != sizes.shape
            or search_ids.dtype.kind != 'S' or (search_ids == b'').any()
            or (search_ids[1:] <= search_ids[:-1]).any()):
        raise ValueError('Invalid whole-search metadata')
    rows = int(sizes.sum())
    if (scores.shape != (rows,) or scores.dtype.kind not in 'fiu'
            or not np.isfinite(scores).all() or report['test_rows'] != rows):
        raise ValueError('Expected one finite score for every test candidate')
    if items_path.stat().st_size != rows * np.dtype('S24').itemsize:
        raise ValueError('Item cache size differs from the score count')
    items = np.memmap(items_path, dtype='S24', mode='r', shape=(rows,))

    output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with csv_path.open('x', encoding='utf-8', newline='') as destination:
            created.append(csv_path)
            writer = csv.writer(destination)
            writer.writerow(['search_id', 'item_id', 'score'])
            first = 0
            for search_id, size in zip(search_ids, sizes):
                last = first + int(size)
                writer.writerows((search_id.decode(), item.decode(), format(float(score), '.17g'))
                                 for item, score in zip(items[first:last], scores[first:last]))
                first = last
        types = {key: 'string' for key in CANDIDATE_KEY}
        keys = pd.read_csv(candidates, usecols=CANDIDATE_KEY, dtype=types, keep_default_na=False)
        predictions = pd.read_csv(csv_path, dtype=types, keep_default_na=False,
                                  converters={'score': float})
        packed = pack_submission(align_predictions(keys, predictions))
        with packed_path.open('x', encoding='ascii') as destination:
            created.append(packed_path)
            destination.write(packed)
        verify(csv_path, candidates, packed_path)
    except Exception:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    return csv_path, packed_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'cache/text_v10')
    parser.add_argument('--name', required=True)
    parser.add_argument('--candidates', type=Path, default=ROOT / 'data/test.csv.gz')
    parser.add_argument('--items', type=Path, default=ROOT / 'cache/test/items.bin')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'submission')
    args = parser.parse_args()
    try:
        paths = build_submission(args.directory, args.name, args.candidates, args.items, args.output_dir)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f'Ошибка сборки ответа: {error}\n')
    for path in paths:
        print(path, flush=True)


if __name__ == '__main__':
    main()
