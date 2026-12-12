"""Build small disk-backed matrices, preserving whole searches and ID tie ordering."""
import argparse
import hashlib
import json
import time

import numpy as np

from features import FEATURE_NAMES, build_features
from ranking import ROOT, iter_searches


def source_signature(path):
    stat = path.stat()
    digest = hashlib.sha256()
    for name in ('features.py', 'prepare.py', 'ranking.py'):
        digest.update((ROOT / 'src' / name).read_bytes())
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'code_sha256': digest.hexdigest()}


def prepare(split, force=False):
    path = ROOT / 'data' / f'{split}.csv.gz'
    dest = ROOT / 'cache' / split
    signature = source_signature(path)
    manifest_path = dest / 'manifest.json'
    if manifest_path.exists() and not force:
        previous = json.loads(manifest_path.read_text())
        if previous['signature'] == signature:
            print(f'{split}: using existing cache', flush=True)
            return
        raise ValueError('Cache does not match data/code; run prepare.py --force')
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    sizes, days, search_ids = [], [], []
    source_rows = source_groups = skipped = kept = 0
    start = time.monotonic()
    with (dest / 'features.bin').open('wb') as xf, (dest / 'targets.bin').open('wb') as yf, \
            (dest / 'items.bin').open('wb') as items:
        for sid, rows in iter_searches(path):
            source_rows += len(rows)
            source_groups += 1
            target = np.asarray([int(r.get('target', 0)) for r in rows], dtype=np.int8)
            # Constant-label groups have zero pairwise ranking gradient. All-zero
            # groups are also excluded by the official metric; keep active singletons.
            if split == 'train' and target.max() == 0:
                skipped += 1
                continue
            build_features(rows).tofile(xf)
            target.tofile(yf)
            np.asarray([r['item_id'] for r in rows], dtype='S24').tofile(items)
            kept += len(rows)
            sizes.append(len(rows))
            days.append(int(rows[0]['day']))
            search_ids.append(sid)
            if len(sizes) % 5000 == 0:
                print(f'{split}: {len(sizes):,} cached searches, {kept:,} rows, '
                      f'{time.monotonic() - start:.0f}s', flush=True)
    np.savez(dest / 'groups.npz', sizes=np.asarray(sizes, dtype=np.int32),
             days=np.asarray(days, dtype=np.int16), search_ids=np.asarray(search_ids, dtype='S24'))
    manifest = {'signature': signature, 'feature_names': FEATURE_NAMES, 'rows': kept,
                'groups': len(sizes), 'source_rows': source_rows, 'source_groups': source_groups,
                'skipped_inactive_groups': skipped, 'seconds': round(time.monotonic() - start, 1)}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


def load_cache(split):
    path = ROOT / 'cache' / split
    info = json.loads((path / 'manifest.json').read_text())
    if info['signature'] != source_signature(ROOT / 'data' / f'{split}.csv.gz'):
        raise ValueError('Stale cache: run prepare.py --force')
    x = np.memmap(path / 'features.bin', mode='r', dtype=np.float32,
                  shape=(info['rows'], len(info['feature_names'])))
    y = np.memmap(path / 'targets.bin', mode='r', dtype=np.int8, shape=(info['rows'],))
    groups = dict(np.load(path / 'groups.npz', allow_pickle=False))
    return x, y, groups, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['train', 'test', 'all'], default='all')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    for split in (('train', 'test') if args.split == 'all' else (args.split,)):
        prepare(split, args.force)

