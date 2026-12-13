"""Export fingerprinted canonical matrices for isolated embedding experiments."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from feature_cache import load_model_features
from prepare import load_cache
from ranking import ROOT


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-days', nargs='*', type=int, default=[3, 4])
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    root = ROOT/'cache/text_v10'
    root.mkdir(exist_ok=True)
    _, y, groups, _ = load_cache('train')
    meta = root/'train_meta.npz'
    if not meta.exists():
        np.savez(meta, target=y, group_sizes=groups['sizes'], days=groups['days'],
                 search_ids=groups['search_ids'],
                 pair_ids=np.load(ROOT/'cache/reranker_v7/train_pair_ids.npy'))
    export = json.loads((ROOT/'cache/reranker_v7/export.json').read_text())
    tasks = [('train', f'reranker_v7_day{day}', day, f'base_day{day}') for day in args.validation_days]
    if args.full:
        tasks += [(split, 'reranker_v7_full', None, f'base_{split}_full') for split in ('train', 'test')]
        _, _, test_groups, _ = load_cache('test')
        test_meta = root/'test_meta.npz'
        if not test_meta.exists():
            np.savez(test_meta, group_sizes=test_groups['sizes'], search_ids=test_groups['search_ids'],
                     pair_ids=np.load(ROOT/'cache/reranker_v7/test_pair_ids.npy'))
    for split, version, day, stem in tasks:
        x, names = load_model_features(split, version, day, full=day is None)
        path, manifest_path = root/f'{stem}.npy', root/f'{stem}.json'
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            if old['matrix_sha256'] != sha(path) or old['train_meta_sha256'] != sha(meta):
                raise ValueError('Existing export differs')
            continue
        np.save(path, x)
        manifest_path.write_text(json.dumps({'feature_names': names,
            'matrix_sha256': sha(path), 'pairs_sha256': export['pairs_sha256'],
            'train_meta_sha256': sha(meta),
            **({'metadata_sha256': sha(root/f'{split}_meta.npz')} if args.full else {})}, indent=2)+'\n')
        print(stem, x.shape, flush=True)


if __name__ == '__main__':
    main()
