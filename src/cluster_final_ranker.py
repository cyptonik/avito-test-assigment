"""Full refit of a selected text experiment; output canonical finite test scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from text_experiment_features import append_score_features, score_names


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--index', type=int, default=0)
    args = p.parse_args()
    root = args.directory.resolve()
    cfg = json.loads(args.config.read_text())[args.index]
    name = cfg['name']
    if Path(name).name != name:
        raise ValueError('Invalid name')
    out = root/'results'
    out.mkdir(exist_ok=True)
    stem = out/f'{name}_full'
    if stem.with_suffix('.cbm').exists():
        raise FileExistsError(stem)
    meta = dict(np.load(root/'train_meta.npz', allow_pickle=False))
    test = dict(np.load(root/'test_meta.npz', allow_pickle=False))
    base_names = None
    matrices, names = {}, None
    sources = {}
    for split, metadata in [('train', meta), ('test', test)]:
        path = root/f'base_{split}_full.npy'
        manifest = json.loads((root/f'base_{split}_full.json').read_text())
        if sha(path) != manifest['matrix_sha256'] or sha(root/'train_meta.npz') != manifest['train_meta_sha256']:
            raise ValueError('Full matrix or metadata fingerprint mismatch')
        if sha(root/f'{split}_meta.npz') != manifest['metadata_sha256']:
            raise ValueError('Split metadata identity mismatch')
        x = np.load(path, mmap_mode='r')
        current_names = list(manifest['feature_names'])
        if base_names is not None and current_names != base_names:
            raise ValueError('Train/test names differ')
        base_names = list(current_names)
        more = []
        for key in cfg.get('embeddings', []):
            record = json.loads((root/f'{key}_result.json').read_text())
            path = root/f'{key}_cosine.npy'
            if (record['pairs_sha256'] != manifest['pairs_sha256']
                    or sha(path) != record['encoder']['cosine_sha256']):
                raise ValueError('Embedding identity mismatch')
            values = np.load(path)[metadata['pair_ids']]
            more.append(append_score_features(values, metadata['group_sizes']))
            current_names += score_names(key+'_cosine')
            sources[key] = record
        if cfg.get('head'):
            record = json.loads((root/'head_full.json').read_text())
            path = root/f'head_full_{split}.npy'
            if sha(path) != record[f'{split}_scores_sha256']:
                raise ValueError('Full OOF head identity mismatch')
            more.append(append_score_features(np.load(path), metadata['group_sizes']))
            current_names += score_names('embedding_head')
            sources['head'] = record
        matrices[split] = np.column_stack([x]+more) if more else x
        if names is not None and current_names != names:
            raise ValueError('Augmented train/test names differ')
        names = current_names
    cats = ['category', 'location_id']

    def frame(x):
        result = pd.DataFrame(x, columns=names)
        for col in cats:
            result[col] = result[col].fillna(-1).astype(np.int32)
        return result

    params = dict(iterations=cfg.get('iterations', 643), depth=cfg.get('depth', 6),
                  learning_rate=cfg.get('learning_rate', .07),
                  loss_function=cfg.get('loss', 'YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition'),
                  random_seed=cfg.get('seed', 42), thread_count=cfg.get('threads', 8),
                  border_count=64, l2_leaf_reg=5, max_ctr_complexity=1,
                  used_ram_limit='3gb', allow_writing_files=False)
    pool = Pool(frame(matrices['train']), label=meta['target'],
                group_id=np.repeat(np.arange(len(meta['group_sizes'])), meta['group_sizes']),
                cat_features=cats, thread_count=params['thread_count'])
    started = time.monotonic()
    model = CatBoostRanker(**params)
    model.fit(pool, verbose=100)
    model.save_model(stem.with_suffix('.cbm'))
    values = np.empty(len(matrices['test']), np.float64)
    for first in range(0, len(values), 20000):
        last = min(first+20000, len(values))
        values[first:last] = model.predict(frame(matrices['test'][first:last]), thread_count=params['thread_count'])
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite test scores')
    path = out/f'{name}_test_scores.npy'
    np.save(path, values)
    report = {'config': cfg, 'params': params, 'feature_names': names,
              'sources': sources, 'train_rows': len(meta['target']), 'test_rows': len(values),
              'seconds': time.monotonic()-started, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'model_sha256': sha(stem.with_suffix('.cbm')), 'test_scores_sha256': sha(path)}
    stem.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print('FULL_COMPLETE', name, report['seconds'], flush=True)


if __name__ == '__main__':
    main()
