"""Fit one bounded CPU experiment from fingerprinted standalone matrices."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking import grouped_ndcg
from text_experiment_features import append_score_features, score_names


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--index', type=int, required=True)
    args = p.parse_args()
    root = args.directory.resolve()
    cfg = json.loads(args.config.read_text())[args.index]
    day, name = cfg['day'], cfg['name']
    if Path(name).name != name:
        raise ValueError('Invalid name')
    out = root/'results'
    out.mkdir(exist_ok=True)
    stem = out/f'{name}_day{day}'
    if stem.with_suffix('.json').exists() or stem.with_suffix('.cbm').exists():
        raise FileExistsError(stem)
    meta = dict(np.load(root/'train_meta.npz', allow_pickle=False))
    sizes, days = meta['group_sizes'], meta['days']
    row_days = np.repeat(days, sizes)
    manifest_path = root/f'base_day{day}.json'
    manifest = json.loads(manifest_path.read_text())
    if sha(root/'train_meta.npz') != manifest['train_meta_sha256']:
        raise ValueError('Canonical metadata fingerprint mismatch')
    if sha(root/f'base_day{day}.npy') != manifest['matrix_sha256']:
        raise ValueError('Matrix fingerprint mismatch')
    base = np.load(root/f'base_day{day}.npy', mmap_mode='r')
    if base.shape != (len(meta['target']), 99):
        raise ValueError('Unexpected base shape')
    names = list(manifest['feature_names'])
    extra, sources = [], {}
    for key in cfg.get('embeddings', []):
        record = json.loads((root/f'{key}_result.json').read_text())
        path = root/f'{key}_cosine.npy'
        if (record['pairs_sha256'] != manifest['pairs_sha256']
                or sha(path) != record['encoder']['cosine_sha256']):
            raise ValueError('Cosine provenance differs')
        pair_scores = np.load(path, allow_pickle=False)
        extra.append(append_score_features(pair_scores[meta['pair_ids']], sizes))
        names += score_names(key+'_cosine')
        sources[key] = record
    if cfg.get('head'):
        head_path = root/f'head_day{day}.npy'
        report = json.loads((root/f'head_day{day}.json').read_text())
        if (report['outer_validation_day'] != day or report['scores_sha256'] != sha(head_path)
                or report['train_meta_sha256'] != manifest['train_meta_sha256']):
            raise ValueError('Neural OOF provenance mismatch')
        values = np.load(head_path)
        # Future unused rows are deliberately NaN; fill solely to rank those unused groups.
        if not np.isfinite(values[row_days <= day]).all():
            raise ValueError('Missing out-of-fold head scores')
        extra.append(append_score_features(np.nan_to_num(values), sizes))
        names += score_names('embedding_head')
        sources['head'] = report
    more = np.column_stack(extra) if extra else None
    cats = ['category', 'location_id']

    def make_pool(mask):
        rows = np.repeat(mask, sizes)
        x = base[rows]
        if more is not None:
            x = np.column_stack([x, more[rows]])
        frame = pd.DataFrame(x, columns=names)
        for col in cats:
            frame[col] = frame[col].fillna(-1).astype(np.int32)
        return Pool(frame, label=meta['target'][rows],
                    group_id=np.repeat(np.arange(mask.sum()), sizes[mask]),
                    cat_features=cats, thread_count=cfg.get('threads', 8))

    fit_mask, val_mask = days < day, days == day
    train_pool, valid_pool = make_pool(fit_mask), make_pool(val_mask)
    params = dict(iterations=cfg.get('iterations', 643), depth=cfg.get('depth', 6),
                  learning_rate=cfg.get('learning_rate', .07),
                  loss_function=cfg.get('loss', 'YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition'),
                  eval_metric='NDCG:top=10;type=Base;denominator=LogPosition',
                  random_seed=cfg.get('seed', 42), thread_count=cfg.get('threads', 8),
                  border_count=64, l2_leaf_reg=5, max_ctr_complexity=1,
                  used_ram_limit='3gb', allow_writing_files=False)
    fixed = cfg.get('fixed', True)
    started = time.monotonic()
    model = CatBoostRanker(**params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=not fixed,
              early_stopping_rounds=None if fixed else 80, verbose=100)
    scanned_trees = model.tree_count_
    if cfg.get('choose_best_prefix'):
        metrics = model.get_evals_result()['validation']
        key = next(key for key in metrics if key.startswith('NDCG'))
        minimum = int(cfg['choose_best_prefix'])
        values = np.asarray(metrics[key])
        best = minimum+int(np.argmax(values[minimum-1:]))
        model.shrink(best)
    model.save_model(stem.with_suffix('.cbm'))
    scores = model.predict(valid_pool, thread_count=params['thread_count'])
    row_mask = np.repeat(val_mask, sizes)
    target, val_sizes = meta['target'][row_mask], sizes[val_mask]
    metric = grouped_ndcg(target, scores, val_sizes)
    np.savez_compressed(out/f'{name}_day{day}_predictions.npz',
                        scores=scores, target=target, group_sizes=val_sizes,
                        search_ids=meta['search_ids'][val_mask])
    report = {'config': cfg, 'params': params, 'trees': model.tree_count_, 'scanned_trees': scanned_trees,
              'feature_names': names, 'ndcg10': metric, 'seconds': time.monotonic()-started,
              'base_manifest': manifest, 'sources': sources,
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'libraries': {'catboost': __import__('catboost').__version__, 'numpy': np.__version__}}
    stem.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print('RESULT', name, day, metric, model.tree_count_, report['seconds'], flush=True)


if __name__ == '__main__':
    main()
