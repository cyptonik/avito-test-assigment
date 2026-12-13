"""Train a temporal-validation ranker or refit it on all train days and predict test."""
import argparse
import csv
import gc
import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from features import CATEGORICAL
from prepare import load_cache
from ranking import ROOT, grouped_ndcg


def frame(x, names):
    data = pd.DataFrame(x, columns=names, copy=False)
    for name in CATEGORICAL:
        data[name] = data[name].fillna(-1).astype(np.int32)
    return data


def pool_for(x, y, groups, names, mask, threads):
    sizes = groups['sizes'][mask]
    row_mask = np.repeat(mask, groups['sizes'])
    data = frame(x[row_mask], names)
    labels = y[row_mask]
    pool = Pool(data, label=labels, group_id=np.repeat(np.arange(len(sizes)), sizes),
                cat_features=CATEGORICAL, thread_count=threads)
    return pool, labels, sizes


def write_predictions(model, output, threads, extra=None):
    x, _, groups, info = load_cache('test')
    names = info['feature_names']
    if extra:
        from feature_cache import load_model_features
        x, names = load_model_features('test', extra, full=True)
    path = ROOT / 'cache/test/items.bin'
    items = np.memmap(path, mode='r', dtype='S24', shape=(len(x),))
    # Batch by whole searches so output remains in canonical key order.
    if model.feature_names_ != names:
        raise ValueError('Model feature names/order differ from the prepared features')
    offsets = np.r_[0, np.cumsum(groups['sizes'])]
    with output.open('x', encoding='utf-8', newline='') as dest:
        writer = csv.writer(dest)
        writer.writerow(['search_id', 'item_id', 'score'])
        for first in range(0, len(groups['sizes']), 1000):
            last = min(first + 1000, len(groups['sizes']))
            left, right = offsets[first], offsets[last]
            prediction = model.predict(frame(x[left:right], names), thread_count=threads)
            if not np.isfinite(prediction).all():
                raise ValueError('Nonfinite model predictions')
            sids = np.repeat(groups['search_ids'][first:last], groups['sizes'][first:last])
            writer.writerows((sid.decode(), item.decode(), format(float(score), '.17g'))
                             for sid, item, score in zip(sids, items[left:right], prediction))
    print(f'Predictions: {output} ({len(x):,} rows)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='catboost_v1')
    parser.add_argument('--iterations', type=int, default=600)
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--learning-rate', type=float, default=0.07)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-day', type=int, default=4)
    parser.add_argument('--extra', default=None)
    parser.add_argument('--test-extra', default=None,
                        help='Optional prediction cache distinct from the training feature cache')
    parser.add_argument('--fixed-iterations', action='store_true',
                        help='Keep exactly the requested number of trees; no validation-based stopping')
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if '/' in args.name or '\\' in args.name:
        parser.error('name must be a filename stem')
    model_dir, report_dir = ROOT / 'models', ROOT / 'reports'
    model_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)
    suffix = 'full' if args.full else f'day{args.validation_day}'
    model_path = model_dir / f'{args.name}_{suffix}.cbm'
    if model_path.exists():
        raise FileExistsError(model_path)
    output = ROOT / 'submission' / f'{args.name}.csv'
    if args.full and output.exists():
        raise FileExistsError(output)
    x, y, groups, info = load_cache('train')
    names = info['feature_names']
    if args.extra:
        from feature_cache import load_model_features
        x, names = load_model_features('train', args.extra, args.validation_day, args.full)
    train_mask = np.ones(len(groups['sizes']), dtype=bool) if args.full else groups['days'] < args.validation_day
    if not train_mask.any():
        raise ValueError('Empty training split')
    print(f'Building train Pool ({int(groups["sizes"][train_mask].sum()):,} rows)', flush=True)
    train_pool, train_y, train_sizes = pool_for(x, y, groups, names, train_mask, args.threads)
    valid_pool = None
    if not args.full:
        valid_mask = groups['days'] == args.validation_day
        if not valid_mask.any():
            raise ValueError('Empty validation split')
        valid_pool, valid_y, valid_sizes = pool_for(x, y, groups, names, valid_mask, args.threads)
        row_mask = np.repeat(valid_mask, groups['sizes'])
        pctr = np.asarray(x[row_mask, names.index('pctr')])
        baseline = grouped_ndcg(valid_y, pctr, valid_sizes)
        print(f'Validation day {args.validation_day}: {len(valid_sizes):,} active searches; '
              f'pctr NDCG@10 = {baseline:.8f}', flush=True)
    del train_y, train_sizes
    gc.collect()
    params = dict(iterations=args.iterations, depth=args.depth, learning_rate=args.learning_rate,
                  loss_function='YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition',
                  eval_metric='NDCG:top=10;type=Base;denominator=LogPosition',
                  random_seed=args.seed, thread_count=args.threads, border_count=64, l2_leaf_reg=5,
                  max_ctr_complexity=1, used_ram_limit='1gb', allow_writing_files=False)
    model = CatBoostRanker(**params)
    start = time.monotonic()
    model.fit(train_pool, eval_set=valid_pool, verbose=25,
              use_best_model=not (args.full or args.fixed_iterations),
              early_stopping_rounds=None if args.full or args.fixed_iterations else 80,
              log_cout=lambda message: print(message, end='', flush=True))
    model.save_model(model_path)
    report = {'arguments': vars(args), 'params': params, 'trees': model.tree_count_,
              'train_rows': train_pool.num_row(), 'train_groups': int(train_mask.sum()),
              'seconds': round(time.monotonic() - start, 1), 'cache_signature': info['signature']}
    if args.extra:
        extra_manifest = ROOT / 'cache' / args.extra / 'train/manifest.json'
        report['extra_manifest_sha256'] = __import__('hashlib').sha256(extra_manifest.read_bytes()).hexdigest()
    if not args.full:
        scores = model.predict(valid_pool, thread_count=args.threads)
        metric = grouped_ndcg(valid_y, scores, valid_sizes)
        report.update(validation_rows=len(valid_y), validation_groups=len(valid_sizes),
                      pctr_ndcg10=baseline, model_ndcg10=metric,
                      absolute_gain=metric - baseline, relative_gain=metric / baseline - 1)
        np.savez_compressed(report_dir / f'{args.name}_{suffix}_predictions.npz',
                            scores=scores, target=valid_y, group_sizes=valid_sizes,
                            search_ids=groups['search_ids'][valid_mask])
    # PredictionValuesChange is cheap and works for ranking without training data.
    importance = model.get_feature_importance(type='PredictionValuesChange')
    report['feature_importance'] = dict(sorted(zip(names, map(float, importance)), key=lambda p: -p[1]))
    report_path = report_dir / f'{args.name}_{suffix}.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'feature_importance'}, indent=2), flush=True)
    if args.full:
        del train_pool, x, y
        gc.collect()
        output.parent.mkdir(exist_ok=True)
        write_predictions(model, output, args.threads, args.test_extra or args.extra)


if __name__ == '__main__':
    main()

