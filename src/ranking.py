"""Streaming input and the exact competition metric (linear gains, active queries)."""
import csv
import gzip
from itertools import groupby
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DISCOUNT = 1.0 / np.log2(np.arange(2, 12))


def iter_searches(path):
    """Require search_id order; sort candidates lexicographically for stable ties."""
    opener = gzip.open if str(path).endswith('.gz') else open
    previous = None
    with opener(path, 'rt', encoding='utf-8', newline='') as source:
        for search_id, records in groupby(csv.DictReader(source), key=lambda r: r['search_id']):
            if not search_id or (previous is not None and search_id <= previous):
                raise ValueError('Input must be sorted by nonempty search_id')
            rows = sorted(records, key=lambda r: r['item_id'])
            if any(not r['item_id'] for r in rows):
                raise ValueError('Empty item_id')
            if len({r['item_id'] for r in rows}) != len(rows):
                raise ValueError(f'Duplicate candidate in {search_id}')
            if len({r['day'] for r in rows}) != 1:
                raise ValueError(f'Search spans multiple days: {search_id}')
            previous = search_id
            yield search_id, rows


def query_ndcg(target, score, item_ids=None):
    """Return None for a query with no actions. Without IDs, input must be ID-sorted."""
    target = np.asarray(target, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if target.ndim != 1 or target.shape != score.shape or not len(target):
        raise ValueError('Expected equally sized nonempty target and score vectors')
    if not np.isfinite(target).all() or not np.isfinite(score).all() or (target < 0).any():
        raise ValueError('Targets must be nonnegative and all values finite')
    count = min(10, len(target))
    ideal = np.sort(target)[::-1][:count] @ DISCOUNT[:count]
    if ideal == 0:
        return None
    if item_ids is None:
        order = np.argsort(-score, kind='stable')[:count]
    else:
        item_ids = np.asarray(item_ids)
        if item_ids.shape != target.shape:
            raise ValueError('item_ids must match targets')
        order = np.lexsort((item_ids, -score))[:count]
    return float((target[order] @ DISCOUNT[:count]) / ideal)


def grouped_ndcg(target, score, group_sizes):
    if sum(group_sizes) != len(target) or len(target) != len(score):
        raise ValueError('Group sizes do not cover the predictions')
    values = []
    offset = 0
    for size in group_sizes:
        if size <= 0:
            raise ValueError('Empty group')
        end = offset + int(size)
        value = query_ndcg(target[offset:end], score[offset:end])
        if value is not None:
            values.append(value)
        offset = end
    if not values:
        raise ValueError('No queries with actions')
    return float(np.mean(values))

