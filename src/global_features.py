"""Unlabelled window statistics from ALL raw impressions, never the active-only cache.

Validation has separate train/prediction windows. Counts are divided by window
length. Final train and test each use their own five-day window. These are batch,
transductive features: impressions later in the same window can affect a row.
"""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from extra_features import load_enriched, signature
from prepare import load_cache
from ranking import ROOT

GLOBAL_NAMES = [
    'global_item_log_shows_per_day', 'global_item_log_queries_per_day',
    'global_item_day_fraction', 'global_pctr_vs_item', 'global_item_pctr_std',
    'global_query_log_searches_per_day', 'global_query_day_fraction',
    'global_query_item_log_shows_per_day', 'global_item_share_in_query',
    'global_log_price_vs_query_median', 'global_pctr_vs_query',
    'global_query_log_median_price',
]
RAW_COLUMNS = ['search_id', 'item_id', 'day', 'query', 'price', 'pctr']


def code_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_window_features(data, window_days):
    """Row-aligned statistics; ignores labels even if the caller supplies them."""
    if window_days < 1 or len(data) == 0:
        raise ValueError('Expected a nonempty window of at least one day')
    if data['day'].nunique() > window_days:
        raise ValueError('Window length is shorter than its observed days')
    item = data.groupby('item', sort=False, observed=True)
    query = data.groupby('query', sort=False, observed=True)
    pair = data.groupby(['query', 'item'], sort=False, observed=True)
    result = np.empty((len(data), len(GLOBAL_NAMES)), dtype=np.float32)
    result[:, 0] = np.log1p(item['pctr'].transform('size').to_numpy() / window_days)
    result[:, 1] = np.log1p(item['query'].transform('nunique').to_numpy() / window_days)
    result[:, 2] = item['day'].transform('nunique').to_numpy() / window_days
    result[:, 3] = data.pctr.to_numpy() / np.maximum(item.pctr.transform('mean').to_numpy(), 1e-8)
    result[:, 4] = item.pctr.transform('std').fillna(0).to_numpy()
    searches = query['search'].transform('nunique').to_numpy()
    result[:, 5] = np.log1p(searches / window_days)
    result[:, 6] = query['day'].transform('nunique').to_numpy() / window_days
    pair_shows = pair['pctr'].transform('size').to_numpy()
    result[:, 7] = np.log1p(pair_shows / window_days)
    result[:, 8] = pair_shows / np.maximum(searches, 1)
    median = query.price.transform('median').to_numpy()
    result[:, 9] = np.log1p(np.maximum(data.price.to_numpy(), 0)) - np.log1p(np.maximum(median, 0))
    result[:, 10] = data.pctr.to_numpy() / np.maximum(query.pctr.transform('mean').to_numpy(), 1e-8)
    result[:, 11] = np.log1p(np.maximum(median, 0))
    if np.isinf(result).any():
        raise ValueError('Infinite global features')
    return result


def prepare_source(split):
    """Compact raw arrays, including zero-action searches; target is never read."""
    _, _, _, info = load_cache(split)
    dest = ROOT / 'cache/global_source' / split
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / 'manifest.json'
    sig = {'base': info['signature'], 'global_sha256': code_hash()}
    if manifest_path.exists() and json.loads(manifest_path.read_text())['signature'] == sig:
        return dest
    manifest_path.unlink(missing_ok=True)
    count = info['source_rows']
    arrays = {name: np.lib.format.open_memmap(dest / f'{name}.npy', mode='w+', dtype=dtype, shape=(count,))
              for name, dtype in [('item', 'S24'), ('query', 'int32'), ('day', 'uint8'),
                                  ('price', 'float32'), ('pctr', 'float32'), ('search', 'int32')]}
    vocabulary, starts, search_ids = {}, [], []
    previous = None
    offset = group_count = 0
    start = time.monotonic()
    for chunk in pd.read_csv(ROOT / 'data' / f'{split}.csv.gz', usecols=RAW_COLUMNS,
                             chunksize=100000, keep_default_na=False,
                             dtype={'search_id': str, 'item_id': str, 'query': str,
                                    'day': 'uint8', 'price': 'float32', 'pctr': 'float32'}):
        end = offset + len(chunk)
        sids = chunk.search_id.to_numpy(dtype='S24')
        boundary = np.r_[True, sids[1:] != sids[:-1]]
        if previous is not None:
            boundary[0] = sids[0] != previous
        first = np.flatnonzero(boundary)
        starts.extend((offset + first).tolist())
        search_ids.extend(sids[first].tolist())
        arrays['search'][offset:end] = group_count + np.cumsum(boundary, dtype=np.int32) - 1
        group_count += len(first)
        previous = sids[-1]
        arrays['item'][offset:end] = chunk.item_id.to_numpy(dtype='S24')
        arrays['query'][offset:end] = np.fromiter(
            (vocabulary.setdefault(q, len(vocabulary)) for q in chunk['query']), dtype=np.int32, count=len(chunk))
        for column in ('day', 'price', 'pctr'):
            arrays[column][offset:end] = chunk[column].to_numpy()
        offset = end
    ids = np.asarray(search_ids, dtype='S24')
    if offset != count or len(ids) != info['source_groups'] or (ids[1:] <= ids[:-1]).any():
        raise ValueError('Raw source size/order mismatch')
    for array in arrays.values():
        array.flush()
    np.save(dest / 'starts.npy', np.asarray(starts + [count], dtype=np.int64))
    np.save(dest / 'search_ids.npy', ids)
    manifest_path.write_text(json.dumps({'signature': sig, 'columns_read': RAW_COLUMNS,
                                        'rows': count, 'groups': group_count,
                                        'queries': len(vocabulary)}, indent=2))
    print(f'global source/{split}: {count:,} rows, {group_count:,} searches, '
          f'{len(vocabulary):,} queries; {time.monotonic()-start:.0f}s', flush=True)
    return dest


def aligned_source_rows(source, groups, count):
    ids = np.load(source / 'search_ids.npy', mmap_mode='r')
    starts = np.load(source / 'starts.npy', mmap_mode='r')
    items = np.load(source / 'item.npy', mmap_mode='r')
    positions = np.searchsorted(ids, groups['search_ids'])
    if (positions >= len(ids)).any() or not np.array_equal(ids[positions], groups['search_ids']):
        raise ValueError('Cached searches absent from full source')
    if not np.array_equal(np.diff(starts)[positions], groups['sizes']):
        raise ValueError('Candidate counts differ')
    rows = np.empty(count, dtype=np.int64)
    offset = 0
    for position, size in zip(positions, groups['sizes']):
        first, last = starts[position:position+2]
        rows[offset:offset+size] = first + np.argsort(items[first:last], kind='stable')
        offset += size
    return rows


def prepare_global(split, version, validation_day=None):
    _, _, groups, info = load_cache(split)
    x, names = load_enriched(split, 'lex_v2')
    dest = ROOT / 'cache' / version / split
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / 'manifest.json'
    context = {'generator': 'global_features', 'code_sha256': code_hash(),
               'validation_day': validation_day, 'base_version': 'lex_v2',
               'source': 'ALL raw impressions; no target column read',
               'rule': 'Separate train/validation or train/test windows; counts per calendar day; '
                       'uses future unlabelled impressions within each window'}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get('global_context') == context and old['signature'] == signature(info):
            print(f'{version}/{split}: cache exists', flush=True)
            return
        raise ValueError('Global cache differs; use a new version')
    source = prepare_source(split)
    rows = aligned_source_rows(source, groups, len(x))
    cached_items = np.memmap(ROOT / 'cache' / split / 'items.bin', dtype='S24', mode='r', shape=(len(x),))
    if not np.array_equal(np.load(source / 'item.npy', mmap_mode='r')[rows], cached_items):
        raise ValueError('Candidate item alignment mismatch')
    raw = {name: np.load(source / f'{name}.npy', mmap_mode='r')
           for name in ('item', 'query', 'day', 'price', 'pctr', 'search')}
    # Compact full item IDs into integer groups once; never truncate/hash the IDs.
    keys, item_codes = np.unique(raw['item'], return_inverse=True)
    del keys
    raw['item'] = item_codes.astype(np.int32)
    del item_codes
    row_days = raw['day'][rows]
    days = raw['day']
    if validation_day is None:
        windows = [(np.ones(len(days), dtype=bool), int(days.max()-days.min()+1), 'full')]
    else:
        if split != 'train':
            raise ValueError('Validation caches apply only to train')
        windows = [(days < validation_day, int(validation_day-days.min()), 'training'),
                   (days == validation_day, 1, 'validation')]
    output = np.memmap(dest / 'features.bin.tmp', mode='w+', dtype=np.float32,
                       shape=(len(x), len(names)+len(GLOBAL_NAMES)))
    for first in range(0, len(x), 20000):
        last = min(first+20000, len(x))
        output[first:last, :len(names)] = x[first:last]
        output[first:last, len(names):] = np.nan
    for mask, length, label in windows:
        start = time.monotonic()
        indices = np.flatnonzero(mask)
        if not len(indices):
            raise ValueError('Empty statistics window')
        data = pd.DataFrame({name: values[indices] for name, values in raw.items()}, copy=False)
        print(f'{version}/{split}/{label}: statistics from ALL {len(data):,} rows over {length} days', flush=True)
        more = build_window_features(data, length)
        cached_mask = mask[rows]
        local_rows = np.searchsorted(indices, rows[cached_mask])
        output[cached_mask, len(names):] = more[local_rows]
        print(f'{version}/{split}/{label}: done in {time.monotonic()-start:.0f}s', flush=True)
        del data, more, local_rows, indices
        gc.collect()
    expected = np.ones(len(x), dtype=bool) if validation_day is None else row_days <= validation_day
    if not np.isfinite(output[expected, len(names):]).all():
        raise ValueError('Missing/nonfinite global features in used rows')
    output.flush()
    del output
    (dest / 'features.bin.tmp').replace(dest / 'features.bin')
    manifest_path.write_text(json.dumps({'signature': signature(info), 'rows': len(x),
                                        'feature_names': names+GLOBAL_NAMES,
                                        'global_context': context}, indent=2))
    print(f'{version}/{split}: ready, {len(names)+len(GLOBAL_NAMES)} features', flush=True)


def load_model_features(split, version, validation_day=None, full=False):
    """Read lexical/other caches; additionally enforce global fold and code safety."""
    manifest = json.loads((ROOT / 'cache' / version / split / 'manifest.json').read_text())
    context = manifest.get('global_context')
    if context:
        expected_day = None if full else validation_day
        if context['code_sha256'] != code_hash() or context['validation_day'] != expected_day:
            raise ValueError('Global feature code/fold mismatch; regenerate the matching cache')
    return load_enriched(split, version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-day', type=int, choices=[3, 4])
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--version')
    args = parser.parse_args()
    if args.full == (args.validation_day is not None):
        parser.error('Choose exactly one of --full or --validation-day')
    version = args.version or ('global_v4_full' if args.full else f'global_v4_day{args.validation_day}')
    for split in (('train', 'test') if args.full else ('train',)):
        prepare_global(split, version, args.validation_day)
