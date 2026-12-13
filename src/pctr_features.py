"""Seven additional batch pctr signals; full raw windows, without reading target."""
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from global_features import aligned_source_rows, load_model_features, prepare_source
from prepare import load_cache
from ranking import ROOT

PCTR_NAMES = ['item_relative_pctr_search_percentile', 'item_relative_pctr_gap_best',
              'item_pctr_percentile', 'item_pctr_vs_median', 'item_pctr_vs_max',
              'item_pctr_zscore', 'item_day_pctr_vs_mean']


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def code_hash():
    return sha(Path(__file__))


def build_pctr_features(data):
    item = data.groupby('item', sort=False, observed=True)['pctr']
    current = data.pctr.to_numpy()
    mean = item.transform('mean').to_numpy()
    relative = pd.Series(current/np.maximum(mean, 1e-8), index=data.index)
    search = relative.groupby(data['search'], sort=False, observed=True)
    std = item.transform('std').fillna(0).to_numpy()
    day_mean = data.groupby(['item', 'day'], sort=False, observed=True)['pctr'].transform('mean').to_numpy()
    result = np.column_stack([
        search.rank(method='average', pct=True).to_numpy(),
        search.transform('max').to_numpy()-relative.to_numpy(),
        item.rank(method='average', pct=True).to_numpy(),
        current/np.maximum(item.transform('median').to_numpy(), 1e-8),
        current/np.maximum(item.transform('max').to_numpy(), 1e-8),
        (current-mean)/np.maximum(std, 1e-8),
        current/np.maximum(day_mean, 1e-8),
    ]).astype(np.float32)
    if result.shape != (len(data), len(PCTR_NAMES)) or not np.isfinite(result).all():
        raise ValueError('Invalid extended pctr features')
    return result


def check_context(info, split):
    context = info.get('pctr_extension')
    if context:
        base = ROOT / 'cache' / context['base_version'] / split / 'manifest.json'
        if context['generator_sha256'] != code_hash() or context['base_manifest_sha256'] != sha(base):
            raise ValueError('Stale pctr extension cache; regenerate with a new version')


def prepare_pctr(split, validation_day=None):
    base = 'global_v4_full' if validation_day is None else f'global_v4_day{validation_day}'
    version = 'pctr_v5_full' if validation_day is None else f'pctr_v5_day{validation_day}'
    x, names = load_model_features(split, base, validation_day, full=validation_day is None)
    _, _, groups, _ = load_cache(split)
    base_path = ROOT / 'cache' / base / split / 'manifest.json'
    info = json.loads(base_path.read_text())
    context = {'generator_sha256': code_hash(), 'base_version': base,
               'base_manifest_sha256': sha(base_path), 'validation_day': validation_day,
               'source': 'ALL raw impressions; only item/day/search/pctr arrays are read',
               'percentile_ties': 'average rank divided by group size',
               'temporal_rule': 'Same separate windows as global_v4; includes later impressions in the window'}
    dest = ROOT / 'cache' / version / split
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / 'manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get('pctr_extension') != context:
            raise ValueError('Pctr cache differs; use a new version')
        check_context(previous, split)
        return version
    source = prepare_source(split)
    raw = {name: np.load(source / f'{name}.npy', mmap_mode='r')
           for name in ('item', 'day', 'search', 'pctr')}
    _, item_codes = np.unique(raw['item'], return_inverse=True)
    raw['item'] = item_codes.astype(np.int32)
    del item_codes
    rows = aligned_source_rows(source, groups, len(x))
    output = np.memmap(dest / 'features.bin.tmp', mode='w+', dtype=np.float32,
                       shape=(len(x), len(names)+len(PCTR_NAMES)))
    for first in range(0, len(x), 20000):
        last = min(first+20000, len(x))
        output[first:last, :len(names)] = x[first:last]
        output[first:last, len(names):] = np.nan
    windows = ([np.ones(len(raw['day']), dtype=bool)] if validation_day is None else
               [raw['day'] < validation_day, raw['day'] == validation_day])
    for mask in windows:
        indices = np.flatnonzero(mask)
        data = pd.DataFrame({name: values[indices] for name, values in raw.items()}, copy=False)
        values = build_pctr_features(data)
        cached_mask = mask[rows]
        local = np.searchsorted(indices, rows[cached_mask])
        output[cached_mask, len(names):] = values[local]
        print(f'{version}/{split}: {len(indices):,} raw rows -> {cached_mask.sum():,} cached rows', flush=True)
        del data, values, local, indices
        gc.collect()
    expected = np.ones(len(x), dtype=bool) if validation_day is None else raw['day'][rows] <= validation_day
    if not np.isfinite(output[expected, len(names):]).all():
        raise ValueError('Incomplete pctr features')
    output.flush()
    del output
    (dest / 'features.bin.tmp').replace(dest / 'features.bin')
    manifest_path.write_text(json.dumps({**info, 'feature_names': names+PCTR_NAMES,
                                         'pctr_extension': context}, indent=2))
    return version
