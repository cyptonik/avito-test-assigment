"""Append frozen text relevance, within-search percentile and gap to pctr_v5."""
import hashlib
import json
from pathlib import Path

import numpy as np

from features import percentile
from global_features import load_model_features as load_base
from pctr_features import check_context as check_pctr
from prepare import load_cache
from ranking import ROOT

NAMES = ['bge_text_score', 'bge_text_search_percentile', 'bge_text_gap_best']
DIRECTORY = 'reranker_v7'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def build_text_features(pair_scores, pair_ids, group_sizes):
    pair_scores, pair_ids, sizes = map(np.asarray, (pair_scores, pair_ids, group_sizes))
    if (pair_scores.ndim != 1 or pair_ids.ndim != 1 or sizes.ndim != 1
            or pair_ids.dtype.kind not in 'iu' or sizes.dtype.kind not in 'iu'
            or (sizes <= 0).any() or sizes.sum() != len(pair_ids)
            or (pair_ids < 0).any() or (pair_ids >= len(pair_scores)).any()
            or not np.isfinite(pair_scores).all()):
        raise ValueError('Invalid text score mapping or group coverage')
    raw = pair_scores[pair_ids]
    output = np.empty((len(raw), len(NAMES)), dtype=np.float32)
    first = 0
    for size in sizes:
        last = first + size
        values = raw[first:last]
        output[first:last, 0] = values
        output[first:last, 1] = percentile(values)
        output[first:last, 2] = values.max()-values
        first = last
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite text features')
    return output


def check_context(info, split):
    context = info['reranker_context']
    root = ROOT / 'cache' / DIRECTORY
    paths = {'base_manifest_sha256': ROOT / 'cache' / context['base_version'] / split / 'manifest.json',
             'export_sha256': root / 'export.json',
             'result_sha256': root / 'gpu_result.json',
             'scores_sha256': root / 'pair_scores.npy',
             'mapping_sha256': root / f'{split}_pair_ids.npy',
             'generator_sha256': Path(__file__)}
    if any(context[key] != sha(path) for key, path in paths.items()):
        raise ValueError('Stale reranker cache: input, model result or generator changed')


def prepare_reranker(split, validation_day=None):
    base = 'pctr_v5_full' if validation_day is None else f'pctr_v5_day{validation_day}'
    version = 'reranker_v7_full' if validation_day is None else f'reranker_v7_day{validation_day}'
    x, names = load_base(split, base, validation_day, full=validation_day is None)
    _, _, groups, base_info = load_cache(split)
    base_path = ROOT / 'cache' / base / split / 'manifest.json'
    info = json.loads(base_path.read_text())
    check_pctr(info, split)
    root = ROOT / 'cache' / DIRECTORY
    export = json.loads((root / 'export.json').read_text())
    result = json.loads((root / 'gpu_result.json').read_text())
    identity = export['splits'][split]
    if (identity['rows'] != len(x) or identity['groups'] != len(groups['sizes'])
            or identity['base_signature'] != base_info['signature']
            or identity['items_sha256'] != sha(ROOT / 'cache' / split / 'items.bin')
            or identity['pair_ids_sha256'] != sha(root / f'{split}_pair_ids.npy')
            or result['pairs_sha256'] != export['pairs_sha256']
            or result['scores_sha256'] != sha(root / 'pair_scores.npy')
            or result['stage'] != 'complete' or not result['frozen_model'] or result['labels_used']):
        raise ValueError('Reranker scores do not match exported source/candidate rows')
    context = {'base_version': base, 'base_manifest_sha256': sha(base_path),
               'export_sha256': sha(root / 'export.json'), 'result_sha256': sha(root / 'gpu_result.json'),
               'scores_sha256': result['scores_sha256'],
               'mapping_sha256': sha(root / f'{split}_pair_ids.npy'),
               'generator_sha256': sha(Path(__file__)),
               'model': result['model'], 'revision': result['revision'],
               'max_length': result['max_length'], 'frozen_model': True,
               'labels_used_for_text_model': False}
    dest = ROOT / 'cache' / version / split
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()).get('reranker_context') != context:
            raise ValueError('Existing reranker cache differs; use a new version')
        check_context(json.loads(manifest.read_text()), split)
        return version
    scores = np.load(root / 'pair_scores.npy', allow_pickle=False)
    if len(scores) != export['unique_pairs']:
        raise ValueError('Wrong number of unique text scores')
    ids = np.load(root / f'{split}_pair_ids.npy', allow_pickle=False)
    more = build_text_features(scores, ids, groups['sizes'])
    output = np.memmap(dest / 'features.bin.tmp', mode='w+', dtype=np.float32,
                       shape=(len(x), len(names)+len(NAMES)))
    for first in range(0, len(x), 20000):
        last = min(first+20000, len(x))
        output[first:last, :len(names)] = x[first:last]
        output[first:last, len(names):] = more[first:last]
    output.flush()
    del output
    (dest / 'features.bin.tmp').replace(dest / 'features.bin')
    manifest.write_text(json.dumps({**info, 'feature_names': names+NAMES,
                                    'reranker_context': context}, indent=2)+'\n')
    print(version, split, len(x), 'rows', len(names)+len(NAMES), 'features', flush=True)
    return version
