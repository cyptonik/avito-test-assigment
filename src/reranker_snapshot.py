"""Portable frozen test text scores, bound to source bytes and candidate order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from global_features import load_model_features as load_base
from pctr_features import check_context as check_pctr
from prepare import load_cache
from ranking import ROOT
from reranker_features import NAMES, build_text_features
import reranker_features

ARTIFACT = ROOT / 'models/reranker_v7_test_text.npz'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def candidate_hash(groups, items_path):
    digest = hashlib.sha256()
    digest.update(np.asarray(groups['search_ids'], dtype='S24').tobytes())
    digest.update(np.asarray(groups['sizes'], dtype='<i8').tobytes())
    with items_path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_scores(scores, metadata, rows, keys, source):
    if (scores.shape != (rows,) or not np.isfinite(scores).all()
            or metadata['rows'] != rows or metadata['candidate_sha256'] != keys
            or metadata['test_sha256'] != source or metadata['version'] != 1):
        raise ValueError('Frozen text scores do not match test data/candidate order')


def export():
    if ARTIFACT.exists():
        raise FileExistsError(ARTIFACT)
    from feature_cache import load_model_features
    x, names = load_model_features('test', 'reranker_v7_full', full=True)
    _, _, groups, _ = load_cache('test')
    if names[-3:] != NAMES:
        raise ValueError('Unexpected reranker feature order')
    info = json.loads((ROOT / 'cache/reranker_v7_full/test/manifest.json').read_text())
    context = info['reranker_context']
    metadata = {'version': 1, 'rows': len(x), 'source_model': context['model'],
                'revision': context['revision'], 'max_length': context['max_length'],
                'candidate_sha256': candidate_hash(groups, ROOT / 'cache/test/items.bin'),
                'test_sha256': sha(ROOT / 'data/test.csv.gz'),
                'gpu_scores_sha256': context['scores_sha256'], 'labels_used': False}
    np.savez_compressed(ARTIFACT, scores=np.asarray(x[:, -3], dtype=np.float32),
                        metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    print(ARTIFACT, ARTIFACT.stat().st_size, sha(ARTIFACT), flush=True)


def check_context(info, split):
    if split != 'test':
        raise ValueError('Frozen test snapshot cannot be used for training')
    context = info['text_snapshot_context']
    base = ROOT / 'cache/pctr_v5_full/test/manifest.json'
    if (context['artifact_sha256'] != sha(ARTIFACT)
            or context['generator_sha256'] != sha(Path(__file__))
            or context['text_generator_sha256'] != sha(Path(reranker_features.__file__))
            or context['base_manifest_sha256'] != sha(base)):
        raise ValueError('Stale frozen test feature cache')


def prepare_test_snapshot():
    x, names = load_base('test', 'pctr_v5_full', full=True)
    _, _, groups, _ = load_cache('test')
    base_path = ROOT / 'cache/pctr_v5_full/test/manifest.json'
    info = json.loads(base_path.read_text())
    check_pctr(info, 'test')
    with np.load(ARTIFACT, allow_pickle=False) as archive:
        scores = archive['scores']
        metadata = json.loads(str(archive['metadata']))
    validate_scores(scores, metadata, len(x), candidate_hash(groups, ROOT / 'cache/test/items.bin'),
                    sha(ROOT / 'data/test.csv.gz'))
    context = {'artifact_sha256': sha(ARTIFACT), 'generator_sha256': sha(Path(__file__)),
               'text_generator_sha256': sha(Path(reranker_features.__file__)),
               'base_manifest_sha256': sha(base_path), 'source': metadata}
    dest = ROOT / 'cache/reranker_v7_snapshot/test'
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / 'manifest.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous.get('text_snapshot_context') != context:
            raise ValueError('Frozen test cache differs; regenerate it')
        check_context(previous, 'test')
        return 'reranker_v7_snapshot'
    more = build_text_features(scores, np.arange(len(scores), dtype=np.int32), groups['sizes'])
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
                                    'text_snapshot_context': context}, indent=2)+'\n')
    return 'reranker_v7_snapshot'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    export() if args.export else prepare_test_snapshot()
