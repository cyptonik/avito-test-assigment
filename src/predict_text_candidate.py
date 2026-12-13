"""Reproduce a text candidate from fingerprinted model(s) and compact test scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker

from extra_features import prepare_extra
from feature_cache import load_model_features
from global_features import prepare_global
from pctr_features import prepare_pctr
from prepare import prepare, load_cache
from ranking import ROOT
from reranker_snapshot import candidate_hash, prepare_test_snapshot
from text_experiment_features import append_score_features, score_names
from train import frame


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def normalize_by_search(scores, sizes):
    values = np.asarray(scores, dtype=np.float64).copy()
    first = 0
    for size in sizes:
        last = first+int(size)
        group = values[first:last]
        group -= group.mean()
        std = group.std()
        if std > 0:
            group /= std
        first = last
    if first != len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid ensemble score coverage')
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    predict(args.bundle, args.output, args.threads)


def predict(bundle_path, output, threads=4):
    """Predict from a verified bundle without fitting any model."""
    if output.exists():
        raise FileExistsError(output)
    bundle = json.loads(bundle_path.read_text())
    if bundle.get('feature_generator_sha256') != sha(ROOT/'src/text_experiment_features.py'):
        raise ValueError('Text feature generator fingerprint mismatch')
    prepare('test')
    prepare_extra('test', 'lex_v2')
    prepare_global('test', 'global_v4_full')
    prepare_pctr('test')
    version = prepare_test_snapshot()
    base, names = load_model_features('test', version, full=True)
    base_names = list(names)
    _, _, groups, _ = load_cache('test')
    path = ROOT/bundle['text_snapshot']['path']
    if sha(path) != bundle['text_snapshot']['sha256']:
        raise ValueError('Text snapshot fingerprint mismatch')
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata']))
        if (metadata['rows'] != len(base)
                or metadata['test_sha256'] != sha(ROOT/'data/test.csv.gz')
                or metadata['candidate_sha256'] != candidate_hash(groups, ROOT/'cache/test/items.bin')):
            raise ValueError('Snapshot does not match test candidate keys')
        more = []
        for key in bundle.get('features', []):
            more.append(append_score_features(archive[key], groups['sizes']))
            names += score_names(key+'_cosine')
    x = np.column_stack([base]+more) if more else base
    scores = np.zeros(len(x), np.float64)
    weights = np.asarray([m.get('weight', 1.) for m in bundle['models']], np.float64)
    if not len(weights) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Invalid model weights')
    weights /= weights.sum()
    for record, weight in zip(bundle['models'], weights):
        model_path = ROOT/record['path']
        if sha(model_path) != record['sha256']:
            raise ValueError('Model fingerprint mismatch')
        model = CatBoostRanker()
        model.load_model(model_path)
        expected_names = list(base_names)
        for key in record.get('features', bundle.get('features', [])):
            expected_names += score_names(key+'_cosine')
        if model.feature_names_ != expected_names or any(n not in names for n in expected_names):
            raise ValueError('Model feature names/order mismatch')
        columns = [names.index(n) for n in expected_names]
        prediction = np.empty(len(x), np.float64)
        for first in range(0, len(x), 20000):
            last = min(first+20000, len(x))
            prediction[first:last] = model.predict(frame(x[first:last, columns], expected_names), thread_count=threads)
        if bundle.get('normalize_within_search', False):
            prediction = normalize_by_search(prediction, groups['sizes'])
        scores += weight*prediction
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite predictions')
    items = np.memmap(ROOT/'cache/test/items.bin', dtype='S24', mode='r', shape=(len(x),))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['search_id', 'item_id', 'score'])
        first = 0
        for sid, size in zip(groups['search_ids'], groups['sizes']):
            last = first+int(size)
            writer.writerows((sid.decode(), item.decode(), format(float(value), '.17g'))
                             for item, value in zip(items[first:last], scores[first:last]))
            first = last
    print(output, len(scores), sha(output), flush=True)


if __name__ == '__main__':
    main()
