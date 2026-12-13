"""Package a completed single-model experiment with portable, keyed test text scores."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from prepare import load_cache
from ranking import ROOT
from reranker_snapshot import candidate_hash


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=ROOT/'cache/text_v10')
    p.add_argument('--name', required=True)
    p.add_argument('--validation-name', required=True)
    args = p.parse_args()
    if Path(args.name).name != args.name:
        raise ValueError('Invalid model name')
    root = args.directory
    report_path = root/'results'/f'{args.name}_full.json'
    report = json.loads(report_path.read_text())
    if report['config']['name'] != args.name or report['config'].get('head'):
        raise ValueError('Unexpected model configuration')
    features = report['config'].get('embeddings', [])
    if any(key not in ('user', 'e5') for key in features):
        raise ValueError('Unexpected frozen encoder')
    source = root/'results'/f'{args.name}_full.cbm'
    if sha(source) != report['model_sha256']:
        raise ValueError('Full model fingerprint mismatch')
    if sha(root/'results'/f'{args.name}_test_scores.npy') != report['test_scores_sha256']:
        raise ValueError('Cluster prediction fingerprint mismatch')
    model_path = ROOT/'models'/source.name
    if model_path.exists():
        if sha(model_path) != sha(source):
            raise FileExistsError(model_path)
    else:
        shutil.copyfile(source, model_path)
    if features:
        _, _, groups, _ = load_cache('test')
        export = json.loads((ROOT/'cache/reranker_v7/export.json').read_text())
        mapping = ROOT/'cache/reranker_v7/test_pair_ids.npy'
        if sha(mapping) != export['splits']['test']['pair_ids_sha256']:
            raise ValueError('Canonical text mapping fingerprint mismatch')
        ids = np.load(mapping)
        if report['test_rows'] != len(ids):
            raise ValueError('Test row count differs')
        values, encoders = {}, {}
        for key in features:
            record = json.loads((root/f'{key}_result.json').read_text())
            path = root/f'{key}_cosine.npy'
            if (sha(path) != record['encoder']['cosine_sha256']
                    or record['pairs_sha256'] != export['pairs_sha256']
                    or report['sources'][key]['encoder'] != record['encoder']):
                raise ValueError('Frozen cosine fingerprint mismatch')
            values[key] = np.load(path)[ids]
            encoders[key] = record['encoder']
        metadata = {'version': 1, 'rows': len(ids), 'test_sha256': sha(ROOT/'data/test.csv.gz'),
                    'candidate_sha256': candidate_hash(groups, ROOT/'cache/test/items.bin'),
                    'encoders': encoders, 'labels_used': False}
        snapshot = ROOT/'models'/('embedding_'+'_'.join(features)+'_test_text.npz')
        if snapshot.exists():
            with np.load(snapshot, allow_pickle=False) as archive:
                if json.loads(str(archive['metadata'])) != metadata:
                    raise ValueError('Existing snapshot metadata differs')
                for key in features:
                    if not np.array_equal(values[key], archive[key]):
                        raise ValueError('Existing snapshot scores differ')
        else:
            np.savez_compressed(snapshot, **values, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    else:
        snapshot = ROOT/'models/reranker_v7_test_text.npz'
    dest = ROOT/'reports/experiments/text_v10'
    training = dest/f'{args.name}_training.json'
    shutil.copyfile(report_path, training)
    comparisons = json.loads((dest/'comparison.json').read_text())['variants']
    bundle = {'name': args.name, 'platform_result': None,
              'reference_platform_ndcg10': .32393690, 'features': features,
              'normalize_within_search': False,
              'feature_generator_sha256': sha(ROOT/'src/text_experiment_features.py'),
              'models': [{'path': str(model_path.relative_to(ROOT)), 'sha256': sha(model_path),
                          'features': features, 'weight': 1.}],
              'text_snapshot': {'path': str(snapshot.relative_to(ROOT)), 'sha256': sha(snapshot)},
              'training_report': str(training.relative_to(ROOT)),
              'validation': comparisons[args.validation_name]}
    path = dest/f'{args.name}.json'
    if path.exists() and json.loads(path.read_text()) != bundle:
        raise FileExistsError(path)
    path.write_text(json.dumps(bundle, indent=2)+'\n')
    print(path, flush=True)


if __name__ == '__main__':
    main()
