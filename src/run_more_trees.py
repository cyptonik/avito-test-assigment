"""Run the 1500-tree experiment sequentially, preserving the committed global_v4."""
import argparse
import fcntl
import gc
import hashlib
import json
import subprocess
import sys
import traceback
from datetime import datetime, timezone

import numpy as np
from catboost import CatBoostRanker

from compare_predictions import compare, per_search
from extra_features import prepare_extra
from global_features import load_model_features, prepare_global
from prepare import load_cache, prepare
from ranking import ROOT
from train import frame

NAME = 'catboost_global_v4_long'
DIRECTORY = ROOT / 'reports/experiments/more_trees'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def status(stage, **details):
    print(stage, details, flush=True)
    save(DIRECTORY / 'status.json', {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details})


def fit(name, day, trees, threads, fixed=False, full=False, extra_version=None, seed=42):
    suffix = 'full' if full else f'day{day}'
    model = ROOT / 'models' / f'{name}_{suffix}.cbm'
    report = ROOT / 'reports' / f'{name}_{suffix}.json'
    extra = extra_version or ('global_v4_full' if full else f'global_v4_day{day}')
    if model.exists() and report.exists():
        info = json.loads(report.read_text())
        expected = {'iterations': trees, 'validation_day': day, 'threads': threads,
                    'fixed_iterations': fixed, 'full': full, 'extra': extra, 'seed': seed}
        if any(info['arguments'].get(k, 42 if k == 'seed' else None) != v for k, v in expected.items()):
            raise ValueError(f'Inconsistent completed experiment: {report}')
        if info['extra_manifest_sha256'] != sha(ROOT / 'cache' / extra / 'train/manifest.json'):
            raise ValueError('Feature cache changed since experiment')
        return info
    command = [sys.executable, '-u', str(ROOT / 'src/train.py'), '--name', name,
               '--extra', extra, '--validation-day', str(day), '--iterations', str(trees),
               '--threads', str(threads), '--seed', str(seed)]
    if fixed:
        command.append('--fixed-iterations')
    if full:
        command.append('--full')
    subprocess.run(command, cwd=ROOT, check=True)
    return json.loads(report.read_text())


def reference(day, expected, threads, candidate_trees):
    """Use a reproduced 643-tree prefix; independently refit if unavailable/different."""
    path = DIRECTORY / f'reference_day{day}_predictions.npz'
    if candidate_trees >= 643:
        x, names = load_model_features('train', f'global_v4_day{day}', day)
        _, y, groups, _ = load_cache('train')
        mask = groups['days'] == day
        rows = np.repeat(mask, groups['sizes'])
        model = CatBoostRanker()
        model.load_model(ROOT / 'models' / f'{NAME}_day{day}.cbm')
        prediction = model.predict(frame(x[rows], names), ntree_end=643, thread_count=threads)
        metric = float(per_search(y[rows], prediction, groups['sizes'][mask]).mean())
        if abs(metric-expected) <= 1e-10:
            np.savez_compressed(path, scores=prediction, target=y[rows],
                                search_ids=groups['search_ids'][mask], group_sizes=groups['sizes'][mask])
            return path
        del x, y, model
        gc.collect()
    info = fit('catboost_global_v4_reference643', day, 643, threads, fixed=True)
    if abs(info['model_ndcg10']-expected) > 1e-10:
        raise ValueError('Cannot reproduce committed global_v4 validation score')
    return ROOT / 'reports' / f'catboost_global_v4_reference643_day{day}_predictions.npz'


def run(args):
    original = json.loads((ROOT / 'reports/final_result.json').read_text())
    def protect_original():
        for artifact in original['artifacts'].values():
            if sha(ROOT / artifact['path']) != artifact['sha256']:
                raise ValueError('Committed final artifact changed: '+artifact['path'])
    protect_original()
    status('preparing_train_features')
    prepare('train')
    prepare_extra('train', 'lex_v2')
    prepare_global('train', 'global_v4_day4', 4)
    status('training_day4', budget=args.budget)
    day4 = fit(NAME, 4, args.budget, args.threads)
    trees = day4['trees']
    status('training_day3', fixed_trees=trees)
    prepare_global('train', 'global_v4_day3', 3)
    fit(NAME, 3, trees, args.threads, fixed=True)
    status('paired_bootstrap', fixed_trees=trees)
    result = {'experiment': NAME, 'budget': args.budget, 'selected_trees_on_day4': trees,
              'days': {}, 'submission_threshold': .002,
              'note': 'Day4 selects tree count; day3 evaluates that fixed count. Both days have prior experiment selection exposure.'}
    for day in (3, 4):
        baseline = original['validation']['days'][str(day)]['candidate_ndcg10']
        ref = reference(day, baseline, args.threads, trees)
        candidate = ROOT / 'reports' / f'{NAME}_day{day}_predictions.npz'
        result['days'][str(day)] = compare(ref, candidate)
    result['eligible_for_submission'] = all(
        v['delta'] >= .002 and v['delta_95pct_paired_bootstrap'][0] > 0
        for v in result['days'].values())
    save(DIRECTORY / 'comparison.json', result)
    if args.prepare_submission and result['eligible_for_submission']:
        status('preparing_full_fit', fixed_trees=trees)
        prepare('test')
        prepare_extra('test', 'lex_v2')
        prepare_global('train', 'global_v4_full')
        prepare_global('test', 'global_v4_full')
        fit(NAME, 4, trees, args.threads, full=True)
        csv = ROOT / 'submission' / f'{NAME}.csv'
        packed = ROOT / 'submission' / f'{NAME}-top10.txt'
        subprocess.run([sys.executable, str(ROOT / 'src/pack_submission.py'), str(csv),
                        '--candidates', str(ROOT / 'data/test.csv.gz'), '--output', str(packed)], check=True)
        subprocess.run([sys.executable, str(ROOT / 'src/verify_submission.py'), str(csv),
                        '--candidates', str(ROOT / 'data/test.csv.gz'), '--packed', str(packed)], check=True)
        result['new_artifacts'] = {str(p.relative_to(ROOT)): sha(p) for p in (csv, packed)}
        save(DIRECTORY / 'comparison.json', result)
    protect_original()
    status('complete', selected_trees=trees, eligible_for_submission=result['eligible_for_submission'],
           comparison=str((DIRECTORY / 'comparison.json').relative_to(ROOT)), platform_submissions=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', type=int, default=1500)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--prepare-submission', action='store_true')
    args = parser.parse_args()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    lock = (DIRECTORY / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        run(args)
    except Exception:
        status('failed', traceback=traceback.format_exc())
        raise
