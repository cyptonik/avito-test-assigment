"""Evaluate seven added pctr features at the committed 643-tree capacity."""
import argparse
import fcntl
import json
import subprocess
import sys
import traceback
from datetime import datetime, timezone

import numpy as np

from compare_predictions import compare, per_search
from extra_features import prepare_extra
from global_features import prepare_global
from pctr_features import PCTR_NAMES, prepare_pctr
from prepare import prepare
from ranking import ROOT
from run_more_trees import fit, save, sha

NAME = 'catboost_pctr_v5'
DIRECTORY = ROOT / 'reports/experiments/pctr_v5'


def status(stage, **details):
    print(stage, details, flush=True)
    save(DIRECTORY / 'status.json', {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details})


def reference(day, expected, threads):
    path = ROOT / 'reports/experiments/more_trees' / f'reference_day{day}_predictions.npz'
    if not path.exists():
        fit('catboost_global_v4_reference643', day, 643, threads, fixed=True)
        path = ROOT / 'reports' / f'catboost_global_v4_reference643_day{day}_predictions.npz'
    with np.load(path, allow_pickle=False) as data:
        metric = per_search(data['target'], data['scores'], data['group_sizes']).mean()
    if abs(metric-expected) > 1e-10:
        raise ValueError('Reference differs from the committed global_v4 validation score')
    return path


def run(args):
    original = json.loads((ROOT / 'reports/final_result.json').read_text())
    def protect():
        for artifact in original['artifacts'].values():
            if sha(ROOT / artifact['path']) != artifact['sha256']:
                raise ValueError('Committed final artifact changed: '+artifact['path'])
    protect()
    status('preparing_train_features', fixed_trees=643, added_features=PCTR_NAMES)
    prepare('train')
    prepare_extra('train', 'lex_v2')
    result = {'experiment': NAME, 'fixed_trees': 643, 'features': 96, 'added_features': PCTR_NAMES,
              'days': {}, 'submission_threshold': .002,
              'limitation': 'Unlabelled batch statistics include later impressions within the same window.',
              'validation_note': 'Both days have already been exposed to feature/model selection.'}
    for day in (4, 3):
        prepare_global('train', f'global_v4_day{day}', day)
        version = prepare_pctr('train', day)
        status(f'training_day{day}', fixed_trees=643)
        fit(NAME, day, 643, args.threads, fixed=True, extra_version=version)
        baseline = original['validation']['days'][str(day)]['candidate_ndcg10']
        ref = reference(day, baseline, args.threads)
        candidate = ROOT / 'reports' / f'{NAME}_day{day}_predictions.npz'
        result['days'][str(day)] = compare(ref, candidate)
        save(DIRECTORY / 'comparison.json', {**result, 'complete': False})
    result['complete'] = True
    result['eligible_for_submission'] = all(
        value['delta'] >= .002 and value['delta_95pct_paired_bootstrap'][0] > 0
        for value in result['days'].values())
    save(DIRECTORY / 'comparison.json', result)
    if args.prepare_submission and result['eligible_for_submission']:
        status('preparing_full_fit', fixed_trees=643)
        prepare('test')
        prepare_extra('test', 'lex_v2')
        for split in ('train', 'test'):
            prepare_global(split, 'global_v4_full')
            prepare_pctr(split)
        fit(NAME, 4, 643, args.threads, full=True, extra_version='pctr_v5_full')
        csv = ROOT / 'submission' / f'{NAME}.csv'
        packed = ROOT / 'submission' / f'{NAME}-top10.txt'
        subprocess.run([sys.executable, str(ROOT / 'src/pack_submission.py'), str(csv),
                        '--candidates', str(ROOT / 'data/test.csv.gz'), '--output', str(packed)], check=True)
        subprocess.run([sys.executable, str(ROOT / 'src/verify_submission.py'), str(csv),
                        '--candidates', str(ROOT / 'data/test.csv.gz'), '--packed', str(packed)], check=True)
        result['new_artifacts'] = {str(p.relative_to(ROOT)): sha(p) for p in (csv, packed)}
        save(DIRECTORY / 'comparison.json', result)
    protect()
    status('complete', fixed_trees=643, eligible_for_submission=result['eligible_for_submission'],
           comparison=str((DIRECTORY / 'comparison.json').relative_to(ROOT)), platform_submissions=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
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
