"""Predefined three-seed pctr_v5 ensemble, evaluated against seed 42 on both days."""
import argparse
import fcntl
import json
import subprocess
import sys
import traceback
from datetime import datetime, timezone

from compare_predictions import compare
from pctr_features import prepare_pctr
from ranking import ROOT
from run_more_trees import fit, save, sha
from seed_ensemble import blend_csv, blend_predictions

NAME = 'catboost_pctr_v5_ensemble3'
SEEDS = [42, 17, 2026]
DIRECTORY = ROOT / 'reports/experiments/seed_ensemble'


def status(stage, **details):
    print(stage, details, flush=True)
    save(DIRECTORY / 'status.json', {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details})


def name(seed):
    return 'catboost_pctr_v5' if seed == 42 else f'catboost_pctr_v5_seed{seed}'


def run(args):
    original = json.loads((ROOT / 'reports/final_result.json').read_text())
    pctr = json.loads((ROOT / 'reports/experiments/pctr_v5/comparison.json').read_text())
    protected = {v['path']: v['sha256'] for v in original['artifacts'].values()}
    protected.update(pctr['new_artifacts'])
    pctr_model = ROOT / 'models/catboost_pctr_v5_full.cbm'
    protected[str(pctr_model.relative_to(ROOT))] = sha(pctr_model)
    def protect():
        for path, digest in protected.items():
            if sha(ROOT / path) != digest:
                raise ValueError('Selected artifact changed: '+path)
    protect()
    for seed in SEEDS[1:]:
        for day in (4, 3):
            version = prepare_pctr('train', day)
            status(f'training_day{day}', seed=seed, fixed_trees=643)
            fit(name(seed), day, 643, args.threads, fixed=True, extra_version=version, seed=seed)
    status('paired_bootstrap', seeds=SEEDS)
    result = {'experiment': NAME, 'seeds': SEEDS, 'trees_per_model': 643,
              'score_averaging': 'Equal weights after within-search z-score normalization',
              'days': {}, 'submission_threshold_vs_pctr_v5': .002,
              'note': 'Both days already exposed to model selection; batch pctr features retain later impressions.'}
    for day in (3, 4):
        paths = [ROOT / 'reports' / f'{name(seed)}_day{day}_predictions.npz' for seed in SEEDS]
        output = DIRECTORY / f'day{day}_predictions.npz'
        blend_predictions(paths, output)
        old = ROOT / 'reports/experiments/more_trees' / f'reference_day{day}_predictions.npz'
        result['days'][str(day)] = {'vs_pctr_v5': compare(paths[0], output),
                                   'vs_global_v4': compare(old, output)}
    result['eligible_for_submission'] = all(
        v['vs_pctr_v5']['delta'] >= .002 and v['vs_pctr_v5']['delta_95pct_paired_bootstrap'][0] > 0
        for v in result['days'].values())
    save(DIRECTORY / 'comparison.json', result)
    if args.prepare_submission and result['eligible_for_submission']:
        for seed in SEEDS[1:]:
            status('training_full', seed=seed, fixed_trees=643)
            prepare_pctr('train')
            prepare_pctr('test')
            fit(name(seed), 4, 643, args.threads, full=True, extra_version='pctr_v5_full', seed=seed)
        csv = ROOT / 'submission' / f'{NAME}.csv'
        packed = ROOT / 'submission' / f'{NAME}-top10.txt'
        blend_csv([ROOT / 'submission' / f'{name(seed)}.csv' for seed in SEEDS], csv)
        subprocess.run([sys.executable, str(ROOT / 'src/pack_submission.py'), str(csv),
                        '--candidates', str(ROOT / 'data/test.csv.gz'), '--output', str(packed)], check=True)
        subprocess.run([sys.executable, str(ROOT / 'src/verify_submission.py'), str(csv),
                        '--candidates', str(ROOT / 'data/test.csv.gz'), '--packed', str(packed)], check=True)
        result['new_artifacts'] = {str(p.relative_to(ROOT)): sha(p) for p in (csv, packed)}
        save(DIRECTORY / 'comparison.json', result)
    protect()
    status('complete', eligible_for_submission=result['eligible_for_submission'],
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
