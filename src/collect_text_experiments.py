"""Compare every completed temporal experiment with reranker_v7 per search."""
import argparse
import json
from pathlib import Path

from compare_predictions import compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    results = {}
    expected = {3: .3258776665005273, 4: .35086728680516804}
    for path in sorted(args.results.glob('*_day*.json')):
        record = json.loads(path.read_text())
        if 'config' not in record:
            continue
        config = record['config']
        day, name = config['day'], config['name']
        reference = args.results/f'baseline99_day{day}_predictions.npz'
        candidate = args.results/f'{name}_day{day}_predictions.npz'
        if not reference.exists():
            continue
        if name == 'baseline99':
            if abs(record['ndcg10']-expected[day]) > 1e-6:
                raise ValueError(f'Baseline reproduction mismatch on day {day}: {record["ndcg10"]}')
            continue
        result = compare(reference, candidate)
        result.update(trees=record['trees'], training_seconds=record['seconds'], config=config)
        results.setdefault(name, {})[str(day)] = result
    output = {'reference': 'reranker_v7, 99 features, 643 trees, seed42', 'variants': results,
              'note': 'Days have been reused for selection; intervals do not account for that selection.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2)+'\n')
    for name, days in results.items():
        print(name, ' | '.join(f'day{day}: {r["candidate_ndcg10"]:.8f} '
              f'delta={r["delta"]:+.8f} CI={r["delta_95pct_paired_bootstrap"]}' for day, r in days.items()))


if __name__ == '__main__':
    main()
