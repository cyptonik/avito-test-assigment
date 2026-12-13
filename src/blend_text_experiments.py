"""Equal fixed-weight blends; normalize scores independently inside each search."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from predict_text_candidate import normalize_by_search
from ranking import grouped_ndcg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--members', nargs='+', required=True)
    args = p.parse_args()
    if Path(args.name).name != args.name:
        raise ValueError('Invalid output name')
    for day in [3, 4]:
        paths = [args.results/f'{name}_day{day}_predictions.npz' for name in args.members]
        if not all(path.exists() for path in paths):
            print('Pending members for day', day, flush=True)
            continue
        started = time.monotonic()
        first = dict(np.load(paths[0], allow_pickle=False))
        values = np.zeros(len(first['scores']), np.float64)
        for path in paths:
            current = dict(np.load(path, allow_pickle=False))
            for key in ['target', 'group_sizes', 'search_ids']:
                if not np.array_equal(first[key], current[key]):
                    raise ValueError('Blend key alignment mismatch')
            values += normalize_by_search(current['scores'], current['group_sizes'])/len(paths)
        destination = args.results/f'{args.name}_day{day}_predictions.npz'
        np.savez_compressed(destination, scores=values, **{key: first[key] for key in ['target', 'group_sizes', 'search_ids']})
        report = {'config': {'name': args.name, 'day': day, 'members': args.members,
                            'weights': [1/len(paths)]*len(paths), 'normalize_within_search': True},
                  'trees': [json.loads((args.results/f'{m}_day{day}.json').read_text())['trees'] for m in args.members],
                  'ndcg10': grouped_ndcg(first['target'], values, first['group_sizes']),
                  'seconds': time.monotonic()-started}
        (args.results/f'{args.name}_day{day}.json').write_text(json.dumps(report, indent=2)+'\n')
        print(args.name, day, report['ndcg10'], flush=True)


if __name__ == '__main__':
    main()
