"""Equal-weight seed averaging after score normalization within each search."""
import csv
from contextlib import ExitStack
from itertools import groupby, zip_longest

import numpy as np


def normalize_grouped(scores, sizes):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or sum(sizes) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Invalid grouped scores')
    result, offset = np.empty_like(scores), 0
    for size in sizes:
        if size <= 0:
            raise ValueError('Empty search')
        end = offset+int(size)
        group = scores[offset:end]
        result[offset:end] = (group-group.mean())/max(float(group.std()), 1e-8)
        offset = end
    return result


def blend_predictions(paths, output):
    with ExitStack() as stack:
        data = [stack.enter_context(np.load(path, allow_pickle=False)) for path in paths]
        first = data[0]
        for candidate in data[1:]:
            for key in ('search_ids', 'group_sizes', 'target'):
                if not np.array_equal(first[key], candidate[key]):
                    raise ValueError('Seed predictions are misaligned: '+key)
        score = np.mean([normalize_grouped(v['scores'], v['group_sizes']) for v in data], axis=0)
        np.savez_compressed(output, scores=score, target=first['target'],
                            search_ids=first['search_ids'], group_sizes=first['group_sizes'])


def blend_csv(paths, output):
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_suffix('.csv.tmp')
    try:
        with ExitStack() as stack:
            sources = [csv.DictReader(stack.enter_context(path.open(newline=''))) for path in paths]
            dest = stack.enter_context(temporary.open('x', newline=''))
            writer = csv.writer(dest)
            writer.writerow(['search_id', 'item_id', 'score'])
            def rows():
                for records in zip_longest(*sources):
                    if any(row is None for row in records):
                        raise ValueError('Seed CSV lengths differ')
                    key = (records[0]['search_id'], records[0]['item_id'])
                    if any((row['search_id'], row['item_id']) != key for row in records[1:]):
                        raise ValueError('Seed CSV keys differ')
                    yield key, [float(row['score']) for row in records]
            for sid, records in groupby(rows(), key=lambda row: row[0][0]):
                group = list(records)
                values = np.asarray([row[1] for row in group])
                score = np.mean([normalize_grouped(values[:, j], [len(group)])
                                 for j in range(values.shape[1])], axis=0)
                writer.writerows((sid, row[0][1], format(float(s), '.17g')) for row, s in zip(group, score))
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
