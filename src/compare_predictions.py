"""Paired-search NDCG comparison of saved predictions, with bounded-memory bootstrap."""
import numpy as np

from ranking import query_ndcg


def per_search(target, scores, sizes):
    if sum(sizes) != len(target) or len(target) != len(scores):
        raise ValueError('Group sizes do not cover predictions')
    result, offset = [], 0
    for size in sizes:
        end = offset + int(size)
        value = query_ndcg(target[offset:end], scores[offset:end])
        if value is None:
            raise ValueError('Expected active validation searches')
        result.append(value)
        offset = end
    return np.asarray(result)


def compare(reference, candidate, samples=5000, seed=42):
    with np.load(reference, allow_pickle=False) as a, np.load(candidate, allow_pickle=False) as b:
        for key in ('search_ids', 'group_sizes', 'target'):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f'Prediction alignment differs: {key}')
        left = per_search(a['target'], a['scores'], a['group_sizes'])
        right = per_search(b['target'], b['scores'], b['group_sizes'])
    difference = right-left
    if not len(difference) or samples < 1:
        raise ValueError('Expected nonempty searches and a positive bootstrap sample count')
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for start in range(0, samples, 100):
        end = min(start+100, samples)
        indices = rng.integers(len(difference), size=(end-start, len(difference)))
        means[start:end] = difference[indices].mean(axis=1)
    return {'reference_ndcg10': float(left.mean()), 'candidate_ndcg10': float(right.mean()),
            'delta': float(difference.mean()),
            'delta_95pct_paired_bootstrap': np.quantile(means, [.025, .975]).tolist(),
            'bootstrap_fraction_positive': float((means > 0).mean()),
            'active_searches': len(difference), 'samples': samples, 'seed': seed,
            'note': 'Conditional search bootstrap; excludes model selection, user/query dependence and temporal shift.'}
