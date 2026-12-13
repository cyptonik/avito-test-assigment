"""Append frozen text similarity, its percentile and gap inside each search."""
import numpy as np


def append_score_features(scores, sizes):
    scores, sizes = np.asarray(scores), np.asarray(sizes)
    if scores.ndim != 1 or sizes.ndim != 1 or (sizes <= 0).any() or sizes.sum() != len(scores):
        raise ValueError('Scores and whole-search sizes differ')
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite text scores')
    result = np.empty((len(scores), 3), np.float32)
    first = 0
    for size in sizes:
        last = first+int(size)
        values = scores[first:last]
        # Average ranks for ties, matching the original feature generator.
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        ranks = np.cumsum(counts)-counts+(counts-1)/2
        result[first:last, 0] = values
        result[first:last, 1] = ranks[inverse]/max(int(size)-1, 1)
        result[first:last, 2] = values.max()-values
        first = last
    return result


def score_names(prefix):
    return [prefix+'_score', prefix+'_search_percentile', prefix+'_gap_best']
