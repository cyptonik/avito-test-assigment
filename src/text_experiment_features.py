"""Append aligned embedding similarities or out-of-fold neural scores."""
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


def inner_day_splits(days, outer_day):
    """For a clean outer day, exclude it from EVERY inner training set."""
    days = np.asarray(days)
    past = days < outer_day
    if not past.any() or not (days == outer_day).any():
        raise ValueError('Empty outer train or validation')
    splits = []
    for held in sorted(np.unique(days[past])):
        fit = past & (days != held)
        score = days == held
        if not fit.any() or (fit & score).any() or (days[fit] >= outer_day).any():
            raise ValueError('Leaking/empty inner fold')
        splits.append((int(held), fit, score))
    splits.append((int(outer_day), past, days == outer_day))
    return splits
