"""Features use only the current search and its supplied history; no target statistics."""
import re

import numpy as np

NUMERIC = [
    'pctr', 'price', 'item_age_days', 'category', 'location_id', 'user_known',
    'user_history_present', 'user_views_7d', 'user_item_views_7d', 'user_logcat_views_7d',
    'user_item_hours_since_view', 'user_logcat_view_share_7d', 'user_logcat_hours_since_view',
    'user_logcat_median_view_price_7d', 'price_vs_user_logcat_median_7d',
]
LOG_COLUMNS = ['price', 'item_age_days', 'user_views_7d', 'user_item_views_7d',
               'user_logcat_views_7d', 'user_item_hours_since_view',
               'user_logcat_hours_since_view', 'user_logcat_median_view_price_7d']
GROUP_FEATURES = ['search_size', 'pctr_percentile', 'pctr_zscore', 'pctr_gap_to_best',
                  'log_price_vs_search_median', 'price_percentile', 'age_percentile',
                  'abs_price_vs_user_median', 'item_view_share', 'item_previously_viewed']
TEXT_FEATURES = ['query_length', 'title_length', 'query_words', 'title_words',
                 'query_word_recall', 'title_word_precision', 'word_jaccard',
                 'prefix_recall', 'query_in_title', 'query_numbers', 'number_recall',
                 'title_extra_numbers', 'query_missing', 'title_missing', 'title_redacted']
FEATURE_NAMES = NUMERIC + ['log1p_' + name for name in LOG_COLUMNS] + GROUP_FEATURES + TEXT_FEATURES
CATEGORICAL = ['category', 'location_id']
WORDS = re.compile(r'[a-zа-я0-9]+')
NUMBERS = re.compile(r'\d+')


def normalize(text):
    return ' '.join(WORDS.findall(text.lower().replace('ё', 'е')))


def percentile(values):
    """Average ranks for ties; no dependence on candidate input order."""
    result = np.full(len(values), np.nan)
    good = np.isfinite(values)
    ordered = np.sort(values[good])
    if len(ordered):
        left = np.searchsorted(ordered, values[good], side='left')
        right = np.searchsorted(ordered, values[good], side='right')
        result[good] = (left + right - 1) / (2 * max(len(ordered) - 1, 1))
    return result


def text_features(query, title):
    q, t = normalize(query), normalize(title)
    qw, tw = set(q.split()), set(t.split())
    common = len(qw & tw)
    qp, tp = {w[:4] for w in qw}, {w[:4] for w in tw}
    qn, tn = set(NUMBERS.findall(q)), set(NUMBERS.findall(t))
    return [len(q), len(t), len(qw), len(tw), common / max(len(qw), 1),
            common / max(len(tw), 1), common / max(len(qw | tw), 1),
            len(qp & tp) / max(len(qp), 1), float(bool(q) and q in t),
            len(qn), len(qn & tn) / max(len(qn), 1), len(tn - qn),
            float(not q), float(not t), float('[скрыто]' in title.lower())]


def build_features(rows):
    raw = np.asarray([[float(r[name]) if r[name] else np.nan for name in NUMERIC]
                      for r in rows], dtype=np.float32)
    col = {name: raw[:, i] for i, name in enumerate(NUMERIC)}
    logs = np.column_stack([np.log1p(np.maximum(col[name], 0)) for name in LOG_COLUMNS])
    pctr = col['pctr']
    log_price = np.log1p(np.maximum(col['price'], 0))
    finite_prices = log_price[np.isfinite(log_price)]
    median = np.median(finite_prices) if len(finite_prices) else np.nan
    finite_pctr = pctr[np.isfinite(pctr)]
    mean = np.mean(finite_pctr) if len(finite_pctr) else np.nan
    std = np.std(finite_pctr) if len(finite_pctr) else np.nan
    best = np.max(finite_pctr) if len(finite_pctr) else np.nan
    group = np.column_stack([
        np.full(len(rows), len(rows)), percentile(pctr), (pctr - mean) / max(float(std), 1e-6),
        pctr - best, log_price - median, percentile(col['price']),
        percentile(col['item_age_days']), np.abs(col['price_vs_user_logcat_median_7d']),
        col['user_item_views_7d'] / np.maximum(col['user_views_7d'], 1),
        (col['user_item_views_7d'] > 0).astype(np.float32),
    ])
    text = np.asarray([text_features(r['query'], r['title']) for r in rows], dtype=np.float32)
    result = np.column_stack([raw, logs, group, text]).astype(np.float32)
    if np.isinf(result).any():
        raise ValueError('Infinite feature')
    return result

