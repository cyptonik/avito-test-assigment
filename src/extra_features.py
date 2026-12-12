"""Versioned lexical and search-context features; the original cache stays unchanged."""
import argparse
import hashlib
import json
import math
import time
from collections import Counter

import numpy as np

from features import normalize, percentile
from prepare import load_cache
from ranking import ROOT, iter_searches

EXTRA_NAMES = [
    'char3_recall', 'char3_jaccard', 'char3_dice', 'char4_recall',
    'bm25_words', 'bm25_prefix4', 'idf_word_recall', 'idf_prefix_recall',
    'word_bigram_recall', 'first_word_match', 'last_word_match',
    'all_query_numbers_match', 'missing_query_numbers',
    'bm25_percentile', 'bm25_zscore', 'char3_percentile', 'prefix_bm25_percentile',
    'pctr_logit', 'pctr_search_mean', 'pctr_search_std', 'pctr_search_max',
    'pctr_search_range', 'pctr_search_share', 'pctr_ratio_to_best',
    'log_price_search_std', 'log_price_zscore', 'log_age_vs_search_median',
    'location_search_share', 'log_price_vs_location_median',
]


def grams(text, size):
    return {text[i:i+size] for i in range(max(len(text)-size+1, 0))}


def bm25(query, tokens, df, count, average):
    frequency = Counter(tokens)
    length = len(tokens)
    numerator = denominator = value = 0.
    for word in set(query):
        weight = math.log1p((count-df[word]+.5)/(df[word]+.5))
        denominator += weight
        tf = frequency[word]
        if tf:
            numerator += weight
            value += weight * tf * 2.2 / (tf + 1.2*(.25+.75*length/max(average, 1)))
    return value, numerator/max(denominator, 1e-8)


def build_extra(rows):
    n = len(rows)
    normalized = [normalize(row['title']) for row in rows]
    tokens = [text.split() for text in normalized]
    prefixes = [[word[:4] for word in words] for words in tokens]
    df = Counter(word for words in tokens for word in set(words))
    pdf = Counter(word for words in prefixes for word in set(words))
    average = sum(map(len, tokens))/n
    result = []
    for row, title, words, pre in zip(rows, normalized, tokens, prefixes):
        query = normalize(row['query'])
        qw = query.split()
        q3, t3, q4, t4 = grams(query, 3), grams(title, 3), grams(query, 4), grams(title, 4)
        common = len(q3 & t3)
        score, recall = bm25(qw, words, df, n, average)
        pscore, precall = bm25([w[:4] for w in qw], pre, pdf, n, average)
        qb = set(zip(qw, qw[1:]))
        tb = set(zip(words, words[1:]))
        import re
        qnum, tnum = set(re.findall(r'\d+', query)), set(re.findall(r'\d+', title))
        result.append([common/max(len(q3), 1), common/max(len(q3|t3), 1),
                       2*common/max(len(q3)+len(t3), 1), len(q4&t4)/max(len(q4), 1),
                       score, pscore, recall, precall, len(qb&tb)/max(len(qb), 1),
                       float(bool(qw) and qw[0] in words), float(bool(qw) and qw[-1] in words),
                       float(bool(qnum) and qnum <= tnum), len(qnum-tnum)])
    lexical = np.asarray(result, dtype=np.float32)
    zscore = (lexical[:,4]-lexical[:,4].mean())/max(float(lexical[:,4].std()),1e-6)
    relative = np.column_stack([percentile(lexical[:,4]), zscore,
                               percentile(lexical[:,0]), percentile(lexical[:,5])])
    def numeric(name):
        return np.asarray([float(r[name]) if r[name] else np.nan for r in rows], dtype=np.float32)
    pctr = numeric('pctr')
    good = pctr[np.isfinite(pctr)]
    mean, std, best, spread = (good.mean(),good.std(),good.max(),np.ptp(good)) if len(good) else (np.nan,)*4
    bounded = np.clip(pctr, 1e-6, 1-1e-6)
    price = np.log1p(np.maximum(numeric('price'),0))
    age = np.log1p(np.maximum(numeric('item_age_days'),0))
    pgood, agood = price[np.isfinite(price)], age[np.isfinite(age)]
    pstd = pgood.std() if len(pgood) else np.nan
    pmean = pgood.mean() if len(pgood) else np.nan
    amedian = np.median(agood) if len(agood) else np.nan
    locations = [r['location_id'] for r in rows]
    lcounts = Counter(locations)
    medians = {}
    for location in lcounts:
        local = price[np.array([loc==location for loc in locations]) & np.isfinite(price)]
        medians[location] = np.median(local) if len(local) else np.nan
    context = np.column_stack([
        np.log(bounded/(1-bounded)), np.full(n,mean),np.full(n,std),np.full(n,best),np.full(n,spread),
        pctr/max(float(np.nansum(pctr)),1e-8), pctr/max(float(best),1e-8),
        np.full(n,pstd), (price-pmean)/max(float(pstd),1e-6), age-amedian,
        [lcounts[loc]/n for loc in locations], price-np.asarray([medians[loc] for loc in locations]),
    ])
    output = np.column_stack([lexical,relative,context]).astype(np.float32)
    if output.shape != (n,len(EXTRA_NAMES)) or np.isinf(output).any():
        raise ValueError('Invalid extra features')
    return output


def signature(info):
    return {'base': info['signature'], 'extra_sha256': hashlib.sha256(__file_bytes()).hexdigest()}


def __file_bytes():
    from pathlib import Path
    return Path(__file__).read_bytes()


def prepare_extra(split, version):
    x, y, groups, info = load_cache(split)
    dest = ROOT / 'cache' / version / split
    dest.mkdir(parents=True,exist_ok=True)
    manifest_path = dest/'manifest.json'
    sig = signature(info)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())['signature'] == sig:
            print(f'{version}/{split}: cache exists',flush=True)
            return
        raise ValueError('Extra cache mismatch: use a new version')
    offset = group_index = 0
    start = time.monotonic()
    with (dest/'features.bin').open('wb') as output:
        for sid, rows in iter_searches(ROOT/'data'/f'{split}.csv.gz'):
            if split=='train' and not any(int(r['target'])>0 for r in rows):
                continue
            if sid.encode()!=groups['search_ids'][group_index] or len(rows)!=groups['sizes'][group_index]:
                raise ValueError('Extra cache alignment mismatch')
            end = offset+len(rows)
            np.column_stack([x[offset:end],build_extra(rows)]).astype(np.float32).tofile(output)
            offset=end
            group_index+=1
            if group_index%5000==0:
                print(f'{version}/{split}: {group_index:,} groups, {time.monotonic()-start:.0f}s',flush=True)
    if offset!=len(x) or group_index!=len(groups['sizes']):
        raise ValueError('Extra cache incomplete')
    manifest={'signature':sig,'rows':offset,'feature_names':info['feature_names']+EXTRA_NAMES,
              'seconds':round(time.monotonic()-start,1)}
    manifest_path.write_text(json.dumps(manifest,indent=2))
    print(f'{version}/{split}: {offset:,} rows, {len(manifest["feature_names"])} features',flush=True)


def load_enriched(split, version):
    _,_,_,base_info = load_cache(split)
    dest=ROOT/'cache'/version/split
    info=json.loads((dest/'manifest.json').read_text())
    if info['signature']!=signature(base_info):
        raise ValueError('Stale extra cache')
    x=np.memmap(dest/'features.bin',mode='r',dtype=np.float32,shape=(info['rows'],len(info['feature_names'])))
    return x,info['feature_names']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',default='lex_v2')
    parser.add_argument('--split',choices=['train','test','all'],default='all')
    args=parser.parse_args()
    for split in (('train','test') if args.split=='all' else (args.split,)):
        prepare_extra(split,args.version)
