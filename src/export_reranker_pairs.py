"""Export only unique query/title text; keep keyed cache alignment locally."""
import gzip
import hashlib
import json
import time

import numpy as np
import pandas as pd

from prepare import load_cache
from ranking import ROOT


DEST = ROOT / 'cache/reranker_v7'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    if (DEST / 'export.json').exists():
        raise FileExistsError('Reranker export already exists')
    pairs = {}
    outputs = {}
    start = time.monotonic()
    with gzip.open(DEST / 'pairs.jsonl.gz', 'wt', encoding='utf-8') as output:
        for split in ('train', 'test'):
            x, _, groups, info = load_cache(split)
            sizes = groups['sizes']
            offsets = np.r_[0, np.cumsum(sizes)]
            search_index = {sid.decode(): i for i, sid in enumerate(groups['search_ids'])}
            items = np.memmap(ROOT / 'cache' / split / 'items.bin', mode='r',
                              dtype='S24', shape=(len(x),))
            ids = np.full(len(x), -1, dtype=np.int32)
            for chunk in pd.read_csv(ROOT / 'data' / f'{split}.csv.gz',
                                     usecols=['search_id', 'item_id', 'query', 'title'],
                                     dtype=str, keep_default_na=False, chunksize=100000):
                chunk = chunk[chunk.search_id.isin(search_index)]
                chunk = chunk[['search_id', 'item_id', 'query', 'title']]
                for sid, item, query, title in chunk.itertuples(index=False, name=None):
                    g = search_index[sid]
                    left, right = offsets[g:g+2]
                    item_bytes = item.encode()
                    local = np.searchsorted(items[left:right], item_bytes)
                    row = left + local
                    if row >= right or items[row] != item_bytes or ids[row] != -1:
                        raise ValueError(f'Candidate key mismatch/duplicate: {sid}/{item}')
                    key = (query, title)
                    pair_id = pairs.get(key)
                    if pair_id is None:
                        pair_id = len(pairs)
                        pairs[key] = pair_id
                        output.write(json.dumps([query, title], ensure_ascii=False)+'\n')
                    ids[row] = pair_id
            if (ids < 0).any():
                raise ValueError(f'Missing text rows in {split}')
            np.save(DEST / f'{split}_pair_ids.npy', ids)
            outputs[split] = {'rows': len(x), 'groups': len(sizes),
                              'base_signature': info['signature'],
                              'items_sha256': sha(ROOT / 'cache' / split / 'items.bin'),
                              'pair_ids_sha256': sha(DEST / f'{split}_pair_ids.npy')}
            print(split, outputs[split]['rows'], 'unique pairs so far', len(pairs), flush=True)
    result = {'unique_pairs': len(pairs), 'splits': outputs,
              'pairs_sha256': sha(DEST / 'pairs.jsonl.gz'),
              'seconds': time.monotonic()-start,
              'exported_fields': ['query', 'title'],
              'labels_exported': False}
    (DEST / 'export.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
