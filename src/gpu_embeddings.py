"""Frozen USER/E5 embeddings and aligned cosines in an isolated Slurm allocation."""
import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
MODELS = {'user': 'deepvk/USER-bge-m3', 'e5': 'intfloat/multilingual-e5-large'}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2)+'\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--download', action='store_true')
    p.add_argument('--max-gpu-seconds', type=int, default=1200)
    p.add_argument('--batch-size', type=int, default=256)
    args = p.parse_args()
    root = args.directory.resolve()
    revisions = json.loads((root/'revisions.json').read_text())
    if args.download:
        from huggingface_hub import snapshot_download
        for key, name in MODELS.items():
            snapshot_download(name, revision=revisions[name], local_dir=root/f'model-{key}',
                              allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json',
                                              'tokenizer_config.json', 'special_tokens_map.json',
                                              'sentencepiece.bpe.model'])
        return
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available() or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('A dedicated Slurm GPU allocation is required')
    torch.set_num_threads(4)
    source = root.parent/'pairs.jsonl.gz'
    export = json.loads((root.parent/'export.json').read_text())
    if sha(source) != export['pairs_sha256']:
        raise ValueError('Pair fingerprint mismatch')
    queries, titles, query_map, title_map, qi, ti = [], [], {}, {}, [], []
    with gzip.open(source, 'rt', encoding='utf-8') as f:
        for line in f:
            query, title = json.loads(line)
            for value, mapping, values, ids in ((query, query_map, queries, qi),
                                                (title, title_map, titles, ti)):
                if value not in mapping:
                    mapping[value] = len(values)
                    values.append(value)
                ids.append(mapping[value])
    del query_map, title_map
    qi, ti = np.asarray(qi, np.int32), np.asarray(ti, np.int32)
    if len(qi) != export['unique_pairs']:
        raise ValueError('Pair count mismatch')
    np.save(root/'query_ids.npy', qi)
    np.save(root/'title_ids.npy', ti)
    result = {'stage': 'encoding', 'pairs_sha256': export['pairs_sha256'],
              'pairs': len(qi), 'unique_queries': len(queries), 'unique_titles': len(titles),
              'query_ids_sha256': sha(root/'query_ids.npy'),
              'title_ids_sha256': sha(root/'title_ids.npy'),
              'device': torch.cuda.get_device_name(0),
              'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'slurm_job_id': os.environ['SLURM_JOB_ID'], 'max_length': 128,
              'frozen_encoders': True, 'labels_used': False, 'models': {}}
    print('TEXTS', json.dumps(result), flush=True)
    gpu_start = time.monotonic()
    for key, name in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(root/f'model-{key}', local_files_only=True,
                                                 trust_remote_code=False)
        model = AutoModel.from_pretrained(root/f'model-{key}', local_files_only=True,
                                         torch_dtype=torch.float16, attn_implementation='sdpa',
                                         trust_remote_code=False).eval().cuda()
        record = {'model': name, 'revision': revisions[name],
                  'pooling': 'cls' if key == 'user' else 'masked_mean',
                  'query_prefix': '' if key == 'user' else 'query: ',
                  'title_prefix': '' if key == 'user' else 'passage: ', 'normalization': 'l2'}

        @torch.inference_mode()
        def infer(texts, prefix):
            inputs = tokenizer([prefix+t for t in texts], padding=True, truncation=True,
                               max_length=128, pad_to_multiple_of=8, return_tensors='pt').to('cuda')
            output = model(**inputs, return_dict=True).last_hidden_state
            if key == 'user':
                vectors = output[:, 0].float()
            else:
                mask = inputs['attention_mask'].unsqueeze(-1)
                vectors = (output.float()*mask).sum(1)/mask.sum(1).clamp(min=1)
            return F.normalize(vectors, p=2, dim=1).cpu().numpy()

        rng = np.random.default_rng(42)
        probe_texts = [titles[int(i)] for i in rng.choice(len(titles), min(8192, len(titles)), replace=False)]
        probe_texts.sort(key=len)
        infer(probe_texts[:args.batch_size], record['title_prefix'])
        torch.cuda.synchronize()
        started = time.monotonic()
        for first in range(0, len(probe_texts), args.batch_size):
            infer(probe_texts[first:first+args.batch_size], record['title_prefix'])
        torch.cuda.synchronize()
        record['probe_seconds'] = time.monotonic()-started
        record['estimated_encoding_seconds'] = record['probe_seconds']*(len(queries)+len(titles))/len(probe_texts)
        result['models'][key] = record
        save(root/'status.json', result)
        print('PROBE', key, json.dumps(record), flush=True)
        if time.monotonic()-gpu_start+record['estimated_encoding_seconds'] > args.max_gpu_seconds:
            result['stage'] = 'stopped_too_slow'
            save(root/'status.json', result)
            return
        started = time.monotonic()
        for role, texts in (('query', queries), ('title', titles)):
            matrix = np.lib.format.open_memmap(root/f'{key}_{role}.npy', mode='w+',
                                              dtype=np.float16, shape=(len(texts), 1024))
            order = np.asarray(sorted(range(len(texts)), key=lambda i: len(texts[i])), np.int32)
            prefix = record[f'{role}_prefix']
            for first in range(0, len(order), args.batch_size):
                ids = order[first:first+args.batch_size]
                matrix[ids] = infer([texts[int(i)] for i in ids], prefix)
                if time.monotonic()-gpu_start > args.max_gpu_seconds:
                    raise TimeoutError('GPU encoding time limit')
                if first % (args.batch_size*200) == 0:
                    print('PROGRESS', key, role, first, len(order), flush=True)
            matrix.flush()
            record[f'{role}_embeddings_sha256'] = sha(root/f'{key}_{role}.npy')
            del matrix
        q = np.load(root/f'{key}_query.npy', mmap_mode='r')
        t = np.load(root/f'{key}_title.npy', mmap_mode='r')
        scores = np.empty(len(qi), np.float32)
        for first in range(0, len(qi), 8192):
            last = min(first+8192, len(qi))
            a, b = q[qi[first:last]].astype(np.float32), t[ti[first:last]].astype(np.float32)
            scores[first:last] = (a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)).clip(min=1e-8)
        if not np.isfinite(scores).all() or (np.abs(scores) > 1.00001).any():
            raise ValueError('Invalid cosine scores')
        np.save(root/f'{key}_cosine.npy', scores)
        record['cosine_sha256'] = sha(root/f'{key}_cosine.npy')
        record['full_seconds'] = time.monotonic()-started
        save(root/f'{key}_result.json', {**result, 'stage': 'complete', 'encoder': record})
        del model, q, t, scores
        gc.collect()
        torch.cuda.empty_cache()
    result.update(stage='complete', gpu_seconds=time.monotonic()-gpu_start)
    save(root/'embeddings_result.json', result)
    save(root/'status.json', result)
    print('COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
