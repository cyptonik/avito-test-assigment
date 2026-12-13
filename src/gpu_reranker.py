"""Bounded Slurm inference for a pinned, frozen multilingual text reranker."""
import argparse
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

MODEL = 'BAAI/bge-reranker-v2-m3'
REVISION = '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--directory', type=Path, default=Path('.'))
    parser.add_argument('--max-gpu-seconds', type=int, default=1200)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    root = args.directory.resolve()
    model_dir = root / 'model'
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, local_dir=model_dir,
                          allow_patterns=['config.json', 'model.safetensors',
                                          'tokenizer.json', 'tokenizer_config.json',
                                          'special_tokens_map.json', 'sentencepiece.bpe.model'])
        save(root / 'download.json', {'model': MODEL, 'revision': REVISION, 'complete': True})
        return

    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('No allocated CUDA GPU')
    torch.set_num_threads(4)
    props = torch.cuda.get_device_properties(0)
    device = {'name': props.name, 'total_memory': props.total_memory,
              'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    print('GPU', device, flush=True)
    input_path = root / 'pairs.jsonl.gz'
    export = json.loads((root / 'export.json').read_text())
    if sha(input_path) != export['pairs_sha256']:
        raise ValueError('Input text fingerprint mismatch')
    with gzip.open(input_path, 'rt', encoding='utf-8') as source:
        pairs = [json.loads(line) for line in source]
    if len(pairs) != export['unique_pairs']:
        raise ValueError('Input pair count mismatch')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.float16, attn_implementation='sdpa').eval().to('cuda')
    max_length = 128

    @torch.inference_mode()
    def infer(indices):
        batch = [pairs[int(i)] for i in indices]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length,
                           pad_to_multiple_of=8, return_tensors='pt').to('cuda')
        values = model(**inputs, return_dict=True).logits.reshape(-1).float().cpu().numpy()
        if values.shape != (len(indices),) or not np.isfinite(values).all():
            raise ValueError('Invalid reranker scores')
        return values

    count = min(8192, len(pairs))
    probe_ids = np.random.default_rng(42).choice(len(pairs), count, replace=False)
    key = lambda i: len(pairs[int(i)][0]) + len(pairs[int(i)][1])
    probe_ids = np.asarray(sorted(probe_ids, key=key))
    infer(probe_ids[:min(args.batch_size, count)])
    torch.cuda.synchronize()
    start = time.monotonic()
    for first in range(0, count, args.batch_size):
        infer(probe_ids[first:first+args.batch_size])
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    estimate = elapsed * len(pairs) / count
    result = {'model': MODEL, 'revision': REVISION, 'max_length': max_length,
              'batch_size': args.batch_size, 'device': device,
              'unique_pairs': len(pairs), 'probe_pairs': count, 'probe_seconds': elapsed,
              'estimated_full_seconds': estimate, 'max_gpu_seconds': args.max_gpu_seconds,
              'peak_allocated_memory': torch.cuda.max_memory_allocated(),
              'pairs_sha256': export['pairs_sha256'],
              'frozen_model': True, 'labels_used': False,
              'libraries': {'torch': torch.__version__, 'transformers': __import__('transformers').__version__}}
    save(root / 'probe.json', result)
    print('PROBE', json.dumps(result), flush=True)
    if estimate > args.max_gpu_seconds * .8:
        save(root / 'status.json', {'stage': 'stopped_too_slow', **result})
        return
    # Sorting by approximate length reduces batch padding. Original pair IDs are retained.
    order = np.asarray(sorted(range(len(pairs)), key=key), dtype=np.int32)
    scores = np.full(len(pairs), np.nan, dtype=np.float32)
    start = time.monotonic()
    for first in range(0, len(order), args.batch_size):
        indices = order[first:first+args.batch_size]
        scores[indices] = infer(indices)
        if time.monotonic()-start > args.max_gpu_seconds:
            save(root / 'status.json', {'stage': 'stopped_time_limit', 'pairs_done': first+len(indices), **result})
            return
        if first % (args.batch_size*100) == 0:
            save(root / 'status.json', {'stage': 'inference', 'pairs_done': first+len(indices),
                                      'seconds': time.monotonic()-start, **result})
            print('PROGRESS', first+len(indices), len(order), time.monotonic()-start, flush=True)
    if not np.isfinite(scores).all():
        raise ValueError('Missing scores')
    np.save(root / 'pair_scores.npy', scores)
    result.update(stage='complete', full_seconds=time.monotonic()-start,
                  scores_sha256=sha(root / 'pair_scores.npy'))
    save(root / 'result.json', result)
    save(root / 'status.json', result)
    print('COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
