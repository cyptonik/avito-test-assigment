"""A small supervised head on frozen E5 vectors, nested day OOF for each outer day."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from text_experiment_features import inner_day_splits


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--outer-days', type=int, nargs='+', default=[3, 4])
    p.add_argument('--max-gpu-seconds', type=int, default=1200)
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    root = args.directory.resolve()
    import torch
    from torch import nn
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('A dedicated Slurm GPU allocation is required')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    meta = dict(np.load(root/'train_meta.npz', allow_pickle=False))
    sizes, days = meta['group_sizes'], meta['days']
    row_days = np.repeat(days, sizes)
    pairs = meta['pair_ids']
    qi = np.load(root/'query_ids.npy')[pairs]
    ti = np.load(root/'title_ids.npy')[pairs]
    encoder = json.loads((root/'e5_result.json').read_text())
    for role in ('query', 'title'):
        if sha(root/f'e5_{role}.npy') != encoder['encoder'][f'{role}_embeddings_sha256']:
            raise ValueError('Embedding fingerprint mismatch')
    q = torch.from_numpy(np.load(root/'e5_query.npy')).cuda()
    t = torch.from_numpy(np.load(root/'e5_title.npy')).cuda()
    labels = np.where(meta['target'] == 3, 2, meta['target']).astype(np.int64)
    target = torch.from_numpy(labels).cuda()
    qi_gpu = torch.from_numpy(qi.astype(np.int64)).cuda()
    ti_gpu = torch.from_numpy(ti.astype(np.int64)).cuda()
    started_all = time.monotonic()
    batch_size = 2048

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4096, 128), nn.ReLU(), nn.Dropout(.15),
                                     nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 3))

        def forward(self, query_ids, title_ids):
            a, b = q[query_ids].float(), t[title_ids].float()
            # Scale normalized vectors to approximately unit coordinate variance.
            features = torch.cat([a*32, b*32, (a-b).abs()*32, a*b*1024], dim=1)
            return self.net(features)

    def fit_score(train_rows, score_sets, destination):
        torch.manual_seed(42)
        np.random.seed(42)
        model = Head().cuda()
        optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
        indices = np.flatnonzero(train_rows)
        np.random.default_rng(42).shuffle(indices)
        started = time.monotonic()
        model.train()
        losses = []
        for first in range(0, len(indices), batch_size):
            batch = torch.from_numpy(indices[first:first+batch_size]).cuda()
            logits = model(qi_gpu[batch], ti_gpu[batch])
            loss = nn.functional.cross_entropy(logits, target[batch])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            losses.append(float(loss.detach()))
            if time.monotonic()-started_all > args.max_gpu_seconds:
                raise TimeoutError('Head GPU time limit')
        train_seconds = time.monotonic()-started
        model.eval()
        outputs = []
        with torch.inference_mode():
            for aq, at in score_sets:
                values = np.empty(len(aq), np.float32)
                for first in range(0, len(aq), batch_size):
                    last = min(first+batch_size, len(aq))
                    a = torch.as_tensor(aq[first:last].copy(), device='cuda', dtype=torch.long)
                    b = torch.as_tensor(at[first:last].copy(), device='cuda', dtype=torch.long)
                    probabilities = model(a, b).softmax(-1)
                    values[first:last] = (probabilities[:, 1]+3*probabilities[:, 2]).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite head scores')
                outputs.append(values)
        torch.save(model.state_dict(), destination)
        del model, optim
        torch.cuda.empty_cache()
        return outputs, {'train_rows': int(train_rows.sum()),
                         'train_days': sorted(map(int, np.unique(row_days[train_rows]))),
                         'train_seconds': train_seconds, 'seconds': time.monotonic()-started,
                         'mean_loss': float(np.mean(losses)), 'weights_sha256': sha(destination)}

    for outer in args.outer_days:
        output_path = root/f'head_day{outer}.npy'
        if output_path.exists():
            raise FileExistsError(output_path)
        values = np.full(len(pairs), np.nan, np.float32)
        report = {'outer_validation_day': outer, 'encoder': encoder['encoder'],
                  'labels_used': True, 'encoder_frozen': True,
                  'epochs': 1, 'learning_rate': .0003, 'batch_size': batch_size,
                  'architecture': 'E5 [q,t,abs(q-t),q*t] -> 128 -> 32 -> 3; dropout 0.15',
                  'target_classes': [0, 1, 3], 'score': 'P(target=1)+3*P(target=3)',
                  'selection_uses_outer_labels': False, 'folds': [],
                  'train_meta_sha256': sha(root/'train_meta.npz')}
        for held, fit, score in inner_day_splits(days, outer):
            train_rows, score_rows = np.repeat(fit, sizes), np.repeat(score, sizes)
            predictions, fold = fit_score(train_rows, [(qi[score_rows], ti[score_rows])],
                                          root/f'head_outer{outer}_held{held}.pt')
            values[score_rows] = predictions[0]
            fold.update(score_day=held, score_rows=int(score_rows.sum()))
            report['folds'].append(fold)
            print('HEAD_FOLD', outer, held, json.dumps(fold), flush=True)
        if not np.isfinite(values[row_days <= outer]).all():
            raise ValueError('Incomplete nested OOF coverage')
        np.save(output_path, values)
        report['scores_sha256'] = sha(output_path)
        (root/f'head_day{outer}.json').write_text(json.dumps(report, indent=2)+'\n')
    if args.full:
        # Full five-day OOF is separate from the outer-validation folds.
        values = np.full(len(pairs), np.nan, np.float32)
        reports = []
        for held in sorted(np.unique(days)):
            fit = row_days != held
            score = row_days == held
            predictions, record = fit_score(fit, [(qi[score], ti[score])], root/f'head_full_held{held}.pt')
            values[score] = predictions[0]
            reports.append({'held_day': int(held), **record})
        test = np.load(root/'test_pair_ids.npy')
        test_q, test_t = np.load(root/'query_ids.npy')[test], np.load(root/'title_ids.npy')[test]
        predictions, record = fit_score(np.ones(len(pairs), bool), [(test_q, test_t)], root/'head_full.pt')
        np.save(root/'head_full_train.npy', values)
        np.save(root/'head_full_test.npy', predictions[0])
        (root/'head_full.json').write_text(json.dumps({'folds': reports, 'test_model': record,
            'train_scores_sha256': sha(root/'head_full_train.npy'),
            'test_scores_sha256': sha(root/'head_full_test.npy')}, indent=2)+'\n')
    print('HEAD_COMPLETE', time.monotonic()-started_all, flush=True)


if __name__ == '__main__':
    main()
