# Переобучение

Исходные `train.csv.gz` и `test.csv.gz` положите в `data/`.
CPU-окружение `.venv` создайте по [README.md](README.md).

Считалось на A100, Python 3.11
`partition` и `gres` поменяйте под свой кластер, скрипту USER нужен именно Slurm

| Модель | Ревизия | Параметры |
|---|---|---|
| BAAI/bge-reranker-v2-m3 | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | FP16, 128 токенов на пару, batch 128 |
| deepvk/USER-bge-m3 | `0cc6cfe48e260fb0474c753087a69369e88709ae` | CLS, L2, FP16, 128 токенов на текст, batch 256 |

## 1. Признаки и BGE

```bash
.venv/bin/python src/prepare_pctr.py --full
.venv/bin/python src/export_reranker_pairs.py
python3.11 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install -r reports/gpu_requirements.txt
.venv-gpu/bin/python src/gpu_reranker.py --directory cache/reranker_v7 --download
srun --partition=gpu --gres=gpu:nvidia:1 --cpus-per-task=4 --mem=16G --time=00:25:00 .venv-gpu/bin/python src/gpu_reranker.py --directory cache/reranker_v7
mv cache/reranker_v7/result.json cache/reranker_v7/gpu_result.json
.venv/bin/python src/prepare_reranker.py --full
.venv/bin/python src/export_embedding_inputs.py --validation-days --full
```

## 2. USER

Скрипт заодно считает E5, в финальную модель не входит

```bash
mkdir -p cache/reranker_v7/text_v10
cp reports/experiments/text_v10/revisions.json cache/reranker_v7/text_v10/revisions.json
python3.11 -m venv cache/reranker_v7/text_v10/.venv
cache/reranker_v7/text_v10/.venv/bin/python -m pip install -r reports/experiments/text_v10/gpu_requirements.txt
cache/reranker_v7/text_v10/.venv/bin/python src/gpu_embeddings.py --directory cache/reranker_v7/text_v10 --download
srun --partition=gpu --gres=gpu:nvidia:1 --cpus-per-task=4 --mem=16G --time=00:25:00 cache/reranker_v7/text_v10/.venv/bin/python src/gpu_embeddings.py --directory cache/reranker_v7/text_v10
cp cache/reranker_v7/text_v10/user_cosine.npy cache/reranker_v7/text_v10/user_result.json cache/text_v10/
```

## 3. CatBoost

Конфиг тот же, только имя другое, чтобы не затереть готовую модель

```bash
cache/reranker_v7/text_v10/.venv/bin/python src/cluster_final_ranker.py --directory cache/text_v10 --config reports/experiments/text_v10/reproduce_config.json
```

Модель, отчёт и скоры test в `cache/text_v10/results/`

## 4. CSV и TXT из новых скоров

Только для результата переобучения из шага 3. Скрипт проверяет контрольные
суммы скоров и метаданных, собирает CSV, упаковывает TXT и сверяет его с test.

```bash
.venv/bin/python src/scores_to_submission.py --directory cache/text_v10 --name reproduced_user_trees
```

Результат: `submission/reproduced_user_trees.csv` и
`submission/reproduced_user_trees-top10.txt`. Существующие файлы не перезаписываются.
Для готовой модели из Git используйте команды из [README.md](README.md).

## Проверка по дням

`src/prepare_reranker.py --validation-day 3` (и `4`), потом `src/export_embedding_inputs.py` и `src/cluster_ranker_experiment.py`. Конфиги лежат в поле `validation` [отчёта модели](reports/experiments/text_v10/catboost_user_trees_v12.json)
