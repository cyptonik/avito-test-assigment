# Ранжирование объявлений в поиске

**NDCG@10 = 0.32490152** на платформе, 10 466 выдач с действиями.
Финальная модель — `catboost_user_trees_v12`: CatBoostRanker, **102 признака,
1311 деревьев**, замороженные BGE-реранкер и USER-bge-m3.
Прирост к reranker_v7 — **+0.00096462**, к первой отправке — **+0.02933456**.

- [TXT для отправки](submission/catboost_user_trees_v12-top10.txt) — содержимое для поля ответа.
- [Модель](models/catboost_user_trees_v12_full.cbm).
- Текстовые оценки test: [BGE](models/reranker_v7_test_text.npz) и [USER](models/embedding_user_test_text.npz).
- [Результат и контрольные суммы](reports/final_result.json).
- [Устройство модели и команды](SOLUTION.md).
- [Результаты экспериментов](EXPERIMENTS.md).

Для прогноза GPU не нужна. Положите исходный `test.csv.gz` в `data/`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/predict.py --output submission/reproduced.csv
.venv/bin/python src/pack_submission.py submission/reproduced.csv --candidates data/test.csv.gz --output submission/reproduced-top10.txt
.venv/bin/python src/verify_submission.py submission/reproduced.csv --candidates data/test.csv.gz --packed submission/reproduced-top10.txt
```

Скрипт по умолчанию использует финальную модель и проверяет контрольные суммы.
Большие CSV (около 70 МБ), исходные данные, окружения и кэши исключены из Git.
CSV отправленной версии остаётся локально: `submission/catboost_user_trees_v12.csv`.
Старые модели и ответы доступны в истории Git (коммит `2906526`).
В рабочем каталоге оставлены только артефакты финальной версии; кэши удалены.

Главный прирост дали статистики pctr по показам объявления и текстовые признаки.
Статистики используют всё окно, включая более поздние показы; в реальном времени
они в таком виде недоступны. Подробности и ограничения — в SOLUTION.md.
Отдельная серверная папка Avito удалена вместе с окружением и весами:
[отчёт об очистке](reports/experiments/text_v10/server_cleanup.json).
