# Ранжирование объявлений в поиске

**NDCG@10 = 0.32393690** на платформе, 10 466 выдач с действиями.
Модель — CatBoostRanker с замороженным текстовым реранкером BGE: 99 признаков,
643 дерева. Прибавка к pctr_v5 — **+0.00608027 (+1.91%)**.

## Готовое решение

- [TXT для отправки](submission/catboost_reranker_v7-top10.txt) — всё содержимое передаётся в поле ответа.
- [Финальная модель](models/catboost_reranker_v7_full.cbm).
- [Текстовые оценки test](models/reranker_v7_test_text.npz) — 2.2 МБ, позволяют повторить прогноз на CPU без GPU.
- [Результат и контрольные суммы](reports/final_result.json).
- [Описание модели и команды](SOLUTION.md).
- [Результаты экспериментов](EXPERIMENTS.md).

Для воспроизведения положите исходный `test.csv.gz` в `data/`, установите
[зависимости](requirements.txt) и выполните:

```bash
.venv/bin/python src/predict.py --output submission/reproduced.csv
.venv/bin/python src/pack_submission.py submission/reproduced.csv --candidates data/test.csv.gz --output submission/reproduced-top10.txt
.venv/bin/python src/verify_submission.py submission/reproduced.csv --candidates data/test.csv.gz --packed submission/reproduced-top10.txt
```

Большие CSV (около 70 МБ), данные, окружения и кэши исключены из Git.
CSV сданной версии сохраняется локально: `submission/catboost_reranker_v7.csv`.
Резерв pctr_v5 (0.31785663) сохранён: [TXT](submission/catboost_pctr_v5-top10.txt)
и [модель](models/catboost_pctr_v5_full.cbm). Его CSV также остаётся локально.

Отдельная GPU-среда и скачанные веса на кластере удалены после расчёта;
[отчёт об очистке](reports/server_cleanup.json). В рабочей папке оставлен код
выбранного решения; промежуточные модели и файлы неудачных экспериментов удалены.
