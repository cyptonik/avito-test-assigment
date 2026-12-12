# Ранжирование объявлений в поиске

CatBoostRanker, 89 признаков. Результат на платформе: **NDCG@10 = 0.31717239**
по 10 466 выдачам с действиями.

План работы, устройство модели, команды обучения, проверки и упаковки — в [SOLUTION.md](SOLUTION.md).

## Файлы решения

- [submission/catboost_global_v4-top10.txt](submission/catboost_global_v4-top10.txt) — отправленный ответ; всё содержимое передаётся в поле проверки.
- [submission/catboost_global_v4.csv](submission/catboost_global_v4.csv) — прогнозы для всех пар `search_id,item_id` из test.
- [models/catboost_global_v4_full.cbm](models/catboost_global_v4_full.cbm) — обученная финальная модель.
- [reports/final_result.json](reports/final_result.json) — параметры, результаты валидации и платформы, сводка аудита и контрольные суммы.
- `src/` — подготовка признаков, обучение, прогноз и проверка ответа.
- `tests/` — проверки метрики, признаков и упаковки.
- `data/` — исходные `train.csv.gz` и `test.csv.gz`.

Зависимости — в [requirements.txt](requirements.txt). Промежуточные файлы
создаются в `cache/` при запуске и в состав решения не входят.
