# Ранжирование объявлений в поиске

CatBoostRanker pctr_v5, 96 признаков. Результат на платформе: **NDCG@10 = 0.31785663**
по 10 466 выдачам с действиями.

План работы, устройство модели, команды обучения, проверки и упаковки — в [SOLUTION.md](SOLUTION.md).

## Файлы решения

- [submission/catboost_pctr_v5-top10.txt](submission/catboost_pctr_v5-top10.txt) — отправленный ответ; всё содержимое передаётся в поле проверки.
- [submission/catboost_pctr_v5.csv](submission/catboost_pctr_v5.csv) — прогнозы для всех пар `search_id,item_id` из test.
- [models/catboost_pctr_v5_full.cbm](models/catboost_pctr_v5_full.cbm) — обученная финальная модель.
- [reports/experiments/selection.json](reports/experiments/selection.json) — текущий выбранный вариант, результат платформы и контрольные суммы.
- [EXPERIMENTS.md](EXPERIMENTS.md) — сравнения с global_v4 и итоги остальных экспериментов.
- `src/` — подготовка признаков, обучение, прогноз и проверка ответа.
- `tests/` — проверки метрики, признаков и упаковки.
- `data/` — исходные `train.csv.gz` и `test.csv.gz`.

Зависимости — в [requirements.txt](requirements.txt). Промежуточные файлы
создаются в `cache/` при запуске и в состав решения не входят.

Исходная global_v4 (0.31717239) сохранена как резерв. Её параметры и аудит —
в [reports/final_result.json](reports/final_result.json).
