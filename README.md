# Ранжирование объявлений в поиске

Предсказываем `score` для пар `search_id, item_id`, чтобы объявления, которые откроют или по которым напишут продавцу, были выше.

NDCG@10 на платформе 0.32490 (10 466 выдач), первая отправка давала 0.29557.

## Что где лежит

| Файл | Что это |
|---|---|
| `submission/catboost_user_trees_v12-top10.txt` | отправленный ответ |
| `models/catboost_user_trees_v12_full.cbm` | обученный CatBoost |
| `models/*.npz` | готовые оценки текстовых моделей для test |
| `src/predict.py` | считает `score` для test готовой моделью |
| `src/train_ranker.py` | обучает CatBoost на подготовленных признаках |
| `src/validate_ranker.py` | обучает и проверяет модель с разбиением по дням |
| `src/pack_submission.py` | делает из CSV файл для отправки |
| `src/verify_submission.py` | проверяет этот файл |
| `src/features.py`, `src/extra_features.py` | признаки объявления, выдачи и текста |
| `src/global_features.py`, `src/pctr_features.py` | статистики по всем показам |
| `src/ranking.py` | метрика NDCG@10 и чтение данных |
| `reports/` | параметры, версии библиотек для GPU, результаты |
| `tests/` | проверки кода |

Данные (`data/`) и кэш признаков (`cache/`) в репозиторий не входят

## Запуск

Python 3.14. Исходный `test.csv.gz` положите в `data/` без изменений.
Команды выполняются из корня проекта; для готового прогноза достаточно CPU.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/predict.py --output submission/reproduced.csv
.venv/bin/python src/pack_submission.py submission/reproduced.csv --candidates data/test.csv.gz --output submission/reproduced-top10.txt
.venv/bin/python src/verify_submission.py submission/reproduced.csv --candidates data/test.csv.gz --packed submission/reproduced-top10.txt
.venv/bin/python -m unittest discover -s tests -v
```

Готовые файлы скрипт не перезаписывает, поэтому имена должны быть свободны.

Текстовые оценки для test посчитаны заранее и лежат в `models/`. Для других данных их надо считать заново.

Отправленный ответ: `submission/catboost_user_trees_v12-top10.txt`. Старые модели есть в истории git (коммит `2906526`).

## Остальное

- [SOLUTION.md](SOLUTION.md): признаки, проверка, ограничения
- [REPRODUCE.md](REPRODUCE.md): переобучение
- [EXPERIMENTS.md](EXPERIMENTS.md): что пробовали
