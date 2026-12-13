# Ранжирование объявлений в поиске

Предсказываем `score` для пар `search_id, item_id`, чтобы объявления, которые откроют или по которым напишут продавцу, были выше.

NDCG@10 на платформе 0.32490 (10 466 выдач), первая отправка давала 0.29557.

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
