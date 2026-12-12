# Ранжирование объявлений в поиске

CatBoostRanker (YetiRank под NDCG@10), 89 признаков, глубина 6, 643 дерева.

**NDCG@10 на платформе: 0.31717** (10 466 выдач). Без глобальных признаков было 0.29557.

## Признаки

Базовые 77:

- цена, возраст, `pctr`, категория, локация, история просмотров покупателя;
- сравнение с соседями по выдаче: ранги и отношения по `pctr`, цене, возрасту;
- близость запроса и заголовка: совпадения слов и частей слов, BM25, IDF.

Ещё 12 считаются по всем показам за период, а не только по текущей выдаче:

- как часто встречаются объявление, запрос и их пара;
- в скольких запросах и днях показывалось объявление;
- доля объявления среди показов по запросу;
- средний `pctr` объявления, его разброс, `pctr` относительно объявления и запроса;
- медианная цена по запросу и цена относительно неё.

Почти весь прирост дают два: `pctr` относительно среднего по объявлению и разброс `pctr` объявления.

`target` в этих признаках не используется. Считать их нужно по всем строкам, включая выдачи без действий. Обучающий кэш не годится: в нём только выдачи с действиями, и счётчики по нему выдали бы метки. Train (дни 0–4) и test (дни 8–12) считаются отдельно, счётчики нормируются на число дней.

## Проверка

Обучение на прошлых днях, проверка на следующем.

| | Только pctr | 77 признаков | 89 признаков |
|---|---:|---:|---:|
| День 3 (обучение 0–2) | 0.26206 | 0.29660 | 0.31623 |
| День 4 (обучение 0–3) | 0.26356 | 0.29993 | 0.33457 |

У модели на 77 признаках 243 дерева, на 89 признаках 643. Число деревьев подбиралось по дню 4, поэтому надёжнее смотреть на день 3. Прирост там +0.0196 (95% бутстрэп-интервал по выдачам: от +0.0160 до +0.0232). На дне 4 он +0.0346 (от +0.0306 до +0.0388).

Сильнее всего выигрывают повторяющиеся запросы. На запросах, встретившихся один раз, эффект нестабилен.

Не помогли: Poisson с целью `target / IDCG@10` и смешивание с другими моделями.

## Ограничение

Глобальные признаки видят и те показы, что случились позже оцениваемого. Меток там нет, но `pctr` поздних показов может косвенно отражать действия покупателя. По имеющимся данным это не проверить.

Если считать статистику только по прошлым дням, прирост пропадает: 0.29549 и 0.29711 на днях 3 и 4 (при 243 деревьях). Это не чистая оценка утечки, потому что вместе с будущими пропадают и уже доступные показы текущего дня.

В условии запрета на такие признаки нет, но в онлайн-сервисе в таком виде их не посчитать.

## Запуск

Проверено на Python 3.14.10. Из корня проекта установите зависимости:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Чтобы получить прогнозы из приложенной модели **без повторного обучения**:

```bash
# Скрипт сам подготовит признаки test; исходные данные — data/test.csv.gz.
.venv/bin/python src/predict.py --output submission/reproduced.csv
.venv/bin/python src/pack_submission.py submission/reproduced.csv --candidates data/test.csv.gz --output submission/reproduced-top10.txt
.venv/bin/python src/verify_submission.py submission/reproduced.csv --candidates data/test.csv.gz --packed submission/reproduced-top10.txt
```

Для воспроизведения обучения и временной валидации:

```bash
.venv/bin/python src/prepare.py --split all
.venv/bin/python src/extra_features.py --version lex_v2

# проверка на дне 4
.venv/bin/python src/global_features.py --validation-day 4
.venv/bin/python src/train.py --name catboost_check --extra global_v4_day4 --iterations 650

# проверка на дне 3
.venv/bin/python src/global_features.py --validation-day 3
.venv/bin/python src/train.py --name catboost_check --extra global_v4_day3 --validation-day 3 --iterations 643 --fixed-iterations

# финальная модель и ответ
.venv/bin/python src/global_features.py --full
.venv/bin/python src/train.py --name catboost_retrained --extra global_v4_full --full --iterations 643
.venv/bin/python src/pack_submission.py submission/catboost_retrained.csv --candidates data/test.csv.gz --output submission/catboost_retrained-top10.txt
.venv/bin/python src/verify_submission.py submission/catboost_retrained.csv --candidates data/test.csv.gz --packed submission/catboost_retrained-top10.txt

# тесты
.venv/bin/python -m unittest discover -s tests -v
```

Готовые файлы не перезаписываются: для нового эксперимента нужно другое `--name`.

Отправленный ответ: `submission/catboost_global_v4-top10.txt`.
Проверены все 979 632 пары из 29 368 выдач test, конечность скоров, порядок
объявлений в пакете и соответствие исходным кандидатам. Прогноз из сохранённой
модели побайтово совпал с отправленным CSV. Проходят 12 тестов.

Параметры, точные результаты и сводка аудита глобальных признаков —
в `reports/final_result.json`. Распределения train/test различаются; результат
на платформе подтверждает перенос, но не исключает описанное ограничение
доступности более поздних показов.
