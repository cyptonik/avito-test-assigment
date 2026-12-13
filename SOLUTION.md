# Решение

CatBoostRanker reranker_v7: YetiRank под линейный NDCG@10, глубина 6,
643 дерева, learning_rate 0.07, seed 42. Результат платформы — **0.32393690**
по 10 466 активным выдачам. Предыдущий pctr_v5 — 0.31785663;
прирост **+0.00608027, или +1.91%**. Результат сообщён пользователем,
[запись](reports/platform_result.json), [артефакты и контрольные суммы](reports/final_result.json).

## Признаки и обучение

Всего 99 признаков:

- 77 признаков объявления, истории покупателя и текущей выдачи: цена, возраст,
  pctr, категория, локация, ранги, сравнения цен и текстовые совпадения, BM25/IDF.
- 12 статистик по всем исходным показам окна: частоты объявления/запроса,
  средний pctr и разброс по объявлению, контекст цены и запроса.
- 7 дополнительных pctr-признаков: ранг и отставание относительного pctr в выдаче,
  перцентиль среди показов объявления, отношения к медиане и максимуму,
  z-оценка и отношение к среднему за тот же день.
- 3 текстовых признака: logit [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3),
  его перцентиль внутри выдачи и отставание от максимума.

Текстовая модель заморожена, без обучения на target; ревизия
`953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, FP16, batch 128, максимум
128 токенов на пару query/title. Рассчитаны 1 507 106 уникальных пар.
На A100-PCIE-40GB расчёт занял 321 секунду; затем GPU освобождена.
[Параметры расчёта](reports/gpu_result.json), [зависимости GPU](reports/gpu_requirements.txt).

CatBoost обучается на всех кандидатах выдач с действиями из пяти дней train.
Выдачи без действий исключены из обучения и официального среднего NDCG,
но обязательно учитываются при расчёте глобальных статистик.
Train (дни 0–4) и test (дни 8–12) считаются отдельно. Метки в признаках
не используются. Замороженный текстовый скор не требует out-of-fold обучения.

## Проверка

Временные разбиения: обучение 0–2, проверка 3; обучение 0–3, проверка 4.
Для pctr_v5 и reranker_v7 одинаковые 643 дерева и seed 42.

| День | pctr_v5 | reranker_v7 | Разность | Парный 95% интервал |
| --- | ---: | ---: | ---: | --- |
| 3 | 0.32448575 | 0.32587767 | +0.00139192 | [-0.00160020; +0.00434620] |
| 4 | 0.34732665 | 0.35086729 | +0.00354064 | [+0.00074685; +0.00628707] |

Bootstrap: 5000 повторов по выдачам. Дни уже использовались для выбора вариантов;
интервалы не учитывают этот выбор, зависимость запросов/покупателей и временной сдвиг.
На дне 3 интервал включает ноль; финальная отправка выполнена по решению пользователя.
На платформе прирост перенёсся. Значимость скрытой разности по одному среднему
без результатов отдельных выдач не оценивается.

Метрика использует target 0/1/3 напрямую, без преобразования 2^target−1.
Сортировка: score по убыванию, при равенстве item_id лексикографически по возрастанию.
Учитываются первые 10 позиций, нормировка на идеальную выдачу и среднее по активным выдачам.

## Повторить прогноз на CPU

Проверено на Python 3.14.10. Исходный `test.csv.gz` положите в `data/`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/predict.py --output submission/reproduced.csv
.venv/bin/python src/pack_submission.py submission/reproduced.csv --candidates data/test.csv.gz --output submission/reproduced-top10.txt
.venv/bin/python src/verify_submission.py submission/reproduced.csv --candidates data/test.csv.gz --packed submission/reproduced-top10.txt
.venv/bin/python -m unittest discover -s tests -v
```

Модель и компактный файл `models/reranker_v7_test_text.npz` входят в Git.
Он содержит только замороженные текстовые оценки test, без меток, и привязан
к точным байтам исходного test и порядку кандидатов контрольными суммами.
Скрипт подготовит остальные признаки на CPU. Прогноз побайтово совпал с CSV
принятой отправки. Проверены 979 632 пары, 29 368 выдач и 287 393 позиции пакета.
Проходят 20 тестов. Резерв: `--variant pctr_v5`.

## Повторить обучение

Понадобятся исходные train/test и GPU для замороженного текстового признака.
CPU-зависимости — `requirements.txt`; GPU-среда отдельная, проверена на Python 3.11.
Все команды выполняются из корня проекта.

```bash
# Базовые признаки и экспорт только текстов; target на GPU не передаётся.
.venv/bin/python src/prepare_pctr.py --full
.venv/bin/python src/export_reranker_pairs.py

# На машине с GPU и доступом к этой папке.
python3.11 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install -r reports/gpu_requirements.txt
.venv-gpu/bin/python src/gpu_reranker.py --directory cache/reranker_v7 --download
.venv-gpu/bin/python src/gpu_reranker.py --directory cache/reranker_v7
mv cache/reranker_v7/result.json cache/reranker_v7/gpu_result.json

# Временная валидация.
.venv/bin/python src/prepare_reranker.py --validation-day 4
.venv/bin/python src/train.py --name reproduced_ranker --extra reranker_v7_day4 --validation-day 4 --iterations 643 --fixed-iterations
.venv/bin/python src/prepare_reranker.py --validation-day 3
.venv/bin/python src/train.py --name reproduced_ranker --extra reranker_v7_day3 --validation-day 3 --iterations 643 --fixed-iterations

# Финальная модель на всех пяти днях.
.venv/bin/python src/prepare_reranker.py --full
.venv/bin/python src/train.py --name reproduced_ranker --extra reranker_v7_full --full --iterations 643
.venv/bin/python src/pack_submission.py submission/reproduced_ranker.csv --candidates data/test.csv.gz --output submission/reproduced_ranker-top10.txt
.venv/bin/python src/verify_submission.py submission/reproduced_ranker.csv --candidates data/test.csv.gz --packed submission/reproduced_ranker-top10.txt
```

Существующие модели и CSV не перезаписываются: используйте новое имя запуска.
20-минутный лимит скрипта GPU ограничивает время расчёта; медленный пробный
прогон остановит полный запуск. Файл текстовых оценок test для CPU можно
пересоздать через `src/reranker_snapshot.py --export` после полного расчёта признаков.

## Ограничение глобальных признаков

Статистики pctr используют все предоставленные показы окна, включая более
поздние. Target в них нет, но поздние pctr могут косвенно отражать действия
покупателей; без точного времени показов это не разделить. Вариант только
по прошлым дням терял прирост. В онлайн-сервисе такие batch-статистики в этом
виде недоступны. Новые текстовые признаки зависят только от запроса и заголовка;
ограничение унаследованных глобальных признаков сохраняется.
