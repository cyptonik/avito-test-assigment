# Решение

Финальная версия — **catboost_user_trees_v12**, результат платформы
**NDCG@10 = 0.32490152** по 10 466 выдачам с действиями. Это лучшая и последняя
из пяти известных отправок. Предыдущий результат — 0.32393690;
прирост **+0.00096462**. От первой отправки (0.29556696) прибавилось 0.02933456.
[Запись результата](reports/platform_result.json),
[файлы и контрольные суммы](reports/final_result.json).

## Модель и признаки

CatBoostRanker: **1311 деревьев, 102 признака**, глубина 6, learning_rate 0.07,
seed 42, border_count 64, l2_leaf_reg 5, max_ctr_complexity 1.
Функция потерь — `YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition`.
Категориальные признаки — category и location_id.

- 77 признаков объявления, истории покупателя и текущей выдачи: цена, возраст,
  pctr, категория, локация, ранги, сравнения цен, совпадения слов, BM25/IDF.
- 12 статистик по всем исходным показам окна: частоты объявления/запроса,
  средний pctr и разброс по объявлению, контекст цены и запроса.
- 7 дополнительных pctr-признаков: ранг и отставание относительного pctr в выдаче,
  перцентиль среди показов объявления, отношения к медиане и максимуму,
  z-оценка и отношение к среднему за тот же день.
- 3 признака BGE: logit близости query/title, его перцентиль внутри выдачи
  и отставание от максимума.
- 3 признака USER: косинус query/title, его перцентиль внутри выдачи
  и отставание от максимума.

Обе текстовые модели заморожены и не обучались на target:

| Модель | Ревизия | Расчёт |
| --- | --- | --- |
| BAAI/bge-reranker-v2-m3 | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | FP16, 128 токенов на пару, batch 128 |
| deepvk/USER-bge-m3 | `0cc6cfe48e260fb0474c753087a69369e88709ae` | CLS pooling, L2-нормировка, FP16, 128 токенов на текст, batch 256 |

Повторяющиеся тексты и пары считаются один раз. Для замороженных моделей
out-of-fold обучение не требуется. E5 и маленькая сеть проверялись отдельно,
но в финальное решение не вошли.

CatBoost обучен на всех кандидатах выдач с действиями за дни 0–4:
1 052 596 строк, 31 292 выдачи. Выдачи без действий исключены из обучения
и официального среднего NDCG, но **учитываются в глобальных статистиках**:
они считаются по всем 3 241 272 строкам train. Train (дни 0–4) и test
(дни 8–12) обрабатываются отдельно. Target в признаках не используется.

## Проверка и выбор

Временные разбиения: обучение 0–2, проверка 3; обучение 0–3, проверка 4.
На дне 4 просмотрен полный бюджет 1500 деревьев и выбраны 1311;
на дне 3 проверено то же фиксированное число. Финальное обучение — на днях 0–4.

| День | reranker_v7, 643 дерева | Финальная модель | Разность | Парный 95% интервал |
| --- | ---: | ---: | ---: | --- |
| 3 | 0.32587767 | 0.32949972 | +0.00362206 | [+0.00095542; +0.00634284] |
| 4 | 0.35086729 | 0.35456588 | +0.00369859 | [+0.00124786; +0.00621491] |

Bootstrap: 5000 повторов по выдачам, seed 42. Эти дни неоднократно использовались
для выбора моделей; интервалы не учитывают этот выбор, зависимость покупателей
и запросов и временной сдвиг. По одному среднему на скрытом test значимость
разности оценить нельзя. [Отчёт выбранной модели](reports/experiments/text_v10/catboost_user_trees_v12.json),
[все эксперименты](EXPERIMENTS.md).

Метрика использует target 0/1/3 напрямую, без преобразования 2^target−1.
Сортировка: score по убыванию, при равенстве item_id лексикографически
по возрастанию. Учитываются первые 10 позиций с делением на log₂(i+1),
нормировка на идеальную выдачу и среднее по выдачам с target > 0.

## Откуда прирост и какие есть ограничения

Самый большой шаг на платформе — global_v4: **+0.02160543** к лексической модели.
Аудит показал, что основной сигнал этой группы дают сравнения pctr показа
с pctr других показов того же объявления. Дополнительные pctr-признаки дали
ещё +0.00068424, BGE — +0.00608027. Последний шаг, USER вместе с увеличением
числа деревьев, дал +0.00096462; по платформе разделить вклад этих двух изменений
нельзя, поскольку они отправлены вместе.

Глобальные статистики используют всё предоставленное окно, включая более
поздние показы. Target в них нет, но поздние pctr могут косвенно отражать
действия покупателей. Без времени показов внутри дня это не отделить
от обычного сигнала соответствия запросу. Вариант только по прошлым дням
терял прирост. **В реальном сервисе такие статистики в момент показа недоступны.**
Текстовые признаки зависят только от запроса и заголовка; для них этого
ограничения нет. Высокая оценка платформы подтверждает перенос признаков,
но не проверяет доступность информации в момент показа.

Локальный прирост не равен приросту на платформе. Test содержит примерно
втрое меньше выдач за пятидневное окно: другие показы объявления встречаются
реже, нулевой разброс pctr — примерно у 85% строк против 72% в train.
Это возможная причина слабого переноса дополнительных pctr-признаков,
но не доказанная: меняются также период и состав выдач, а локальные дни
использованы для подбора. Переобучение с разреженными статистиками не помогло.

## Повторить прогноз на CPU

Проверено на Python 3.14.10. Положите исходный `test.csv.gz` в `data/`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/predict.py --output submission/reproduced.csv
.venv/bin/python src/pack_submission.py submission/reproduced.csv --candidates data/test.csv.gz --output submission/reproduced-top10.txt
.venv/bin/python src/verify_submission.py submission/reproduced.csv --candidates data/test.csv.gz --packed submission/reproduced-top10.txt
.venv/bin/python -m unittest discover -s tests -v
```

По умолчанию используется финальная модель. В Git входят сама модель и два
компактных снимка test: `models/reranker_v7_test_text.npz` и
`models/embedding_user_test_text.npz`. Они содержат замороженные текстовые
оценки без меток и привязаны к точным байтам test и порядку кандидатов.
Остальные признаки считаются на CPU. Bundle проверяет контрольные суммы
модели, USER-снимка, генератора и порядок признаков; BGE-снимок проверяется
своим генератором.

Прогноз совпал с CSV отправки побайтово, в том числе при пустом кэше;
с серверными скорами — точно.
Проверены 979 632 пары, 29 368 выдач и 287 393 позиции пакета. Проходят 24 теста.
[Отчёт проверки](reports/experiments/text_v10/catboost_user_trees_v12_verification.json).
Старые модели и ответы удалены из рабочего каталога; они доступны в Git
в коммите `2906526`. Финальная модель и текстовые снимки сохранены.
Существующий CSV не перезаписывается: выбирайте новое имя результата.

## Повторить обучение

Нужны исходные train/test и GPU для текстовых оценок. Команды ниже предназначены
для чистого рабочего каталога с исходниками решения. Существующие кэши и
результаты не перезаписываются. На кластере использовались A100 и отдельные
окружения Python 3.11. Зависимости зафиксированы полностью:
[BGE](reports/gpu_requirements.txt),
[USER и финальный CatBoost](reports/experiments/text_v10/gpu_requirements.txt).

Сначала подготовьте базовые признаки и BGE:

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

Параметры Slurm (`partition`, `gres`) зависят от кластера. Затем рассчитайте
замороженные энкодеры. Скрипт воспроизводит исходный расчёт USER и E5;
финальная модель использует только USER.

```bash
mkdir -p cache/reranker_v7/text_v10
cp reports/experiments/text_v10/revisions.json cache/reranker_v7/text_v10/revisions.json
python3.11 -m venv cache/reranker_v7/text_v10/.venv
cache/reranker_v7/text_v10/.venv/bin/python -m pip install -r reports/experiments/text_v10/gpu_requirements.txt
cache/reranker_v7/text_v10/.venv/bin/python src/gpu_embeddings.py --directory cache/reranker_v7/text_v10 --download
srun --partition=gpu --gres=gpu:nvidia:1 --cpus-per-task=4 --mem=16G --time=00:25:00 cache/reranker_v7/text_v10/.venv/bin/python src/gpu_embeddings.py --directory cache/reranker_v7/text_v10
cp cache/reranker_v7/text_v10/user_cosine.npy cache/reranker_v7/text_v10/user_result.json cache/text_v10/
```

Финальная конфигурация сохранена в
[final_training_config.json](reports/experiments/text_v10/final_training_config.json).
Для повторения возьмите новое имя, чтобы сохранить готовые артефакты:

```bash
python3 - <<'PYCONFIG'
import json
from pathlib import Path
cfg = json.loads(Path('reports/experiments/text_v10/final_training_config.json').read_text())
cfg[0]['name'] = 'reproduced_user_trees'
Path('cache/text_v10/reproduce_config.json').write_text(json.dumps(cfg))
PYCONFIG
cache/reranker_v7/text_v10/.venv/bin/python src/cluster_final_ranker.py --directory cache/text_v10 --config cache/text_v10/reproduce_config.json
```

Модель, отчёт обучения и скоры test появятся в `cache/text_v10/results/`.
Итоговый отчёт исходного обучения с именами всех 102 признаков и параметрами —
[training.json](reports/experiments/text_v10/catboost_user_trees_v12_training.json).
Для повторения временной проверки сначала подготовьте
`prepare_reranker.py --validation-day 3` и `--validation-day 4`, затем
`export_embedding_inputs.py`; конфигурации и результаты сохранены в
[comparison.json](reports/experiments/text_v10/comparison.json),
обучение выполняет `src/cluster_ranker_experiment.py`.

Для прогноза готовой модели пересчитывать GPU-признаки не требуется.
После переноса файлов отдельная папка Avito на сервере удалена вместе
с `.venv`, весами, данными и кэшами; другие проекты не затронуты.
[Отчёт об очистке](reports/experiments/text_v10/server_cleanup.json).
