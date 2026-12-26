# Версии Adaptive DSpark и запуски ORX

[Итог](README.md) · [Сводная таблица](docs/results.md) · [Архитектура](docs/architecture.md) · [Обучение](docs/training.md) · [Методика](docs/evaluation.md)

Номера присвоены ретроспективно для навигации по экспериментам. Номер описывает принцип работы. Модификация уточняет правило, длину или частоту выбора. Идентификатор запуска и ревизия указывают на конкретную реализацию. Это позволяет различать несколько вариантов внутри одного запуска и один алгоритм на разных выборках. Git-теги для этой нумерации не создавались.

| Версия | Изменение | Названия в данных | Статус |
|---|---|---|---|
| [v1.0](versions/v1.0/README.md) | Выбор EN или RU на запрос | `language` | Измерено. Выгода для полного времени очереди не установлена |
| [v1.1](versions/v1.1/README.md) | Добавлены тип задачи, затем правила для свободной генерации | `task`, `adaptive`, позднее `legacy` | Измерено. На EN/RU преимущества перед v1.0 нет |
| [v1.2](versions/v1.2/README.md) | Добавлены Spanish, разбор цитат и проверка поддержки формата | `rules`, `centroid`, `bayes`, `hybrid`, `guarded`, `quoted`, `open` | Измерено. У финального `open` положительный результат на 60 запросах |
| [v2.0](versions/v2.0/README.md) | Одна MLP, пять голов, решение каждый раунд | `res-augmented` / `round-l4`, `round-l2`. Контроль `res-once` / `once` | Основной живой результат для словаря. Есть расхождения с AR |
| [v2.1](versions/v2.1/README.md) | Та же MLP, добавлен выбор проверяемого префикса L | `round-dynamic` | Предварительный живой результат на восьми задачах. Цель +3% к L2 не достигнута |

## Реестр основных запусков

Указана дата начала по Москве. Ссылки на коротких ID ведут к логам. В манифестах приведены полные идентификаторы проекта, эксперимента и запуска, ревизия кода ORX, команда и расположение исходных измерений. Общая команда внутри зафиксированных снимков — `python3 run.py`. Ревизии в таблице относятся к измеренным веткам ORX. [Общая хронология экспериментов](../chronology.md)

### v1 · Решение перед запросом

| Дата, 2026 | Запуск | Ревизия | Что зафиксировано | Манифест |
|---|---|---|---|---|
| 03.12 | [`03088d92`](benchmarks/data/run.log) | `401afce628` | v1.0 `language` и v1.1 `task`, одна [выборка EN/RU](docs/benchmarks/results.md) | [EN/RU](benchmarks/runs.json) |
| 03.12 | [`7a6a093c`](benchmarks/free-generation/data/run.log) | `4afd1a97ba` | [Калибровка постоянных режимов](benchmarks/free-generation/summary.json) | [Калибровка](benchmarks/free-generation/runs.json) |
| 03.12 | [`fd15aafa`](benchmarks/adaptive-generation/data/run.log) | `1aaee95401` | v1.1 `adaptive`, [вопросы и код](docs/benchmarks/adaptive-generation/results.md) | [Свободная генерация](benchmarks/adaptive-generation/runs.json) |
| 04.12 | [`10685a93`](benchmarks/multidomain/calibration/run.log) | `ccf0d75f96` | [Калибровка v1.2](docs/benchmarks/multidomain/calibration/results.md) | [Multidomain](benchmarks/multidomain/runs.json) |
| 04.12 | [`7217f764`](benchmarks/multidomain/data/run.log) | `3e55aebb22` | v1.1 `legacy` и пять вариантов v1.2, [100 запросов](docs/benchmarks/multidomain/results.md) | [Multidomain](benchmarks/multidomain/runs.json) |
| 04.12 | [`8ed86763`](benchmarks/multidomain/confirmation/run.log) | `5181889734` | v1.2 `quoted`, [подтверждение](docs/benchmarks/multidomain/confirmation/results.md) | [Multidomain](benchmarks/multidomain/runs.json) |
| 04.12 | [`8e611dba`](benchmarks/multidomain/open-set/run.log) | `dfd987a83d` | v1.2 `open`, [открытый набор](docs/benchmarks/multidomain/open-set/results.md) | [Multidomain](benchmarks/multidomain/runs.json) |

### v2 · Решение внутри ответа

| Дата, 2026 | Запуск | Ревизия | Что зафиксировано | Манифест |
|---|---|---|---|---|
| 21.12 | [`643ff82d`](benchmarks/block-head-routing/learned-policy/data/orx/augmented/run.log) | `869f4a67d7` | [Обучение augmented](benchmarks/block-head-routing/learned-policy/data/models/augmented/model.json) | [Обучение](benchmarks/block-head-routing/learned-policy/runs.json) |
| 21.12 | [`fe715d04`](benchmarks/block-head-routing/learned-policy/data/orx/freeze/run.log) | `631ad4ab40` | [Фиксация сети и цен](benchmarks/block-head-routing/learned-policy/decision.json) | [Обучение](benchmarks/block-head-routing/learned-policy/runs.json) |
| 21.12 | [`70c5dc78`](benchmarks/block-head-routing/learned-policy/data/orx/evaluation/run.log) | `9f7075f85d` | [Офлайн-оценка на записанных префиксах](benchmarks/block-head-routing/learned-policy/results.md) | [Обучение](benchmarks/block-head-routing/learned-policy/runs.json) |
| 23.12 | [`1a2fd161`](benchmarks/block-head-routing/live-policy/data/orx/cal/run.log) | `ba95e337ed` | [Живая калибровка голов](benchmarks/block-head-routing/live-policy/cal.json) | [Живые замеры](benchmarks/block-head-routing/live-policy/runs.json) |
| 24.12 | [`8de687d0`](benchmarks/block-head-routing/live-policy/data/orx/test/run.log) | `ff59c8f545` | v2.0 Round L4, [Public](benchmarks/block-head-routing/live-policy/results.md) | [Живые замеры](benchmarks/block-head-routing/live-policy/runs.json) |
| 24.12 | [`90b19c32`](benchmarks/block-head-routing/live-policy/data/orx/fixed_l/run.log) | `f6e2c2e324` | [Калибровка L1…L4](benchmarks/block-head-routing/live-policy/fixed_l.json), выбор L2 для v2.0 | [Живые замеры](benchmarks/block-head-routing/live-policy/runs.json) |
| 24.12 | [`f429cc83`](benchmarks/block-head-routing/live-policy/data/orx/long-mixed/run.log) | `e1c81217ca` | v2.0 Once и Round, [русский текст с Python](benchmarks/block-head-routing/live-policy/long-mixed-results.md) | [Живые замеры](benchmarks/block-head-routing/live-policy/runs.json) |
| 25.12 | [`b6593d29`](benchmarks/block-head-routing/live-policy/data/orx/russian-long/run.log) | `b395dd3554` | v2.0 Once, Round L4, Round L2 и v2.1 Dynamic, [русский без кода](benchmarks/block-head-routing/live-policy/russian-long-results.md) | [Живые замеры](benchmarks/block-head-routing/live-policy/runs.json) |

Первый запуск длины [`5fcc8c7a`](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/adaptive-l-unmeasured/run.log) отменён, `answered=false`. Результат Dynamic относится к завершённому `b6593d29`. [Код этой сборки](benchmarks/block-head-routing/live-policy/data/orx/russian-long/source.tar.gz) · [Ответы и трассы](benchmarks/block-head-routing/live-policy/data/orx/russian-long/evidence.tar.gz)

## Другие исследования

Отдельные проверки гипотез и альтернативные алгоритмы не получают номера основной линии. У них собственные контроли, единицы измерения и ограничения.

В отдельной проверке готовые классификаторы различали код, математику и другие запросы. S1 распознал все 12 публичных заданий на код, но на коротких запросах со сменой требуемого действия уступил правилам. [Сравнение на 96 запросах без детектора macOS](benchmarks/task-intent/results.md)

На 48 сложных запросах BigCodeBench и PolyMath выбор головы по первому проходу дал во втором 80,63 против 80,53 ток./с у штатной головы. Даже при выборе по скоростям самого второго прохода верхняя граница выигрыша составила 0,293% при целевых 3%. Живой тест роутера пропущен по протоколу. [Результаты](docs/benchmarks/intent-routing/results.md) · [Протокол трёх опытов](docs/benchmarks/intent-routing/protocol.md) На 180 закрытых запросах для выбора действия SetFit получил macro-F1 0,901, правила — 0,213, замороженный MiniLM — 0,814. На 60 внешних запросах p95 SetFit составил 22,18 мс. [Сравнение шести классификаторов](benchmarks/intent-routing/actions/summary.json)

В отдельном опыте K4 выбор кластеров на каждой позиции дал 58,75 ток./с против 71,31 у FR32 на 23 из 56 блоков. [Перенос DynaSpec и причины потери скорости](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/dynaspec/README.md)

Если среди первых 16 ID ответа есть токен вне словаря специалиста, он всё же опережает штатный K2 в 34 из 59 таких случаев на коротких заданиях. [Проверка сигнала по началу ответа](benchmarks/block-head-routing/results.md)

В [офлайн-пилоте обучаемого роутера LFM K4](benchmarks/block-head-routing/lfm-pilot/results.md) выбор головы оказался на 0,40% хуже постоянной FR32 по расчёту на одинаковых опорах. Обученный прогноз длины с признаками DSpark дал на 6,04% больше продвижения при тех же 16 проверках на восемь запросов. Эта оценка получена офлайн. [Схема роутера](docs/block-head-routing.md)

В [офлайн-проверке обучаемого выбора словаря на каждом раунде](benchmarks/block-head-routing/learned-policy/README.md) лучший живой контроль на калибровке — штатный DSpark, 67,55 decode TPS. На 120 промптах выбор из пяти голов дал +9,62% по расчёту на опорах штатной. Средняя оценка с закрытым рассуждением +5,51%. На 96 чатах роутер уступил постоянной FR32 на 0,22%. [Веса и порядок вызова](benchmarks/block-head-routing/learned-policy/reproduction.md) · [Откуда берётся выигрыш и почему он может сократиться](benchmarks/block-head-routing/learned-policy/results.md)

В [отдельном опыте с длиной принятия](benchmarks/block-head-routing/learned-depth/README.md) словари зафиксированы. На основных заданиях прогноз роутера уменьшил RMSE на 13,96% к среднему по голове. До DSpark ранняя модель дала 7,31%. При закрытом рассуждении соответствующие снижения 3,86% и 4,52%. После общих слоёв уверенность DSpark с поправкой на голову дала 16,63% и 15,93%. Физическая глубина черновика осталась равна четырём.

**Открытые вопросы.** Адаптивный K, одновременное распределение бюджета между запросами, отдельная сеть для выбора раз в запрос и перенос весов на другую LFM пока не проверены в живых версиях. [Гипотезы и первоначальный план](docs/block-head-routing.md)
