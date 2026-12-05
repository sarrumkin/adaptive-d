# Воспроизведение измерений Adaptive-DSpark

Команды выполняются из корня исследовательского репозитория. ORX хранит ревизии исполняемого кода отдельно от этого репозитория. Для каждого измерения в манифесте указаны проект, эксперимент, запуск, Git commit и команда. Исходные логи доступны через `orx logs RUN_ID`. [Запас скорости голов](../../../benchmarks/intent-routing/headroom/runs.json) · [Классификаторы действий](../../../benchmarks/intent-routing/actions/runs.json) · [Оценка ответов](../../../benchmarks/intent-routing/headroom/quality/runs.json)

## Входы и выбор голов по первому проходу

Восемь блоков калибровки и двенадцать отложенных блоков строятся из трёх файлов Parquet. На исследовательском стенде копии лежат в `tmp/intent-protocol-inputs/{bcb,ru,es}.parquet`. Адреса и SHA-256 опубликованы вместе с ревизиями оценщиков. Тексты, которые получил сервер, можно восстановить независимо и побайтно сравнить с манифестами. [Источники и SHA-256](../../../benchmarks/intent-routing/headroom/sources.json) · [Исходные ID задач](hard-panel.csv)

```sh
intent_dir=experiments/adaptive-dspark/benchmarks/intent-routing
intent_docs=experiments/adaptive-dspark/docs/benchmarks/intent-routing
headroom_run=c71d9c8f-45ae-4387-9518-1a1a14e0c3d5
panel_check=$(mktemp -d)
uv run --no-project --with duckdb==1.4.3 python "$intent_dir/headroom/prepare.py" \
  tmp/intent-protocol-inputs "$intent_docs/hard-panel.csv" "$panel_check"
cmp "$panel_check/calibration.json" "$intent_dir/headroom/calibration.json"
cmp "$panel_check/test.json" "$intent_dir/headroom/test.json"

python3 "$intent_dir/headroom/freeze_a.py" "$intent_dir/headroom/data/pass-A-rows.jsonl.gz" \
  "$headroom_run" "$intent_dir/headroom/selection-A.json"
```

Последняя команда сверяет все 240 строк A, контрольную сумму исходных строк, выбор постоянной головы и 48 индивидуальных назначений. Она также сравнивает ID и причины остановки всех четырёх голов с greedy AR. Для этой проверки достаточно стандартной библиотеки Python. [Выбор и парные расхождения A](../../../benchmarks/intent-routing/headroom/selection-A.json)

## Запас скорости на втором проходе

Полный пересчёт требует 480 строк из завершённого запуска. На исходном стенде `headroom/collect.py` проверяет статус и ревизию ORX, оба прохода, восемь принятых блоков в каждом, соответствие выбора замороженному A и журнал переходов нативного сервера. Для независимого пересчёта контрастов из одной сохранённой таблицы достаточно NumPy 2.3.5.

```sh
uv run --python 3.12 --no-project --with numpy==2.3.5 python "$intent_dir/headroom/analyze.py" \
  "$intent_dir/headroom/data/$headroom_run/rows.jsonl" "$intent_dir/headroom/calibration.json"
```

В выводе `contrasts.selected_A` содержит скорость и интервал для выбора по A с подстановкой фактических времён B. Поле `section2_speed_gate` определяет допуск к живому тесту, `mismatch` и `ar_drift` отражают два сравнения точности. Прогрев и служебные запросы исключены из decode TPS. В A штатная голова после возврата выполняет дополнительные пробы резидентных переходов. Их время входит в `process_s` этого режима. [Расчёт контрастов](../../../benchmarks/intent-routing/headroom/analyze.py) · [Сверка с нативными таймерами](../../../benchmarks/intent-routing/headroom/timing.py)

## Классификация действий и проверка качества ответов

Для классификаторов первичное свидетельство — предсказание каждого запроса, три измерения задержки каждого внешнего запроса и сохранённая конфигурация. Шесть условий используют одну разметку и один стенд. После сбора всех шести папок команда воспроизводит матрицы ошибок, macro-F1, парные интервалы по сюжетам и решение о допуске SetFit. Для сравнимости с сохранёнными результатами используется NumPy 1.26.4.

```sh
uv run --python 3.12 --no-project --with numpy==1.26.4 python "$intent_dir/actions/analyze.py" \
  "$intent_dir/actions/data"
```

Версии пакетов обучения, правила разметки, хеши выборок и ревизии контролей сохранены отдельно. Параметры, общие для всех запусков, задаёт `run.py` соответствующей ветки ORX. [Окружение SetFit](../../../benchmarks/intent-routing/actions/requirements.txt) · [Манифест разбиений](../../../benchmarks/intent-routing/actions/manifest.json) · [Ветви контролей](../../../benchmarks/intent-routing/actions/conditions.json)

Оценщик проверяет эталон каждого задания, затем исполняет тесты BigCodeBench и сравнивает математические ответы по правилам PolyMath. Каждая уникальная пара «задание, текст» оценивается один раз. В итоговую таблицу возвращаются все генерации с их режимами, проходами и причинами остановки. Команда `quality/collect.py RUN_ID ORX_GIT_REPO` сверяет вердикты с хешами исходных текстов и пересчитывает доли правильных ответов. [Проверка эталонов и ответов](../../../benchmarks/intent-routing/headroom/quality/grade.py) · [Сверка отдельных вердиктов](../../../benchmarks/intent-routing/headroom/quality/collect.py)

## Повторное измерение на стенде

Точный код каждого измерения задаёт commit в манифесте. Команда ветки — `python3 run.py`, backend — `local`. Исходные запуски рассчитаны на M1 Pro 16 ГиБ с Metal и питанием от сети. Веса, двоичные файлы сервера и головы сверяются по SHA-256. Копии веток для повторного измерения должны указывать в `workspace.txt` на каталог с подготовленными весами. У зависимых запусков также указываются ID нового запуска генерации или базовых правил. [Подготовка движка и весов](../multidomain/reproduce.md) · [Конфигурация движка](../../../benchmarks/multidomain/engine.json) · [Головы](../../../benchmarks/multidomain/heads.json) · [Протокол и допуск к опыту 3](protocol.md)
