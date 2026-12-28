# Как проверить эксперимент на Qwen3-1.7B

[Протокол](protocol.md) задаёт порядок замеров и критерий успеха. [Данные](data/README.md) описывают источники запросов и словарей. Все команды выполняются из корня проекта. Для повторения использован Python 3.12.

## Пересчитать скорость без моделей и сети

Достаточно NumPy. [Программа анализа](analyze.py) читает записи отдельных ответов, время сервера, ID и решения каждого раунда. Она проверяет соответствие запросов [индексу](../results/data/panel.tsv), версии движка и зависимости от калибровки и обучения. Токенизатор и Metal не требуются.

```sh
python3 -m evaluation.analyze --timing-only
```

В `build/analysis/timing.json` сохраняются скорость, время ответа, парные интервалы, расхождения с AR и частоты выбора словарей. Сравнение по блокам находится в [comparisons.py](comparisons.py). Оба прохода одного блока всегда попадают в одну выборку. Для n-gram число проверенных черновиков не включает шаги без совпадений, поэтому продвижение на раунд для него не приводится.

## Пересчитать и проверить ответы

Для проверки синтаксиса JavaScript нужен Node.js в `PATH`. При подготовке результатов использован Node.js 26.5.0 с `--check`. Для Python используется `ast.parse`.

```sh
python3 -m pip install -r evaluation/scoring-requirements.txt
python3 evaluation/data/prepare.py --download
python3 -m evaluation.analyze
python3 -m evaluation.publish
```

Первый шаг подготовки загружает исходные наборы заданий и токенизатор. Подготовленные входы, эталоны и токенизатор сверяются с SHA-256. Эта команда не запускает языковые модели. Результат в `build/analysis/summary.json` включает [оценку заданий](quality.py) на первом проходе и распределение выбора словарей по частям Mixed. В каталогах `test/` и `mixed/` лежат построчные оценки `quality.jsonl.gz`. Позиции в `mixed/rounds.json` позволяют сопоставить решение с первым токеном после опоры. Разделы определены по границам блока Python. Отсутствие однозначных границ отмечено как `unclassified`. Сгенерированный код не выполняется.

[Генератор таблиц и графика](publish.py) читает `summary.json` и записывает `measurements.md` и `task-speed.svg` рядом с ним. Для таблиц и графика в статье см. сборку LaTeX.

## Повторить все шесть этапов на Apple Silicon

Используйте отдельную среду для конвертации EAGLE-3. Упаковка проверяет результат по хешу. Калибровка и тест используют собственные выходные каталоги. Подключите питание, оставьте один активный замер и избегайте другой нагрузки. Загрузка, прогрев и обработка входа измеряются отдельно от скорости декодирования.

```sh
python3 -m pip install -r evaluation/requirements.txt
sh src/qwen/build.sh
python3 -m venv build/qwen-convert
build/qwen-convert/bin/python -m pip install -r evaluation/conversion-requirements.txt
python3 scripts/qwen.py prepare --download --baselines --converter-python build/qwen-convert/bin/python
python3 evaluation/data/prepare.py --download
python3 -m evaluation.reproduce repeat-01 --through train
```

| Этап | Что проверить |
|---|---|
| verify | Штатный DSpark K4, полная и четыре короткие головы, сверка с CPU, признаки и n-gram на пяти отладочных входах |
| teacher | Метки пяти голов на одних и тех же префиксах из 240 train и 60 cal |
| calibrate | 31 конфигурация на 60 cal, выбор Fixed и Fixed 8K, параметров драфтеров и цен |
| train | Обучение и выбор эпохи, равенство решений Python и C++, измерение пяти режимов на cal |
| test | 14 режимов, 120 других запросов, два прохода в разном порядке |
| mixed | 12 длинных запросов с переходами между кодом и пояснениями, два прохода |

Сначала проверьте `build/qwen/replications/repeat-01/data/train/`. Файл `model.json` содержит цены, λ, выбранную эпоху и хеш весов. Файл `validation.json` показывает результат сверки решений, а `summary.json` — скорость на калибровке. При продолжении без изменений уже завершённые этапы переиспользуются.

```sh
python3 -m evaluation.reproduce repeat-01 --resume
```

[Локальный запуск](reproduce.py) использует тот же [код измерения](study.py), что и ORX. Новая серия получает свои цены и веса. Исходные данные каждого запуска остаются в `build/qwen/runs/`. В `build/qwen/replications/repeat-01/` сохраняются конфигурации, `runs.json`, переносимые записи `data/` и итоговый расчёт `analysis/`. Повтор не меняет веса демонстрации или результаты статьи. Для пересчёта собственных записей передайте `--data build/qwen/replications/repeat-01/data` в команду анализа.

## Где искать исходные измерения

В [манифесте выпуска](../results/runs.json) указаны идентификаторы ORX и ревизии для всех этапов. Ветка `research/qwen-retention` содержит подробные материалы в `experiments/qwen3-retention/`, включая снимки исходников и логи. В рабочем проекте с этой веткой доступен индекс результатов.

```sh
git show research/qwen-retention:experiments/qwen3-retention/results.md
```
