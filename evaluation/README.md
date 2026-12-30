# Adaptive D · Воспроизведение экспериментов

[Результаты](../results/README.md) · [Статья](../paper/main.pdf) · [Данные и словари](data/README.md)

## Проверка сохранённых измерений

Все команды выполняются из корня репозитория. Для пересчёта достаточно Python 3.12 и NumPy. Модели, сеть и ORX не требуются.

| Что проверить | Какие данные используются | Команда |
|---|---|---|
| [Числа в статье](../paper/README.md#verify-the-numbers) | Срез из 108 запросов, Mixed и весь HumanEval | `python3 paper/measure.py --check` |
| [Совместное сравнение Adaptive-DSpark и Adaptive-DFlash2](../results/dflash2/README.md) | Qwen, 120 запросов и срез из 108, Mixed, HumanEval на 164, 134 и 68 задачах | `python3 -m evaluation.dflash2.replay` |
| [Таблицы совместного сравнения](../results/dflash2/measurements.md) | Сверка сводки и таблиц с новым расчётом | `python3 -m evaluation.dflash2.report --check` |
| [HumanEval на Qwen](../results/humaneval/qwen/README.md) | Отдельный эксперимент Adaptive-DSpark, 164 задачи | `python3 -m evaluation.humaneval.results results/humaneval/qwen` |
| [HumanEval на LFM](../results/humaneval/lfm/README.md) | 164 задачи, включая расхождение с AR на задаче № 44 | `python3 -m evaluation.humaneval.results results/humaneval/lfm` |
| [Исходный эксперимент DSpark](../results/subset.md) | Qwen, 108 запросов, 14 режимов | `python3 -m evaluation.subset` |

В [совместной серии](dflash2/README.md) режим `round` обозначает Adaptive-DFlash2, а `dspark_round` — повторный замер Adaptive-DSpark. В исходной серии и в [отдельных экспериментах HumanEval](humaneval/README.md) режим `round` обозначает Adaptive-DSpark. Для сравнения драфтеров берите результаты одной серии.

## Исходный эксперимент Adaptive-DSpark на Qwen3-1.7B

Далее приведены команды для первой серии измерений DSpark. [Протокол](protocol.md) задаёт порядок замеров и критерий успеха. [Данные](data/README.md) описывают источники запросов и словарей.

### Пересчитать скорость без моделей и сети

Достаточно NumPy. [Сводка на 108 запросах](../results/subset.md) использует подвыборку, выбранную после просмотра результатов. [Скрипт](subset.py) проверяет полный тест, затем исключает по одному переводу с испанского на немецкий в каждом блоке обоих проходов для всех методов. Он выводит таблицы в терминал, сохраняя исходные файлы без изменений.

```sh
python3 -m evaluation.subset
```

Для [исходных 120 запросов и отдельного теста Mixed](../results/measurements.md) используйте полный пересчёт. [Программа анализа](analyze.py) читает записи отдельных ответов, время сервера, ID и решения каждого раунда. Она проверяет соответствие запросов [индексу](../results/data/panel.tsv), версии движка и зависимости от калибровки и обучения. Токенизатор и Metal не требуются.

```sh
python3 -m evaluation.analyze --timing-only
```

В `build/analysis/timing.json` сохраняются скорость, время ответа, парные интервалы, расхождения с AR и частоты выбора словарей. Сравнение по блокам находится в [comparisons.py](comparisons.py). Оба прохода одного блока всегда попадают в одну выборку. Для n-gram число проверенных черновиков не включает шаги без совпадений, поэтому продвижение на раунд для него не приводится.

### Пересчитать и проверить ответы

Для проверки синтаксиса JavaScript нужен Node.js в `PATH`. При подготовке результатов использован Node.js 26.5.0 с `--check`. Для Python используется `ast.parse`.

```sh
python3 -m pip install -r evaluation/scoring-requirements.txt
python3 evaluation/data/prepare.py --download
python3 -m evaluation.analyze
python3 -m evaluation.publish
```

Первый шаг подготовки загружает исходные наборы заданий и токенизатор. Подготовленные входы, эталоны и токенизатор сверяются с SHA-256. Эта команда не запускает языковые модели. Результат в `build/analysis/summary.json` включает [оценку заданий](quality.py) на первом проходе и распределение выбора словарей по частям Mixed. В каталогах `test/` и `mixed/` лежат построчные оценки `quality.jsonl.gz`. Позиции в `mixed/rounds.json` позволяют сопоставить решение с первым токеном после опоры. Разделы определены по границам блока Python. Отсутствие однозначных границ отмечено как `unclassified`. Сгенерированный код не выполняется.

На Mixed проверка структуры требует букв до и после единственного блока Python и синтаксически разбираемой функции с нужным именем. Язык и смысл объяснений, ход разбора и корректность программы по примерам эта проверка не устанавливает. Для разметки участков первого прохода достаточно одной пары границ кода, даже если проверка структуры не пройдена.

[Генератор таблиц и графика](publish.py) читает `summary.json` и записывает `measurements.md` и `task-speed.svg` рядом с ним. Для пересчёта таблиц статьи и сборки PDF см. [инструкцию по LaTeX](../paper/README.md).

### Повторить все шесть этапов на Apple Silicon

Используйте отдельную среду для конвертации EAGLE-3. Упаковка проверяет результат по хешу. Калибровка и тест используют собственные выходные каталоги. Подключите питание, оставьте один активный замер и избегайте другой нагрузки. Загрузка, прогрев и обработка входа измеряются отдельно от скорости декодирования.

```sh
python3 -m pip install -r evaluation/requirements.txt
sh src/Qwen3-1.7B/build.sh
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

### Где искать исходные измерения

В [манифесте выпуска](../results/runs.json) указаны идентификаторы ORX и ревизии для всех этапов. Ветка `research/qwen-retention` содержит подробные материалы в `experiments/qwen3-retention/`, включая снимки исходников и логи. В рабочем проекте с этой веткой доступен индекс результатов.

```sh
git show research/qwen-retention:experiments/qwen3-retention/results.md
```
