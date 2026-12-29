# HumanEval Python на Apple Silicon

[Протокол Qwen](protocol.md) · [Протокол LFM](lfm.md) · [Порядок входов](panel.tsv) · [История LFM](lfm-history.json)

## Подготовка

Входной архив HumanEval загружается по версии из [реестра](../data/sources.json) и сверяется с SHA-256. Для автономного запуска положите его в `build/humaneval/HumanEval.jsonl.gz` внутри снимка или задайте `--source /path/to/HumanEval.jsonl.gz`. Скрипты читают модели из `ADAPTIVE_CACHE`. По умолчанию это локальный каталог `$HOME/Documents/ChatGPT/Speculative Decoding/build`. Кэш не изменяется.

- Qwen использует `qwen/env/bin/python` (CPython 3.12.7, NumPy 2.2.6, tokenizers 0.22.2) и файлы из [инструкции подготовки](../README.md) в `qwen/{models,metal,vocabularies,patched}`. Для точного повтора проверяются хеши десяти двоичных файлов из [калиброванной сборки](../../results/data/test/provenance.json). Независимая пересборка может дать другие хеши.
- Для LFM в корне кэша нужны обе GGUF LFM Q8_0, пакет `adaptive.bin` и исходники `llama.cpp.tar.gz` из [реестра весов](../../artifacts/assets.json). Скрипт использует то же окружение Python, CMake и компилятор Apple. Сборка для всех режимов LFM создаётся один раз внутри снимка.

## Запуск

В локальном проекте ORX без синхронизации с GitHub создайте два отдельных корневых эксперимента на зафиксированных коммитах с командами из таблицы. Используйте `orx exp view set` с параметрами `--config` для плана и `--file` для отображения. Для LFM в представлении замените FR32 на Full и `fr32_tps` на `full_tps`.

| Модель | Коммит | Команда ORX | План |
|---|---|---|---|
| Qwen3-1.7B | `5dcaf66` | `sh evaluation/humaneval/local.sh` | [qwen.json](qwen.json) |
| LFM2.5-2.6B | `1a91ac2` | `sh evaluation/humaneval/lfm.sh` | [lfm.json](lfm.json) |

Запускайте только один эксперимент за раз на питании от сети. Из рабочей копии с обоими протоколами можно выполнить последовательность ниже. Вместо переменных подставьте ID экспериментов и ID запуска, который напечатает первая команда. Для каждого нового повтора нужны новые каталоги экспорта и отдельные ID экспериментов.

```sh
orx exp run "$QWEN_EXPERIMENT" --backend local
python3 -m evaluation.humaneval.sequence "$QWEN_EXPERIMENT" "$QWEN_RUN" "$LFM_EXPERIMENT"
```

[Оркестратор](sequence.py) проверит завершение Qwen, пересчитает все оценки, сохранит их в `results/humaneval/qwen` и только затем запустит LFM, если у него ещё нет запуска. Экспорт LFM попадёт в `results/humaneval/lfm`. При неудаче первого задания последовательность остановится. Без флага `--record-on orx/humaneval` скрипт не выполняет Git-коммитов. С этим флагом он сохраняет только новые файлы измерений и результатов в указанной ветке.

## Проверка без моделей

Нужны CPython 3.12 и NumPy. [Проверка](results.py) сверяет расписание, данные сервера, условия измерений, состав выборок, артефакты и пересчитанные интервалы. Полные проверки кода запуска в тестах используют также tokenizers.

```sh
python3 -m unittest discover -s tests -p 'test_humaneval*.py'
python3 -m evaluation.humaneval.results results/humaneval/qwen
python3 -m evaluation.humaneval.results results/humaneval/lfm
python3 -m evaluation.humaneval.analyze results/humaneval/lfm --extra
```

Каждая папка результатов содержит ответы по запросам, серверные времена и условия серий, отдельную проверку до замеров, выбор словаря по раундам, версии входов и бинарников, парные оценки и контрольные суммы. `summary.json` содержит три предзаданных среза модели, `additional.json` — общий срез и для LFM также срез v2.0. Поля `differences` перечисляют все расхождения с AR по заданию и проходу. Сырые попытки остаются в выделенном каталоге запуска ORX.

Оценки для отдельного полного прохода можно пересчитать независимо по выходным данным ORX или по сохранённому архиву. Последний аргумент задаёт отдельный выходной каталог для прохода. Оценки по одному проходу описательные, основной результат требует обоих проходов.

```sh
python3 -m evaluation.humaneval.by_pass results/humaneval/qwen 1 build/qwen-first
python3 -m evaluation.humaneval.by_pass results/humaneval/qwen 2 build/qwen-second
```

## Дополнительные проверки

[Аудит пересечений LFM](overlap.py) читает локальные архивы ORX, считает ID задач Python и родственных заданий JavaScript. Для Python отдельно ищет в запросах полный текст задачи после нормализации пробельных символов. [Результаты сверки](../../results/humaneval/lfm-overlap.json) включают контрольные суммы первоисточников. В архиве обучающей панели 528 строк, включая варианты с пояснениями. Сравнение не исключает семантических дублей с другим текстом.

[Аудит измерений](audit.py) проверяет, что сохранённые события действительно соответствуют выходным токенам, словарям и счётчикам серверов. Сопоставляет повторы по каждой задаче и методу. Если какую-либо серию пришлось повторить, отдельно оценивает эффект без затронутых блоков целиком, на всех оставшихся задачах основной выборки и в обоих проходах сразу. Это дополнительная проверка устойчивости после отключения питания. В основной результат входят все предусмотренные протоколом блоки.

```sh
python3 -m evaluation.humaneval.overlap
python3 -m evaluation.humaneval.audit results/humaneval/qwen
python3 -m evaluation.humaneval.audit results/humaneval/lfm
```
