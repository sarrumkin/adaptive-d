# Запуск Adaptive D

На Apple Silicon нужны Metal, инструменты разработчика Xcode, CMake, Git, curl и Python. Проверяли с Python 3.12. Из корня проекта создайте среду и установите NumPy. Для демонстрации обеих моделей этого достаточно.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.2.6
```

## Qwen3-1.7B

Можно установить один или оба драфтера. У каждого своя сборка с подходящими весами роутера. Параметры `--drafter` и `--work` указывайте перед `prepare` или `run`.

### Adaptive-DSpark

```sh
sh src/Qwen3-1.7B/build.sh
python3 scripts/qwen.py prepare --download
python3 scripts/qwen.py run "Приведи код функции is_even(n) в блоке Python. Затем в одном предложении по-русски объясни, что вернёт is_even(7)." --trace
```

Сборка использует собственную [ревизию llama.cpp](../artifacts/assets.json) и [патч](../src/Qwen3-1.7B/patches/llama.cpp.patch). В `build/qwen/` находятся модели, сервер и распакованные таблицы. После первого запуска достаточно последней команды. Две модели Q8_0 загружаются в один локальный процесс. Укороченные головы готовятся из их строк при старте. [Веса роутера, списки ID и лексические признаки](../artifacts/Qwen3-1.7B/) входят в проект.

### Adaptive-DFlash2

```sh
sh src/Qwen3-1.7B/build.sh build/dflash2 dflash2
python3 scripts/qwen.py --drafter dflash2 prepare --download
python3 scripts/qwen.py --drafter dflash2 run "Напиши на Python функцию is_even(n) и объясни по-русски результат для 7." --trace
```

Эта сборка находится в `build/dflash2/`. Для установки без сети положите в этот каталог `llama.tar.gz`, а в его подкаталог `models/` поместите `Qwen3-1.7B-Q8_0.gguf` и `qwen3-17b-dflash2-Q8_0.gguf`. Выполните те же команды без флага `--download`. [Схема селектора и проверка результатов](../evaluation/dflash2/README.md).

### Выбор словаря в обеих версиях Qwen

| Значение `--mode` | Выбор головы |
|---|---|
| `round` | Сеть выбирает одну из пяти голов перед каждым черновиком. По умолчанию |
| `once` | Первое решение той же сети на весь ответ |
| `general` | Выбор между Full и FR32 |
| `specialists` | Выбор между Russian, Python и Spanish |
| `full`, `fr32`, `russian`, `python`, `spanish` | Один заданный словарь на весь ответ |

Чтобы повторить запуск DSpark без сети, разместите архив исходников в `build/qwen/llama.tar.gz`, а два файла `Qwen3-1.7B-Q8_0.gguf` и `Qwen3-1.7B-DSpark-Q8_0.gguf` в `build/qwen/models/`. Выполните сборку и подготовку без `--download`. Параметр `--work` перед подкомандой указывает другой каталог сборки. Например, `sh src/Qwen3-1.7B/build.sh build/local` соответствует `python3 scripts/qwen.py --work build/local prepare`.

## LFM2.5-2.6B

```sh
python3 scripts/build.py
python3 scripts/prepare.py --download
python3 scripts/run.py "Напиши функцию сортировки на Python и объясни её работу." --trace
```

Для LFM используются [патч для llama.cpp b11201](../src/LFM2.5-2.6B/patches/llama.cpp.patch) и [собственные веса и словари](../artifacts/LFM2.5-2.6B/). Роутер выбирает на каждом раунде. Если исходники и обе модели уже загружены, укажите архив и каталог с оригинальными именами GGUF. Внешний каталог должен оставаться доступным после подготовки.

```sh
python3 scripts/build.py --archive /path/to/llama-source-b11201.tar.gz
python3 scripts/prepare.py --models /path/to/gguf
```

## Параметры обеих моделей

| Параметр | Действие |
|---|---|
| `--verification l4` | Проверять до четырёх предложений. По умолчанию |
| `--verification l2` | Только для DSpark. Проверять до двух предложений из того же черновика K4 |
| `--max-tokens 256` | Лимит ответа. Вместе с оформленным запросом доступно 2 048 токенов у Qwen и 4 096 у LFM |
| `--trace` | После генерации вывести в stderr позицию, словарь и длину проверки |

Строка `adaptive pos=45 head=python L=4` означает, что на позиции 45 выбран словарь Python и разрешена проверка до четырёх предложений. Буква L задаёт предел. Сколько токенов примет цель, определяется при проверке. Текст ответа выводится в stdout. Каждый вызов запускает сервер на одном слоте, генерирует жадно и завершает процесс.

## Проверки

```sh
python3 -m unittest discover -s tests -v
```

У каждой пары моделей есть отдельный тест Metal. Для всех трёх проверок подготовьте DSpark на LFM и обе сборки Qwen. Проверки с дополнительными зависимостями и данными помечаются как пропущенные, если их нет. Для полного набора установите `evaluation/requirements.txt` и [подготовьте входы](../evaluation/data/README.md). [Повторение измерений](../evaluation/README.md) отдельно описывает установку внешних драфтеров и обучение роутера.
