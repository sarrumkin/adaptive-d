# Пересчёт и повтор свободной генерации

**Проверить опубликованные числа.** Из корня репозитория запустите в Python 3.12 с NumPy 2.5.4. Первая команда проверяет все таймеры по нативным логам 49 серверов, порядок, число запросов и токены. Вторая исполняет сгенерированные функции на пяти примерах на задачу в отдельных ограниченных процессах.

```sh
study=experiments/adaptive-dspark/benchmarks/free-generation
code=experiments/adaptive-dspark/src/free-generation
python "$code/analyze.py" > /tmp/free-generation-summary.json
cmp /tmp/free-generation-summary.json "$study/summary.json"
python "$code/check_functions.py" > /tmp/free-generation-python.json
cmp /tmp/free-generation-python.json "$study/data/function-checks.json"
```

**Восстановить входы и веса.** Сохраните исходный архив CPython 3.13.0 в `tmp/open-generation-input/Python-3.13.0.tar.xz`. Понадобятся два исходных GGUF LFM и DSpark, токенизатор и архив Tatoeba из предыдущего исследования. Подготовка на Python 3.12 с tokenizers 0.23.3 и NumPy 2.5.4 заново производит выборку из банка, частоты, ранги и оба готовых Q8 GGUF в `tmp/open-generation-input/heads`. На входах CPython сохранены оригинальные комментарии и документация. Английский контроль воспроизводится до последнего ID. Сборка каждого GGUF проверяет исходные байты отобранных строк. [Карточка релиза](https://www.python.org/downloads/release/python-3130/) · [Архив CPython](https://www.python.org/ftp/python/3.13.0/Python-3.13.0.tar.xz) · [Манифест файлов и SHA-256](../../../benchmarks/free-generation/assets.json) · [Общие данные](../../../../drafter-pruning/provenance/local-assets.json)

```sh
python "$code/prepare.py"
```

**Повторить измерение.** В этом запуске использовались те же сборка llama.cpp и неизменённые русские и английские драфтеры, что в [предыдущем пилоте](../reproduce.md). Нужен также исходный [драфтер Gazeta](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/drafter-pruning/reproduce.md). Для работы с архивным снимком ORX распакуйте [исполняемый код](../../../benchmarks/free-generation/orx-runner.tar.gz) в новый каталог. Запишите абсолютный путь к корню исследовательского репозитория в `workspace.txt`. Команда `ORX_RUN_ID=free-generation-repeat python3 run.py` использует Python по пути `tmp/drafter-platform-mlx-env/bin/python` относительно этого корня и пишет результаты в новый `tmp/open-generation-runs/free-generation-repeat`. Заданный в снимке манифест сверяет SHA-256 весов и бинарников. При независимой пересборке сохраните собственные хеши бинарников в копии pilot-build.json в каталоге снимка. [Команда и ревизия измеренного запуска](../../../benchmarks/free-generation/runs.json) · [Параметры, порядок и критерии](protocol.md)
