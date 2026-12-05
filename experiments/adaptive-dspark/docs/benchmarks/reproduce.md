# Данные и воспроизведение

[Протокол](protocol.md) · [Зафиксированные входы](../../benchmarks/inputs.json) · [Исходники наборов, контрольные суммы данных и голов](../../benchmarks/assets.json) · [Версия llama.cpp, патчи и библиотеки Metal](../../benchmarks/build.json)

**Корпуса.** FLORES-200 (NLLB Team, CC BY-SA 4.0) предоставляет параллельные переводы двух соседних предложений, URL, тематику и официальное разделение dev/devtest. У каждого вопроса XQuAD (Artetxe, Ruder, Yogatama) совпадает ID в английской и русской версиях, а эталонная фраза находится в соответствующем контексте. В файле входов сохранены выбранные тексты, эталоны, URL или ID, исходные номера строк FLORES и токены промптов. Английская и русская версии каждого примера попали в один блок. [FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) · [XQuAD](https://github.com/google-deepmind/xquad) · [Реплики OPUS Tatoeba](../../../drafter-pruning/transfer-audit/language/README.md)

**Пересчёт.** Из корня репозитория в Python 3.12 с NumPy 2.5.4 и sacrebleu 2.5.1:

```sh
study=experiments/adaptive-dspark/benchmarks
code=experiments/adaptive-dspark/src
python "$code/analyze.py" > /tmp/resident-head-summary.json
cmp /tmp/resident-head-summary.json "$study/summary.json"
```

**Сборка весов и рантайма.** Проверенный стенд — Apple M1 Pro, Metal, macOS 26.5.2, Apple clang 21. Для подготовки требуются NumPy 2.5.4 и tokenizers 0.23.3. Скачайте три источника из assets.json в `tmp/resident-head-input/`. Разместите исходные GGUF, токенизатор и архив Tatoeba по [манифесту](../../../drafter-pruning/provenance/local-assets.json). Скрипт проверяет контрольные суммы корпусов FLORES и XQuAD, использует исходное разбиение Tatoeba, подтверждает совпадение русских ID с ранее измеренным драфтером, проверяет байты обеих проекций при экспорте и сохраняет три GGUF и три компактных набора строк в `tmp/resident-head-input/heads`. Для базового контроля Gazeta используется [ранее проверенный GGUF](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/drafter-pruning/reproduce.md).

```sh
python "$code/prepare.py"
src=tmp/resident-head-src
build=tmp/resident-head-build
git clone --branch b11201 --depth 1 https://github.com/ggml-org/llama.cpp.git "$src"
git -C "$src" rev-parse HEAD
patch -d "$src" -p1 < experiments/drafter-pruning/model/dflash-shortlist.patch
patch -d "$src" -p1 < "$code/resident-vocab.patch"
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_ACCELERATE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_NUMBER=11201 -DLLAMA_BUILD_COMMIT=2145525a4081d66ff1a87cf43ef809f95a85ac0c
cmake --build "$build" --target llama-server -j6
```

**Повтор замера.** [Снимок входной программы ORX](../../benchmarks/orx-runner.tar.gz) содержит команду, сетевой клиент, расписание, протокол и идентификаторы сборки на момент старта. В новом каталоге распакуйте архив и укажите абсолютный путь к корню исследовательского репозитория в `workspace.txt`. Команда `ORX_RUN_ID=local-repeat python3 run.py` запишет результаты в новый каталог `tmp/resident-head-runs/local-repeat`. Скрипт использует Python из `tmp/drafter-platform-mlx-env/bin/python`. Для другого локального пути можно вызвать функцию `run(root, source, out)` из `resident_benchmark.py` в обычном Python 3.12. Повтор по умолчанию требует совпадения хешей сборки. При независимой пересборке запишите собственные хеши в копию `pilot-build.json` рядом с раннером и сохраните их с результатами. [Реестр измеренного запуска](../../benchmarks/runs.json)

**Проверка ответов.** XQuAD exact match сравнивает последовательности слов и чисел без учёта регистра и пунктуации. Token F1 считает пересечение мультимножеств этих токенов. FLORES оценивается корпусным chrF++ по отдельности для каждого направления. Исчерпание лимита сохраняется в исходных данных. Скорость, совпадение с моделью AR и сходство с человеческим ответом доступны раздельно.

После экспорта команда `python "$code/verify_weights.py"` независимо сверяет все общие тензоры с исходным DSpark, а каждый компактный файл — с тремя тензорами соответствующего GGUF. Ранжированные списки ID четырёх вариантов хранятся в [head-ids.json.gz](../../benchmarks/data/head-ids.json.gz). [Побайтовая проверка](../../benchmarks/data/weights.json)
