# Воспроизведение

1. Подготовьте [LFM и штатный DSpark Q8](../../../../drafter-pruning/provenance/local-assets.json), [GGUF Gazeta](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/drafter-pruning/reproduce.md) и [GGUF по исходникам Python](../free-generation/reproduce.md). Скрипт подготовки проверит контрольную сумму каждого специалиста и извлечёт только W2, выходную проекцию и таблицу ID. Сами специалисты для обслуживания представлены двумя дополнительными файлами по 20 086 784 байт. Штатный DSpark и целевая LFM загружаются полностью.
2. Возьмите исходники b11201 и примените оба патча из [инструкции предыдущего исследования](../reproduce.md). В эту версию добавьте [патч переключения](../../../src/adaptive-generation/adaptive-heads.patch). На локальном стенде файлы предыдущего исследования сохраняются отдельно. Новую сборку можно выполнить следующими командами из корня репозитория.

```sh
study=experiments/adaptive-dspark/benchmarks/adaptive-generation
code=experiments/adaptive-dspark/src/adaptive-generation
cp -R tmp/resident-head-src tmp/adaptive-free-src
patch -d tmp/adaptive-free-src -p1 < "$code/adaptive-heads.patch"
cmake -S tmp/adaptive-free-src -B tmp/adaptive-free-build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_ACCELERATE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_NUMBER=11201 -DLLAMA_BUILD_COMMIT=2145525a4081d66ff1a87cf43ef809f95a85ac0c
cmake --build tmp/adaptive-free-build --target llama-server -j6
python "$code/prepare_heads.py" | diff - "$study/heads.json"
python "$code/prepare_panel.py" | diff - "$study/inputs.json"
```

3. Запустите [обычный клиент](README.md#запуск). Он поддерживает одиночный слот, запросы без кэша предыдущего промпта и одну голову на весь ответ. Состояние между запросами — резидентные веса и выбранная голова. При интеграции с другим клиентом функция `choose_head(prompt)` работает с текстом до разметки чата. Числовой ID передаётся вместе с запросом в `draft_vocab`. Параметр доступен в локальной сборке через `DSPARK_ADAPTIVE_DIR`, при отсутствии ID сервер использует штатный словарь. Метод не требует дообучения. Такие формы, как запросы на разных языках внутри цитат, могут ошибочно распознаваться простыми правилами.
4. Для точного повтора извлеките [снимок измеренной программы](../../../benchmarks/adaptive-generation/orx-runner.tar.gz) в отдельный каталог. Запишите абсолютный путь к корню исследовательского репозитория в его `workspace.txt`. Команда `ORX_RUN_ID=adaptive-free-repeat python3 run.py` сохраняет новые измерения в `tmp/adaptive-free-runs/adaptive-free-repeat`. Окружение использует Python по пути `tmp/drafter-platform-mlx-env/bin/python`. В [пинах стенда](../../../benchmarks/adaptive-generation/engine.json) сохранены контрольные суммы модели, панели и двоичных файлов. Для самостоятельно собранной версии запишите её хеши в копию манифеста снимка.
5. Пересчитайте результат из сохранённых данных с NumPy 2.5.4 в Python 3.12. Проверка сверяет все таймеры, принятые и предложенные токены, смены голов и режимы с нативными логами. Для Python используются пять скрытых примеров на функцию из панели.

```sh
python "$code/analyze.py" | diff - "$study/summary.json"
python "$code/analyze.py" grade | diff - "$study/data/quality.json"
```

Демонстрационный клиент использует один слот и контекст в 2 048 токенов. Он передаёт серверу шаблон диалога LFM напрямую. Вход — обычный текст одного пользователя. Каждая строка стандартного ввода начинает независимый запрос.
