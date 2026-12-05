# Как повторить сравнение

Нужны целевая LFM, штатный драфтер Q8, русский и Python-GGUF предыдущего [живого эксперимента](../adaptive-generation/reproduce.md). Исходная ревизия llama.cpp b11201 и обе базовые модификации плюс патч для штатной и короткой головы описаны там же. Для нового исследования добавляется третий слот.

Из корня репозитория подготовьте файлы авторских выпусков по [манифесту](../../../benchmarks/multidomain/sources.json). Команда сохраняет недостающие файлы и проверяет каждый SHA-256. Затем соберите головы и двоичный файл, используя тот же Python 3.12 с NumPy, tokenizers и PyArrow, что и в предыдущих исследованиях.

```sh
study=experiments/adaptive-dspark/benchmarks/multidomain
code=experiments/adaptive-dspark/src/multidomain
docs=experiments/adaptive-dspark/docs/benchmarks/multidomain
python - "$study/sources.json" <<'PY'
from pathlib import Path
import hashlib, json, subprocess, sys
for file in json.loads(Path(sys.argv[1]).read_bytes()).values():
    p = Path(file["local"])
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        subprocess.run(["curl", "-fLsS", "--retry", "2", "-o", str(p), file["url"]], check=True)
    with p.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == file["sha256"]
PY
python "$code/prepare_heads.py" | diff - "$study/heads.json"
python "$code/prepare_panel.py" | diff - "$study/panel.json"
cp -R tmp/adaptive-free-src tmp/multidomain-src
patch -d tmp/multidomain-src -p1 < "$code/spanish-slot.patch"
cmake -S tmp/multidomain-src -B tmp/multidomain-build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_ACCELERATE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_NUMBER=11201 -DLLAMA_BUILD_COMMIT=2145525a4081d66ff1a87cf43ef809f95a85ac0c
cmake --build tmp/multidomain-build --target llama-server -j6
```

Контрольные суммы стенда зафиксированы в [engine.json](../../../benchmarks/multidomain/engine.json). При независимой сборке сохраните новые пины в копии измерительного снимка. В [реестре запусков](../../../benchmarks/multidomain/runs.json) каждому этапу соответствует архив его кода. Для повтора распакуйте архив в пустой каталог, укажите в `workspace.txt` абсолютный путь к корню исследовательского репозитория и запустите `ORX_RUN_ID=новое-имя python3 run.py` из распакованного каталога. Измерения пишутся в `tmp/multidomain-runs/новое-имя`. Один идентификатор соответствует одному проходу.

```sh
python "$code/score_selection.py" | diff - "$study/selection.json"
python "$code/analyze.py" cal | diff - "$study/calibration/summary.json"
python "$code/analyze.py" | diff - "$study/summary.json"
python "$code/audit_inputs.py" | diff - "$study/data/input-audit.json"
python "$code/grade.py" | diff - "$study/data/quality.json"
```

Таймер полной очереди начинается после проверки контрольных сумм входов, сборки и весов. Он включает создание классификатора, запуск процесса, прогрев, первое чтение весов специалиста в нативном движке, все запросы, возврат к штатной голове и завершение процесса. В клиенте при запуске дополнительно сверяются SHA-256 файлов трёх специалистов. Эта проверка доступности и целостности находится вне измеренного времени очереди.

Проверки программ используют зафиксированные тесты авторов, Python и Node в отдельных ограниченных процессах macOS. При наличии цельного Markdown-блока извлекается код, а при продолжении тела функции добавляется исходная сигнатура. После обрыва по лимиту программа не дописывается. Эти диагностические оценки зависят от чат-шаблона и лимита. Для переводов считается корпусный символьный chrF2 по 1–6-граммам без пробелов; для XQuAD — нормализованное точное совпадение, для MGSM — совпадение последнего числа с эталоном.

Варианты guarded и quoted используют Apple Natural Language из системной macOS 26.5.2. Перед их запуском соберите маленький мост к языковому детектору. Внешний ORX-прогон проверяет также хеш этого dylib, в локальной пересборке измените соответствующий пин в копии config.json. Сетевой запрос при классификации не требуется.

```sh
clang -O2 -fobjc-arc -dynamiclib -framework Foundation -framework NaturalLanguage \
  "$code/langid.m" -o tmp/multidomain-input/langid.dylib
python "$code/release.py" | diff - "$study/release.json"
python "$code/prepare_panel.py" confirmation | diff - "$study/confirmation/panel.json"
python "$code/analyze.py" confirmation | diff - "$study/confirmation/summary.json"
python "$code/grade.py" confirmation | diff - "$study/confirmation/quality.json"
python "$code/format_results.py" | diff - "$docs/results.md"
python "$code/format_results.py" confirmation | diff - "$docs/confirmation/results.md"
python "$code/prepare_panel.py" open-set | diff - "$study/open-set/panel.json"
python "$code/analyze.py" open-set | diff - "$study/open-set/summary.json"
python "$code/grade.py" open-set | diff - "$study/open-set/quality.json"
python "$code/deployment.py" | diff - "$study/deployment.json"
python "$code/format_results.py" open-set | diff - "$docs/open-set/results.md"
```
