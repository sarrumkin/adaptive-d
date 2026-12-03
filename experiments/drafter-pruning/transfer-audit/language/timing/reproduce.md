# Воспроизведение парного замера

Из корня репозитория подготовьте файлы [Gazeta, Tatoeba, двух исходных Q8 GGUF и токенизатор](../../../provenance/local-assets.json) и [сборку llama.cpp](../../../model/method.md). Для большого GGUF русского контроля в репозитории сохранены ранжированные ID и [побайтовая проверка экспорта](export.json). Входы и порядок для 12 статей зафиксированы до начала генерации. Python 3.12.7, NumPy 2.5.4 и tokenizers 0.23.3.

```sh
study=experiments/drafter-pruning
audit="$study/transfer-audit/language"
timing="$audit/timing"
python "$audit/check_language.py" "$study/local-assets/Tatoeba/en-ru.txt.zip" --ru-ids /tmp/tatoeba-ru-ids.json > /tmp/coverage.json
cmp /tmp/tatoeba-ru-ids.json "$audit/tatoeba-ru-ids.json"
cmp /tmp/coverage.json "$audit/coverage.json"
python "$study/model/shortlist.py" --ids "$audit/tatoeba-ru-ids.json" \
  --target "$study/local-assets/models/LFM2.5-2.6B-Q8_0.gguf" \
  --draft "$study/local-assets/models/LFM2.5-2.6B-DSpark-Q8_0.gguf" \
  --output-dir "$study/weights/tatoeba-ru"
python "$timing/freeze.py" > /tmp/gazeta-language-inputs.json
cmp /tmp/gazeta-language-inputs.json "$timing/inputs.json"
python "$timing/analyze.py" > /tmp/gazeta-language-summary.json
cmp /tmp/gazeta-language-summary.json "$timing/summary.json"
```

Команда ниже делает новые 48 генераций на исходном стенде. Укажите новый каталог для результатов. При запуске проверяются SHA-256 всех четырёх GGUF и бинарника. Загрузки, прогревы и проверка контрольных сумм происходят вне измеряемого запроса. Для обработки нового результата передайте путь к его `rows.jsonl` последним аргументом `analyze.py`. [Ревизия, команда и журнал измеренного запуска ORX](runs.json)

```sh
python "$timing/benchmark.py" "$study" "$timing/inputs.json" /tmp/gazeta-language-rerun
python "$timing/analyze.py" /tmp/gazeta-language-rerun/rows.jsonl
```
