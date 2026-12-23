# Проверка результата K4

[Манифест ORX](runs.json) · [Зафиксированный выбор](decision.json) · [Агрегаты](summary.json) · [Методика](methods.md)

## Пересчёт из Git

Нужны Python 3.11+ и NumPy. Команды запускаются из корня исследовательского репозитория. В опыте использованы Python 3.12.7 и NumPy 2.5.4. Скрытые состояния всех раундов для обычной проверки не требуются.

```sh
study=experiments/adaptive-dspark/benchmarks/block-head-routing/learned-policy
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m unittest discover -s "$study/src" -p test_invariants.py
python3 "$study/src/reproduce.py"
```

[Пересчёт](src/reproduce.py) сверяет входные очереди с [манифестом](queues.json), хеши логов и снимков ORX, время фиксации модели и неизменность методики. Он проверяет режимы, число выданных ID, причины остановки, серверные времена и длины принятых префиксов из нативных логов. Затем заново строит границы принятия по top-16 и проверенным ID, сравнивает разметку с пересечением реальных траекторий и восстанавливает выбор эпохи, цены и модели по калибровке. На каждом проверочном раунде пересчитывает действия по сохранённым выходам предиктора, применяет зафиксированное правило выбора и заново считает отношения и интервалы.

Для независимой проверки весов сохранён исходный вектор с одной детерминированной опоры в каждом непустом блоке каждой панели. Берётся середина последовательности пригодных опор. Сравниваются логиты всех моделей и выбранные словари. Для победителя дополнительно пересчитываются признаки из входных и уже подтверждённых ID напрямую через [Router](src/router.py).

Для проверки всех сохранённых векторов на исходной машине добавьте `--full`. Этот режим проверяет порядок позиций и связи между предложениями в каждом раунде, пересобирает токенные признаки всех разбиений и пересчитывает все логиты калибровки и проверки из весов и полных состояний моделей. Полные файлы остаются в локальном кэше. [Манифест трасс](data/traces.json) содержит пути относительно корня репозитория, имена запусков, размеры и SHA-256. Для исходных 256 обучающих ответов используется [архив пилота](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/dynaspec/data/teacher/trace-parts.json).

## Проверка содержания ответов

[Проверка](src/check_outputs.py) использует записи штатного DSpark из [запуска held](data/orx/held/run.log#L112). Повторной генерации и подбора модели нет. Из корня репозитория можно сверить контрольные суммы записей с [манифестом трасс](data/traces.json) и повторить подсчёт по [сохранённым эталонам](task-audit.json) с Python 3.11+.

```sh
study=experiments/adaptive-dspark/benchmarks/block-head-routing/learned-policy
python3 "$study/src/check_outputs.py" | diff -u "$study/task-audit.json" -
```

Для независимой сверки нужны файлы MGSM (Google Research, ru, es, ja) и XQuAD (Google DeepMind, ru, de) по путям `local` из [источников панели](../../multidomain/sources.json), пакет `tokenizers` и [тот же токенизатор](src/features.py#L76), что у сборщика. Второй режим проверяет SHA-256 исходных файлов, сверяет тексты вопросов и контексты с данными корпусов и заново извлекает эталоны по ID. Кроме того, он декодирует все 408 пар входных и выходных последовательностей и сверяет их с текстами и шаблонами двух форматов.

```sh
python3 "$study/src/check_outputs.py" --sources | diff -u "$study/task-audit.json" -
```

Обе команды должны дать пустую разницу. В `results` поле `matches` перечисляет ID с совпадениями по [правилам проверки](results.md#что-попало-в-замер-на-заданиях-public). У FLORES оно равно `null`, поскольку для перевода совпадения не считали.

## Что передать обученной модели

```python
from router import Router

router = Router()
router.begin(rendered_prompt_ids)
decision = router.decide(verified_output_ids, lfm=last_lfm_tap, shared=dspark_states)
head = decision["head"]
```

Для этого примера в путь импорта добавляется каталог `src` данного эксперимента. Аргументы — тензоры конкретного генератора. `rendered_prompt_ids` содержит полный токенизированный запрос с шаблоном, `verified_output_ids` — уже сгенерированный ответ до опоры включительно. `last_lfm_tap` имеет форму [2048] и относится к позиции p−1 перед известным токеном p. `dspark_states` имеет форму [3, 2048] и содержит первые три общих состояния после нормализации, до проекций в словарь. Ненужные выбранной модели аргументы можно пропустить. `router.before_dspark` показывает, можно ли завершить решение до запуска общих слоёв. Обёртка возвращает имя словаря, K = 4 и оценки числа выданных ID. В эти оценки входит коррекция или бонус. Время Python-обёртки в офлайн-оценку не включено.

Для работы с готовыми ID достаточно [таблицы признаков](data/labels/lexicon.npz), [весов](data/models/), `decision.json` и модулей Python. Таблица хранит ранги, покрытия, классы символов, последовательности обратных кавычек, веса признака уверенности и проекцию W1 на этот признак. Входные ID должны относиться к тому же токенизатору. Менять длину предложений функция не умеет.

### Пример на сохранённом состоянии

В этом примере заранее известны только подтверждённый префикс и состояния сети. Для сверки после вызова роутера загружается сохранённое действие.

```sh
PYTHONPATH="$study/src" python3 - <<'PY'
import numpy as np
from controls import HEADS, load
from router import HERE, Router
from samples import Sample

data = HERE / "data"
sample = Sample(data / "labels", "test")
with np.load(data / "labels/test-hidden.npz") as f:
    i, h = f["indices"][0], f["hidden"][0]
row = load(data / "teacher/test.jsonl.gz")[sample.group[i]]
router = Router()
router.begin(row["rendered_ids"])
anchor = sample.data["position"][i]
answer = router.decide(row["tokens"][:anchor+1], lfm=h[0], shared=h[1:])
with np.load(data / "predictions" / router.name / "test.npz") as f:
    assert answer["head"] == HEADS[f["choice"][i]]
print(row["id"], anchor, answer)
PY
```

## Данные и повторный запуск

- [Серверные контрольные ответы](data/calibration/responses.jsonl.gz) содержат входные и выходные ID, `native_stop`, `predicted_ms`, число раундов, список принятых и предложенных ID по длинам и полное время запроса. [Логи и прогревы](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/calibration/native.tar.gz) разделены по блоку, месту в порядке запуска и режиму.
- [Записи учителя](data/teacher/) связывают ответы с диапазонами записей DYTRACE1. В [разметке](data/labels/) поле `group` указывает на запрос в соседнем JSON, `position` задаёт индекс опоры в выходе с нуля, `offset` указывает на первую из четырёх записей трассы. `y` хранит нижнюю и верхнюю границы A для пяти голов. Порядок задаёт [схема](data/labels/schema.json).
- В каждом [каталоге модели](data/models/) сохранены веса, параметры, оценки на калибровке и калибровочные предсказания. [Проверочные предсказания](data/predictions/) разделены по моделям и форматам. Ключ `logits` относится к обученному предиктору. Он не содержит выходных логитов LFM или DSpark.
- [Снимки ORX](data/orx/) содержат использованный исходный код и `stage.json` каждого запуска. Для переноса на другую машину восстановите пути из [описания стенда](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/dynaspec/engine/README.md), [данных для словарей](https://github.com/sarrumkin/universal-speculative-decoding/tree/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/dynaspec/data/prepare) и [очередей](panel.py). Полные контрольные суммы исполняемых файлов берутся из соответствующих записей `runs.json`. Обновлённые сборки требуют отдельных замеров.
- Рабочий каталог для ORX задаётся через `workspace.txt` в снимке. Точка входа на всех узлах — `python3 run.py`. Она использует окружение `tmp/drafter-platform-mlx-env`, один поток численных библиотек и каталог `tmp/vocab-k4/<run_id>`. Для сбора нужны два варианта сборки llama.cpp, привязанные GGUF и токенизатор. Для обучения новых сетей нужен MLX с Metal. Повторный запуск в новом проекте ORX требует подставить ID вновь полученных зависимостей в конфигурации дочерних узлов. Повторный сбор с первого запроса выполняется без поля `resume`. Новые тайминги могут поменять выбор.
- [Сборщик](src/collect.py) читает локальные метаданные ORX в режиме только для чтения. Параметр `--add NAME RUN_ID` фиксирует завершённый узел. Для незавершившегося дополнительно указывается `--unanswered NAME`. После фиксации всех узлов `--capture` переносит компактные доказательства из локального кэша в каталог исследования.
