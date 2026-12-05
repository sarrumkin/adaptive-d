# Исследование по датам

<a id="d20261203"></a>
## 2026-12-03 · Выбор и переключение словаря DSpark

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 13:45:43 | Russian conversation vocabulary versus Gazeta on new summaries | done · 48/48 | `26c5447e06` | `d3e5680b-bd2c-411d-935f-b3560b66a366` · [лог](drafter-pruning/transfer-audit/language/timing/data/run.log) · [результаты](drafter-pruning/transfer-audit/language/timing/results.md) |
| 14:23:05 | Resident DSpark vocabulary routing on bilingual translation and reading | done · 264/264 | `401afce628` | `03088d92-a878-456c-9ee3-ffdb04bd5591` · [лог](adaptive-dspark/benchmarks/data/run.log) · [результаты](adaptive-dspark/docs/benchmarks/results.md) |
| 19:51:08 | Russian and Python vocabulary pruning on free generation | done · 294/294 | `4afd1a97ba` | `7a6a093c-53cb-4036-955e-dd03ae897951` · [лог](adaptive-dspark/benchmarks/free-generation/data/run.log) · [результаты](adaptive-dspark/docs/benchmarks/free-generation/results.md) |
| 21:08:43 | Adaptive stock, Russian and Python heads on open requests | done · 216/216 | `1aaee95401` | `fd15aafa-9a8b-42d1-bd8b-0c542f20cd77` · [лог](adaptive-dspark/benchmarks/adaptive-generation/data/run.log) · [результаты](adaptive-dspark/docs/benchmarks/adaptive-generation/results.md) |

<a id="d20261204"></a>
## 2026-12-04 · Перенос многоязычного роутера DSpark

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 00:15:38 | Calibrate multilingual open-set DSpark routers | done · 180/180 | `ccf0d75f96` | `10685a93-184b-4186-b93c-4610a79f7580` · [лог](adaptive-dspark/benchmarks/multidomain/calibration/run.log) · [результаты](adaptive-dspark/docs/benchmarks/multidomain/calibration/results.md) |
| 00:24:38 | Пять бенчмарков и сравнение шести классификаторов | done · 800/800 | `3e55aebb22` | `7217f764-8c07-416f-ada1-f8f23e8608b5` · [лог](adaptive-dspark/benchmarks/multidomain/data/run.log) · [результаты](adaptive-dspark/docs/benchmarks/multidomain/results.md) |
| 00:51:05 | Новые задачи и обработка цитат | done · 216/216 | `5181889734` | `8ed86763-145a-45a2-9284-80107b2b86d7` · [лог](adaptive-dspark/benchmarks/multidomain/confirmation/run.log) · [результаты](adaptive-dspark/docs/benchmarks/multidomain/confirmation/results.md) |
| 00:57:55 | Новые задачи и неизвестные языки результата | done · 252/252 | `dfd987a83d` | `8e611dba-6078-4f53-8d4e-d835ca6a2049` · [лог](adaptive-dspark/benchmarks/multidomain/open-set/run.log) · [результаты](adaptive-dspark/docs/benchmarks/multidomain/open-set/results.md) |

<a id="d20261205"></a>
## 2026-12-05 · Классификаторы задач для адаптивного DSpark

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 23:11:58 | Переносимые правила | done · 96/96 | `696c20a131` | `65b72813-e8f2-4893-bf9a-155f53c6e4d3` · [лог](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/benchmarks/task-intent/data/rules.log) · [результаты](adaptive-dspark/benchmarks/task-intent/results.md) |
| 23:14:11 | S1 mmBERT | done · 96/96 | `a161a06853` | `94b4a93d-f9ec-42e1-9a48-0d6d8225997b` · [лог](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/benchmarks/task-intent/data/s1.log) · [результаты](adaptive-dspark/benchmarks/task-intent/results.md) |
| 23:14:45 | MiniLM XNLI | done · 96/96 | `f1274a6327` | `14af94b4-7797-4db4-b759-1cf0383153dc` · [лог](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/benchmarks/task-intent/data/nli.log) · [результаты](adaptive-dspark/benchmarks/task-intent/results.md) |
| 23:37:44 | Запас скорости голов DSpark на BigCodeBench Hard и PolyMath | завершён · 480/480 · +0,121% | `6f9ca24c44` | `c71d9c8f-45ae-4387-9518-1a1a14e0c3d5` · [результат](adaptive-dspark/docs/benchmarks/intent-routing/results.md) · [манифест](adaptive-dspark/benchmarks/intent-routing/headroom/runs.json) |
| 23:48:04 | Переносимые правила для пяти действий | завершён · 324/324 · p95 0,03 мс | `23b0114e90` | `8368bbc5-ae8e-42f0-8513-4a479bfc5beb` · [манифест](adaptive-dspark/benchmarks/intent-routing/actions/runs.json) |

<a id="d20261206"></a>
## 2026-12-06 · Качество ответов Adaptive-DSpark и классификация действий

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 00:08:48 | Официальные оценщики BigCodeBench Hard и PolyMath | сбой сборки psutil · 0 оценок | `35aed0b9ca` | `ae1cae51-258d-4efd-94fb-ea16c54bd20f` · [манифест](adaptive-dspark/benchmarks/intent-routing/headroom/quality/runs.json) |
| 00:26:37 | Замороженный MiniLM и линейный классификатор пяти действий | завершён · 324/324 · p95 22,62 мс | `b51120103f` | `851e262e-cc7f-4a85-b883-e6c8f234b56b` · [манифест](adaptive-dspark/benchmarks/intent-routing/actions/runs.json) |
| 00:26:39 | SetFit MiniLM для пяти действий | завершён · 324/324 · p95 22,18 мс | `56e4f7b1f2` | `bed10a2c-96db-4162-9a33-91dfbf1f263d` · [манифест](adaptive-dspark/benchmarks/intent-routing/actions/runs.json) |
| 00:26:39 | Прежние правила трёх действий на новой панели | завершён · 324/324 · p95 0,06 мс | `d7812e003d` | `cb3ff9c3-85bb-4356-a14a-ccc31e1a3436` · [манифест](adaptive-dspark/benchmarks/intent-routing/actions/runs.json) |
| 00:26:40 | S1 mmBERT на новой панели действий | завершён · 324/324 · p95 46,60 мс | `545f743543` | `20ba69dd-a546-44fa-abc1-fd1c10614d12` · [манифест](adaptive-dspark/benchmarks/intent-routing/actions/runs.json) |
| 00:26:40 | MiniLM XNLI на новой панели действий | завершён · 324/324 · p95 67,03 мс | `345cd34bfb` | `8c43ba8f-5512-4f22-8cfd-6493e23404e4` · [манифест](adaptive-dspark/benchmarks/intent-routing/actions/runs.json) |
| 01:42:20 | Оценщики BigCodeBench и PolyMath, сборка psutil для ARM64 | завершён · 48 эталонов, 480 оценённых генераций | `956176f4c7` | `ae2d677d-7365-43a2-996c-f392858d7a40` · [манифест](adaptive-dspark/benchmarks/intent-routing/headroom/quality/runs.json) |
