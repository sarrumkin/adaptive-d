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

<a id="d20261220"></a>
## 2026-12-20 · Обучаемый выбор словаря LFM K4, пилот и сбор опор

[Методика](adaptive-dspark/benchmarks/block-head-routing/learned-policy/methods.md) · [Манифест](adaptive-dspark/benchmarks/block-head-routing/learned-policy/runs.json) · [Результаты](adaptive-dspark/benchmarks/block-head-routing/learned-policy/results.md)

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 22:15:40 | Проверка пилота и очередей LFM K4 | завершён · 906 запросов с учётом диагностики | `fb9564815c` | `a941c4ee-3ceb-47bd-ac6e-ccda6952effc` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/baseline/run.log) |
| 22:18:23 | Сбор опор K4 | потерян · сохранено 222 из 272 обучающих ответов | `052e40ef11` | `b410bed5-f999-46d4-9d56-6a8126b026a6` · [лог](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/teacher-interrupted/run.log) |
| 23:47:46 | Продолжение сбора опор K4 | завершён · 272 обучающих и 110 калибровочных ответов | `7f280ba43d` | `bc9d1fee-b56b-4df5-8257-0b5df6d50759` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/teacher/run.log) |

<a id="d20261221"></a>
## 2026-12-21 · Калибровка и проверка выбора словаря на каждом раунде DSpark K4

[Методика](adaptive-dspark/benchmarks/block-head-routing/learned-policy/methods.md) · [Манифест](adaptive-dspark/benchmarks/block-head-routing/learned-policy/runs.json) · [Результаты](adaptive-dspark/benchmarks/block-head-routing/learned-policy/results.md)

Проценты у отдельных моделей относятся к исходной калибровке public. У проверки на новых опорах приведены исходный и закрытый форматы. Все проценты рассчитаны к постоянной штатной голове по офлайн-метрике.

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 00:15:02 | Greedy AR и пять постоянных голов | завершён · 660 из 660, штатная 67,55 decode TPS на public | `fd01d03c3f` | `24762a2e-584b-47ee-ba55-d66ada33ad13` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/calibration/run.log) |
| 02:08:18 | Парный сбор с закрытым рассуждением | завершён · 272 обучающих и 78 калибровочных ответов | `9f85e532ee` | `3c66352d-c393-419c-a4d5-69884416acde` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/direct/run.log) |
| 03:36:51 | Метки и сверка альтернативных голов | завершён · 0 выходов за границы на 14 512 сравнениях | `29b9a23b56` | `1c9e80f6-814f-4297-bcc3-c6bfa8a9eabd` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/events/run.log) |
| 03:37:58 | Старый линейный контроль | завершён · −2,96% на калибровке | `793eb65bd8` | `aea681af-cfb4-4b18-996b-5d62ac11f034` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/pilot/run.log) |
| 03:38:35 | Признаки токенов | завершён · +7,60% | `6a575ce38f` | `9ce9482c-8a35-461f-ad63-d3700ebc440a` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/tokens/run.log) |
| 03:40:49 | Токены и состояние LFM | завершён · +8,10% | `b516d0ccec` | `e9e8d122-28fb-4d01-bafa-38299980cada` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/lfm/run.log) |
| 03:41:11 | Общие состояния DSpark | завершён · +8,48% | `a5cfbd1d24` | `64587f26-b8cb-4ea9-982f-855024304002` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/shared/run.log) |
| 03:41:37 | Признаки уверенности DSpark | завершён · +7,57% | `00e6f69564` | `95ceceff-366d-46b1-b1e6-52ef10370c2c` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/confidence/run.log) |
| 03:42:01 | Цепочка вероятностей принятия | завершён · +7,91% | `2bd260975c` | `45e8dfcd-e8b8-4e6f-8d7a-d76f3bf2e8f9` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/conditional/run.log) |
| 03:42:28 | Потери и исправления к штатной голове | завершён · +9,33% | `d324c611e7` | `f989eeed-5c3d-4cd4-8a59-2b80f67f7fa4` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/retention/run.log) |
| 03:43:13 | Обучение на двух форматах | завершён · +9,88% | `869f4a67d7` | `643ff82d-7569-4fd3-94be-2a375fc95007` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/augmented/run.log) |
| 03:43:58 | Линейный прогноз потерь и исправлений | завершён · +8,99% | `8205f783cc` | `7e27ea12-f4b9-4a88-bdeb-5e0d900b3573` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/linear/run.log) |
| 03:44:38 | Оба формата, только токены | завершён · +7,83% | `de8dbf6ef1` | `14a9187e-a408-4c12-999b-544a4d092ba4` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/lexical/run.log) |
| 03:45:10 | Оба формата, токены и LFM | завершён · +8,54% | `895f13f790` | `e30196c5-09de-4640-b66b-7ce260a786f7` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/early/run.log) |
| 03:45:52 | Фиксация модели и контролей до проверки | завершён · augmented, эпоха 4 | `631ad4ab40` | `fe715d04-0c81-46db-995c-97e009eaa3e6` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/freeze/run.log) |
| 03:46:10 | Новые опоры K4 в двух форматах | завершён · 252 и 156 ответов | `4b7d6c4ff9` | `e59695b7-511a-4e4b-8936-47b5d021d9be` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/held/run.log) |
| 04:44:29 | Проверка пяти словарей на новых опорах | завершён · +9,62% и +5,51% на public | `9f7075f85d` | `70c5dc78-5da7-4d1b-9fa9-eb8365b9139a` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/evaluation/run.log) |
| 04:48:15 | Аудит пропущенных ID и переходов к коду | завершён · 266 и 479 сокращений, шесть переходов к Python | `f829681511` | `80d894dc-f9b5-40c5-90b9-e29bd794f739` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-policy/data/orx/inspection/run.log) |

### Прогноз принятия при замороженных решениях

[Протокол](adaptive-dspark/benchmarks/block-head-routing/learned-depth/protocol.md) · [Манифест](adaptive-dspark/benchmarks/block-head-routing/learned-depth/runs.json) · [Результаты](adaptive-dspark/benchmarks/block-head-routing/learned-depth/results.md)

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 04:58:22 | Среднее принятие по выбранной голове | завершён · 2388 опор калибровки public | `68f2d0ebdd` | `e1965060-3ffe-4d99-8e1f-b7b98eefbe33` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-depth/data/orx/baseline/run.log) |
| 04:59:20 | Ранние и поздние признаки длины | завершён · пять регрессий на панель | `69270d5cbf` | `beb11334-a0a2-4edf-8c97-cab5a8e1e010` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-depth/data/orx/fit/run.log) |
| 05:00:55 | Длина принятия при неизменных головах | завершён · RMSE на public с 1,522 до 1,309 | `a7670f5784` | `4f43f2ef-e630-4de6-9b42-b42ac5360569` · [лог](adaptive-dspark/benchmarks/block-head-routing/learned-depth/data/orx/test/run.log) |

<a id="d20261223"></a>
## 2026-12-23 · Стартовый токен LFM и живой выбор словаря K4

[Протокол](adaptive-dspark/benchmarks/block-head-routing/live-policy/protocol.md) · [Манифест](adaptive-dspark/benchmarks/block-head-routing/live-policy/runs.json) · [Ответы и результаты](adaptive-dspark/benchmarks/block-head-routing/live-policy/results.md)

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 22:28:19 | Восемь заданий с BOS и без него, AR и штатный DSpark K4 | завершён · 32/32 генерации, точных ответов с BOS 5/8 против 0/8 без него | `0ed26b4a03` | `1271a242-26f9-450f-af96-56dd6ef0d034` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/inputs/run.log) |
| 23:19:16 | Эталонные предложения пяти словарей | завершён · 36 генераций, 593 цепочки | `daa6282741` | `00925ad2-c616-4feb-a157-2663ccfaec30` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/reference/run.log) |
| 23:27:05 | Сборка Metal b11201 и перенос весов | завершён · проверены 57 344 компактные строки | `6bacc98288` | `c60bd59c-ace6-4b9a-b29e-38ce35008525` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/build/run.log) |
| 23:32:16 | Переключения голов и сверка сети с NumPy | завершён · совпали 593/593 цепочки и 81/81 решение | `6bc171fac9` | `1370f72b-72ed-4f67-956d-910685c99f07` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/parity/run.log) |
| 23:35:59 | Живой пилот без дампа скрытых состояний | завершён · 30/30 генераций, 76,37 TPS у сети и 55,71 у резидентного FR32 | `7665ecfb0d` | `fb59dcdf-3b42-4f79-a253-b05a29717f7f` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/pilot/run.log) |
| 23:40:35 | Калибровка пяти словарей в двух реализациях, Public K4 | завершён · 1 440/1 440 ответов, выбран полный словарь в обоих вариантах | `ba95e337ed` | `1a2fd161-c685-4be7-b01f-2414b14da971` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/cal/run.log) |

<a id="d20261224"></a>
## 2026-12-24 · Обученный выбор словаря и стоимость переключения LFM K4

[Протокол](adaptive-dspark/benchmarks/block-head-routing/live-policy/protocol.md) · [Манифест](adaptive-dspark/benchmarks/block-head-routing/live-policy/runs.json) · [Ответы и результаты](adaptive-dspark/benchmarks/block-head-routing/live-policy/results.md)

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 06:36:07 | Отложенная проверка Public K4, обученный выбор словаря | завершён · 1 200/1 200 генераций, 73,59 против 71,31 TPS, 2/240 расхождений ID с AR | `ff59c8f545` | `8de687d0-dbbc-442f-a4f5-17f3321dc9ec` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/test/run.log) |
| 09:57:22 | Переход с возвратом при 15 и 47 запросах | две очереди второй группы затронуты сном Mac, сохранены 4 из 8 очередей, все из первой группы | `f56fb6f1f8` | `ac1221e4-0014-4939-93c6-d8cbb7341856` · [лог](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/switching-interrupted/run.log) |
| 11:04:40 | Стоимость возврата к штатному DSpark | проверено 8/8 очередей, включая 4 повторные, в обеих парах на 15 запросов переход проиграл, на 47 выиграл | `ed233d2dea` | `3fe578eb-15bc-4f74-bde7-00f099efc8f0` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/switching/run.log) |
| 11:24:50 | Диагностика выбора ID в LFM | на шестой пробе сработала проверка размера буфера выходных строк AR, 5/16 завершено, в итог не входят | `7bc52b82e6` | `0a16eed6-a94f-4963-91ac-6a1e065e8df7` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/margin-setup/run.log) |
| 11:35:07 | Воспроизведение двух расхождений ID с AR | 16/16 проб, выданы максимумы LFM в 14/14 случаях, повтор последнего блока на истории AR в обоих случаях сохранил лидера AR | `d8bff23f34` | `1b93b660-51c4-427d-a90e-c980e2c13e28` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/margin/run.log) |
| 11:44:37 | Фактические размеры K и L, откат LFM | 168/168 ответов, 412 совпавших раундов при пределе принятия два, сокращение входа LFM экономит около 8,5 мс | `c8cea57afb` | `9c137f75-62f0-47dc-b99e-ca05dc16d665` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/geometry/run.log) |
| 11:58:48 | Калибровка постоянной длины и отсечения llama.cpp | 432/432 ответов, штатный L3 61,35 TPS, роутер с L2 66,72, порог 0,25 дал 61,18 | `f6e2c2e324` | `90b19c32-2805-4edc-a9e6-67a80c9b3de5` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/fixed_l/run.log) |
| 14:51:06 | Динамический выбор длины проверки при K4 | отменён до загрузки моделей, 0/72 генераций, измерений нет | `28f9f5dd6a` | `5fcc8c7a-7430-47b3-8919-1d94cc6f6b62` · [лог](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/adaptive-l-unmeasured/run.log) |
| 18:57:58 | Два длинных объяснения с Python, выбор словаря раз на запрос или каждый раунд | [36/36 генераций](adaptive-dspark/benchmarks/block-head-routing/live-policy/long-mixed-results.md), 66,32 TPS каждый раунд против 55,63 один раз и 60,76 с полным словарём | `e1c81217ca` | `f429cc83-0fb3-48d4-ab0b-c693e2e1643a` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/long-mixed/run.log) |

<a id="d20261225"></a>
## 2026-12-25 · Выбор словаря и длины проверки в длинных ответах на русском

[Протокол](adaptive-dspark/benchmarks/block-head-routing/live-policy/russian-long-protocol.md) · [Манифест](adaptive-dspark/benchmarks/block-head-routing/live-policy/runs.json) · [Задания](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/russian-long.json)

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 16:02:36 | Восемь русских задач, выбор словаря и проверка одного–четырёх предложений при K4 | [64/64 генерации](adaptive-dspark/benchmarks/block-head-routing/live-policy/russian-long-results.md), 72,60 TPS против 71,13 при L2 и 57,15 у штатного DSpark | `b395dd3554` | `b6593d29-d56d-4b80-87c6-1a018c011b11` · [лог](adaptive-dspark/benchmarks/block-head-routing/live-policy/data/orx/russian-long/run.log#L670) |

<a id="d20261227"></a>
## 2026-12-27 · Выбор словаря DSpark и сравнение драфтеров на Qwen3-1.7B

[Протокол](qwen3-drafter-router/protocol.md) · [Манифест](qwen3-drafter-router/runs.json) · [Входы](qwen3-drafter-router/data/panel.tsv) · [Результаты](qwen3-drafter-router/results.md)

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 02:57:41 | AR и проверка трёх драфтеров K4 | 16/16, совпали все 12 ответов с драфтерами | `591e811141` | `f24d1c69-6661-4214-9f04-2aa4f6ccf58e` · [лог](qwen3-drafter-router/data/pilot/run.log) |
| 03:05:23 | Сокращённые проекции DSpark K4 и независимая проверка на CPU | 24/24, совпали 548 предложений полного словаря и 96 проверенных ID двух сокращённых | `6bb87622ea` | `6419ea53-ff45-4a4b-97e1-3e299cf5ab99` · [лог](qwen3-drafter-router/data/verify/run.log) |
| 03:07:57 | Разметка 240 запросов на общих префиксах DSpark K4 | 240/240, пригодны 9 836 из 10 015 раундов | `83244ce010` | `1b40dbe0-a2f0-4051-81bb-50ebcc5bd3c2` · [лог](qwen3-drafter-router/data/train/run.log) |
| 03:14:50 | Калибровка 26 режимов Qwen3-1.7B | 1 560/1 560, выбраны словарь 32 768, DSpark K3, DFlash2 K4 и EAGLE-3 K1 | `ffabb2a04f` | `fc67ee34-a501-4f5e-96be-af585835ee95` · [лог](qwen3-drafter-router/data/cal/run.log) |
| 04:08:06 | Обучение сети и сверка C++ с NumPy | 8/8, воспроизведены все 150 решений и 4 ответа AR | `e2979232df` | `2f4aff0c-8a2f-4207-a943-2685b6ec28da` · [лог](qwen3-drafter-router/data/validation/run.log) |
| 04:39:53 | Qwen3-1.7B, 120 отложенных запросов в двух проходах | 1 440/1 440, роутер 90,07 TPS, словарь 32 768 дал 89,63. Совпало 1 200/1 200 пар с AR | `abafb0885d` | `aac5e217-ed0e-4a40-99fc-e782e04a3e64` · [лог](qwen3-drafter-router/data/test/run.log) |
| 05:13:23 | Диагностика первого расхождения, проверка формата | 0/6, число строк вероятностей не совпало с числом ID | `6b44efb525` | `d33d1fc9-3e5a-4480-9047-960d3895ea09` · [лог](qwen3-drafter-router/data/probe-setup/run.log) |
| 05:14:26 | Проверка двух наиболее вероятных токенов Qwen3 | 6/6, на одном калибровочном примере смена первых двух ID воспроизвела 4/4 расхождения | `e050327e8a` | `784080f0-b470-4885-8333-8314fca42e0e` · [лог](qwen3-drafter-router/data/probe/run.log) |
| 05:21:01 | Qwen3-1.7B, ещё 300 запросов, шесть групп статей | 3 600/3 600, роутер 88,67 TPS, словарь 32 768 дал 88,35. С AR совпали 2 980/3 000 пар, все остановки одинаковы | `d8ed2febc8` | `63091b4a-57f4-41e5-9170-436e0b2a7413` · [лог](qwen3-drafter-router/data/replication/run.log) |
| 06:59:12 | Qwen3 без драфтера, влияние группировки токенов | 18/18 повторных ответов, 30 векторов логитов. На одной цели воспроизведены три расхождения из трёх | `b64ffd5ea2` | `e54705b9-96c1-4bae-8c8f-e037e242cebc` · [лог](qwen3-drafter-router/data/probe-extended/run.log) |
| 10:23:54 | Qwen3, размещение штатных DSpark и EAGLE-3 на Metal | 12/12 совпадений с калибровкой. На GPU загружены 29/29, 5/5 и 2/2 слоя соответственно. [Разбор замедления](qwen3-drafter-router/diagnosis/results.md) | `4ca59fe440` | `4818d075-3ea8-4311-a898-d116c518a2a9` · [лог](qwen3-drafter-router/data/placement/run.log) |

<a id="retention20261228"></a>
## 2026-12-28 · Влияние состава словаря на Qwen3-1.7B

[Протокол](qwen3-retention/protocol.md) · [Результаты](qwen3-retention/results.md) · [Манифест](qwen3-retention/runs.json)

| МСК | Эксперимент ORX | Статус | Ревизия | Run ID и вывод |
|---|---|---|---|---|
| 21:12:05 | Проверка пяти голов и признаков | 50/50. Совпало 153/153 раундов Full и 192/192 компактных ID | `e84326a289` | [8fbae9f7-57f7-4151-ab5f-990f6b763b77](qwen3-retention/data/verify/run.log) |
| 21:16:41 | Пять черновиков на одном префиксе | 300/300. Train 9 839 и calibration 2 303 пригодных раунда | `c204f6fba6` | [517fde43-f7e3-447d-a677-69f768e7d3e2](qwen3-retention/data/teacher/run.log) |
| 21:26:56 | Калибровка 31 режима | 1 860/1 860. Fixed FR32 88,29 TPS, Python 76,32 среди 8K, n-gram 91,78 | `4cccd4e1fc` | [728f9f54-a160-4ffb-86f5-960fd6c70b44](qwen3-retention/data/calibrate/run.log) |
| 22:14:04 | Обучение и проверка пяти режимов | 305/305. Round 92,68 TPS, FR32 88,44, Once 85,43. Эпоха 8 | `277e9f3c81` | [b4ec47e4-91e9-444e-91e5-63632da54220](qwen3-retention/data/train/run.log) |
| 22:24:18 | Независимый тест 14 режимов | 3 360/3 360. Round 90,53 TPS, FR32 86,33. Прирост 4,86%, 12/12 блоков. n-gram 94,17 | `e020b9845f` | [9c83715b-40d9-49d7-bcac-b944c5fc5d59](qwen3-retention/data/test/run.log) |
| 23:45:46 | Переходы между текстом и Python | 168/168. Round 111,86 TPS, Once 94,98, FR32 107,50. К Once +17,77%, 12/12 блоков | `765fc6c528` | [8dc6a9d7-920f-4ba7-8bd0-a8c599cb3430](qwen3-retention/data/mixed/run.log) |
