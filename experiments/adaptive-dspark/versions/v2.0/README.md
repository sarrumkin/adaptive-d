# v2.0 · Learned Routing

[Все версии](../../README.md) · [v1.2](../v1.2/README.md) · [v2.1](../v2.1/README.md) · [Архитектура](../../docs/architecture.md) · [Обучение](../../docs/training.md)

**73,59 decode TPS против 71,31 (+3,20%, 95% ДИ от +1,59% до +4,74%).** На Public выбор словаря оказался быстрее постоянного полного словаря в том же движке в 11 из 12 блоков. Это основной живой замер роутера. Условие полного совпадения с greedy AR не выполнено.

## Что изменилось

Вместо правила по инструкции работает специализированная для LFM2.5-2.6B сеть `augmented`. Она получает подтверждённый префикс, состояние LFM и общие представления DSpark. До выходных проекций сеть прогнозирует принятие для пяти голов. Выбираем одну с учётом времени раунда. В пуле полный словарь (128 000 ID), FR32 (32 768), Gazeta, Python и Spanish (по 8 192). Во всех режимах DSpark строит четыре позиции. Верификатор LFM всегда использует полный словарь.

| Настройка | Решение о словаре | Длина проверки | Назначение |
|---|---|---|---|
| Round L4 | Заново в каждом раунде | 4 | Основной вариант |
| Once L4 | Сохраняем первый выбор сети до конца ответа | 4 | Контроль вклада повторного выбора |
| Round L2 | Заново в каждом раунде | 2 | Лучшая постоянная L по [калибровке](../../benchmarks/block-head-routing/live-policy/fixed_l.json) |

Once использует те же веса и задачу обучения на один раунд. Отдельный предиктор, оптимизированный под весь ответ, с Round не сравнивали. Все три настройки отличаются от [v1.2](../v1.2/README.md) и алгоритмом, и составом голов, и K. Парного теста поколений нет.

## Что показали живые замеры

| Запросы | Сравнение при L4 | Результат и границы |
|---|---|---|
| [Public](../../benchmarks/block-head-routing/live-policy/results.md) | 120 промптов × 2, перевод, вопросы, математика и код | 73,59 против 71,31 TPS. К штатному DSpark (68,82) +6,93%. Без программирования +1,67%, на математике −1,70% |
| [Русский текст с Python](../../benchmarks/block-head-routing/live-policy/long-mixed-results.md) | 2 промпта × 2 | 66,32 против 55,63 у Once (+19,21%) и 60,76 у полного (+9,15%). Две независимые задачи |
| [Русский без кода](../../benchmarks/block-head-routing/live-policy/russian-long-results.md) | 8 промптов × 1 | 65,19 против 61,85 у Once (+5,39%), 62,27 у Gazeta (+4,69%) и 59,46 у полного (+9,63%) |

На восьми русских промптах фиксированное сокращение проверки с L4 до L2 повысило скорость с 65,19 до 71,13 TPS (+9,12%). Этот эффект уже доступен без динамической проверки. Для оценки вклада словаря при L2 не хватает постоянных голов при L2 на тех же входах.

На Public все 240 ответов Round совпали со штатным DSpark. Два повтора одного задания с JavaScript разошлись с AR. На текстах с Python расхождений нет. На русском без кода один ответ из восьми отличается от AR. Причины остановки совпали во всех трёх проверках. [Проверка содержимого ответов](../../benchmarks/block-head-routing/live-policy/verified-outputs.json) · [Время запуска сервера и смены процесса](../../benchmarks/block-head-routing/live-policy/results.md#стоимость-перехода-и-возврата)

## Как проверить

- Обучение `643ff82d`, фиксация `fe715d04`. [Параметры](../../benchmarks/block-head-routing/learned-policy/data/models/augmented/model.json) · [Веса](../../benchmarks/block-head-routing/learned-policy/data/models/augmented/weights.npz) · [Воспроизведение](../../benchmarks/block-head-routing/learned-policy/reproduction.md) · [Манифест обучения](../../benchmarks/block-head-routing/learned-policy/runs.json)
- Интеграция. [Подготовка весов](../../benchmarks/block-head-routing/live-policy/engine/pack_live.py) · [Роутер C++](../../benchmarks/block-head-routing/live-policy/engine/live-k4.cpp) · [Вызов в llama.cpp](../../benchmarks/block-head-routing/live-policy/engine/live.patch) · [Снимки конкретных запусков](../../benchmarks/block-head-routing/live-policy/runs.json)
- Public `8de687d0` / `ff59c8f545`. [Протокол](../../benchmarks/block-head-routing/live-policy/protocol.md) · [Промпты](../../benchmarks/block-head-routing/live-policy/data/test-prompts.md) · [Сырые данные](../../benchmarks/block-head-routing/live-policy/data/orx/test/evidence.tar.gz) · [Анализ](../../benchmarks/block-head-routing/live-policy/src/analyze_live.py)
- Текст с Python `f429cc83` / `e1c81217ca` и русский без кода `b6593d29` / `b395dd3554`. [Первый протокол](../../benchmarks/block-head-routing/live-policy/long-mixed-protocol.md) · [Второй протокол](../../benchmarks/block-head-routing/live-policy/russian-long-protocol.md) · [Команды воспроизведения](../../benchmarks/block-head-routing/live-policy/README.md#воспроизведение-замеров-генерации)
