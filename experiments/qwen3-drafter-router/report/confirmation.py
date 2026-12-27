"""Separate, frozen-policy assessment. Never combine observations from the two panels."""
from layout import num, pct, interval
from results import FAMILIES, name, confidence


def independent(p, result, interpretation):
    p.begin("Повторная проверка", "300 новых запросов без перенастройки")
    p.p("После основного теста мы проверили ту же сеть на других данных. Все шесть режимов, "
        "веса, цены, порядок чередования и пропорции задач прежние. Получено 3 600 ответов за два прохода. "
        "Две выборки анализируем раздельно.", 13, 17)
    m = result["methods"]
    control = result["primary"]["control"]
    c = result["comparison"][control]
    order = sorted(m, key=lambda mode: -m[mode]["tps"])
    rows = []
    for mode in order:
        d = m[mode]
        rows.append([name(mode), num(d["tps"]), num(d["mean_wall_s"], 3), num(d["p95_wall_s"], 3),
                     str(d["token_mismatches"]) if mode != "ar" else "эталон",
                     str(d["stop_mismatches"]) if mode != "ar" else "эталон"])
    p.table(["Режим", "TPS", "Ответ, с", "p95, с", "Другие ID", "Остановка"],
            rows, [134, 73, 71, 72, 76, 74], accents=(order.index("adaptive"),), height=21.5)
    p.note("У каждого режима по 600 ответов. Отличия считаются по отношению к AR. При расчёте "
           "скорости сохранены все ответы, включая случаи, где длина продолжения изменилась.")
    p.h("Роутер и постоянный словарь 32 768")
    p.p(f"Изменение скорости **{pct(c['effect_pct'])}**, 95%-й интервал {interval(c['ci95_pct'])}. "
        f"В первом проходе {pct(c['pass_pct'][0])}, во втором {pct(c['pass_pct'][1])}. "
        f"Общий результат при исключении по одной группе менялся {interval(c['loo_range_pct'])}.")
    labels = [str(i+1) for i in range(6)]
    p.table(["Группа", *labels], [["К контролю", *[pct(x) for x in c["block_effect_pct"]]]],
            [92, 68, 68, 68, 68, 68, 68], size=10.6, height=20)
    p.note("На 30 новых блоков приходится шесть статей XQuAD. Чтобы связанные вопросы не увеличивали "
           "точность искусственно, в каждой группе объединены все пять блоков одной статьи. "
           "Перебраны все 46 656 перевыборок шести групп с возвращением. При таком числе групп "
           "границы интервалов приближённые.")
    p.h("Если оставить только совпадающие ответы")
    assert c["direct_disagreements"] == 0 and result["subsets"]["exact_all"]["n"] == c["both_exact"]
    p.p(f"Роутер и постоянный словарь совпали во всех 600 ответах. "
        f"В {c['both_exact']} из них совпали все шесть режимов. "
        f"На этом подмножестве прирост к постоянному словарю равен {pct(c['exact_pair_pct'])}. "
        "Отбор меняет выборку. Это проверка чувствительности.")
    p.h("Что повторилось")
    vs = result["comparison"]["dflash2-4"]
    assert vs["direct_disagreements"] == 0
    p.p(f"При одинаковых ответах прирост к DFlash2 составил **{pct(vs['effect_pct'])}** у роутера "
        f"и {pct(100*(m[control]['tps']/m['dflash2-4']['tps']-1))} у постоянного словаря. "
        "Интервал для вклада сети снова включает ноль.")
    p.callout(interpretation)
    p.end()


def composition(p, result, quality):
    p.begin("Дополнительная выборка", "Откуда взялись две секунды")
    methods = result["methods"]
    fixed = result["primary"]["control"]
    a, b = methods["adaptive"], methods[fixed]
    saved = b["decode_s"] - a["decode_s"]
    p.p(f"Роутер и постоянный словарь выдали по {num(a['steps'],0)} токена после первого ID. "
        f"На декодирование ушло {num(a['decode_s'],3)} и {num(b['decode_s'],3)} с. "
        f"Разница составила {num(saved,3)} с за 600 ответов. Рассмотрим вклад каждой группы задач.", 13, 17)
    rows = []
    for key, title in FAMILIES.items():
        s = result["subsets"][key]
        diff = b["families"][key]["decode_s"] - a["families"][key]["decode_s"]
        rows.append([title, str(s["n"]), *[num(s["tps"][mode]) for mode in ("ar", "dflash2-4", fixed, "adaptive")],
                     ("+" if diff > 0 else "") + num(diff,3)])
    p.table(["Задачи", "Ответов", "AR", "DFlash2", "32 768", "Роутер", "Экономия, с"],
            rows, [99, 60, 59, 67, 68, 67, 81], size=11, height=22, accents=(0,))
    p.note("В середине таблицы показан decode TPS. Последний столбец — разность секунд "
           "декодирования постоянного режима и роутера. Положительные значения означают экономию. "
           "На каждый режим приходится одинаковое число запросов.")
    p.h("Сравнение с каждой альтернативой")
    pairs = result["comparison"]
    order = [fixed, "dflash2-4", "ar", "dspark-3", "eagle3-1"]
    rows = [[name(m, True), pct(pairs[m]["effect_pct"]), confidence(pairs[m]["ci95_pct"]),
             confidence(pairs[m]["ci99_pct"]), str(pairs[m]["wins"]) + " / 6"] for m in order]
    p.table(["Контроль", "Прирост", "Границы 95%", "Границы 99%", "Победы"], rows,
            [102, 71, 125, 125, 77], accents=(0,), height=21.5, size=11)
    heads = result["heads"]["all"]
    p.p(f"Сеть меняла ширину в {heads['switched_requests']} из 600 ответов. "
        f"В {num(sum(heads['counts']),0)} раундах она выбрала 4 096 строк в "
        f"{pct(100*heads['fractions'][0],1,False)} случаев, 32 768 в "
        f"{pct(100*heads['fractions'][1],1,False)}, полный словарь в {pct(100*heads['fractions'][2],1,False)}. "
        f"На решения ушло {num(heads['decision_s'],3)} с. Это время уже включено в расчёт.")
    p.p(f"При постоянной ширине потребовалось {num(b['rounds'],0)} раунда, "
        f"с роутером на {b['rounds']-a['rounds']} меньше. Средняя длительность раунда снизилась "
        f"с {num(b['ms_per_round'],3)} до {num(a['ms_per_round'],3)} мс. "
        f"От отправки запроса до готового ответа экономия в среднем составила "
        f"**{num(1000*(b['mean_wall_s']-a['mean_wall_s']))} мс**. По 95-му процентилю быстрее всех AR.")
    p.h("Качество на 300 разных входах")
    q = quality["adaptive"]
    assert all(v == q for v in quality.values())
    p.p(f"У всех шести режимов одинаковые итоговые показатели. Средний chrF2 составил "
        f"{num(q['translation']['value'])} на 90 переводах. Точная фраза совпала в "
        f"{q['qa']['value']} из 60 вопросов, верное число при остановке по EOS получено в "
        f"{q['math']['value']} из 90 задач. Синтаксис и имя функции прошли проверку в "
        f"{q['code']['value']} из 60 случаев. В первом проходе {a['limit']//2} ответов достигли лимита.")
    p.note("При одинаковых оценках тексты могли различаться. Примеры на следующей странице.",
           after=0)
    p.end()


def divergence(p, result, probe):
    p.begin("Контроль на одной Qwen", "Почему изменились токены")
    cases = [v for v in result["cases"] if v["role"] == "difference"]
    controls = [v for v in result["cases"] if v["role"] == "preceding"]
    assert all(v["ss_ar"] and v["gg_draft"] for v in cases + controls)
    assert len(cases) == len(controls) == 3 and not result["exclusions"]
    assert all(v["suffix_max_abs"] == 0 and v["suffix"] > 0 for v in result["cases"])
    p.p("Мы убрали драфтер и подали тот же подтверждённый префикс одной Qwen. Менялось "
        "только то, как токены делились на группы для вычисления. Удалось воспроизвести "
        "**все три расхождения**, одно на калибровке и два на новой выборке.", 13, 17)
    p.h("Какие ответы разошлись")
    p.p("**Японская задача MGSM 131.** На позиции 81 вместо цифры 1 появилась японская запятая. "
        "Обе версии закончились числом 30.")
    p.p("**Русская задача MGSM 114.** После 40 одинаковых токенов один ответ продолжился "
        "словами «Но 5 не выросли», другой — «5 цветков не выросли». Получилось 83 и 79 "
        "токенов. В обеих версиях верный ответ 25.")
    p.p("**JavaScript, функция prod_signs.** На позиции 67 различаются отступ и перенос строки. "
        "Обе версии кода прерваны лимитом и не прошли проверку синтаксиса.")
    p.h("Как выделили влияние группировки")
    p.p("S означает обработку по одному токену. G означает те же группы, что и при проверке "
        "записанного черновика. Первая буква относится ко всем предыдущим раундам, вторая — "
        "к текущему. В ячейках указан лидирующий ID в точке расхождения.")
    rows = []
    for case in cases:
        rows.append([case["id"], *[num(case["leaders"][key],0) for key in ("SS","SG","GS","GG")],
                     num(case["scores"]["SS"]["gap"],6), num(case["scores"]["GG"]["gap"],6)])
    p.table(["Пример", "SS", "SG", "GS", "GG", "Отрыв SS", "Отрыв GG"], rows,
            [107, 57, 57, 57, 57, 83, 83], height=23, size=11)
    p.note("Отрыв — разница между двумя наибольшими логитами. У SS во всех случаях лидирует "
           "токен обычной генерации, у GG — токен всех пяти драфтеров. В русской задаче для "
           "смены лидера понадобилось изменить обе части. В коде хватило изменения истории.")
    p.h("Две проверки")
    p.p("Во всех трёх примерах за одну позицию до расхождения способы вычисления дали "
        "один ID. Затем мы заменили будущие токены в каждой проверяемой группе. Все шесть "
        "векторов из 151 936 логитов остались побайтно одинаковыми со своими исходными версиями.")
    p.note(f"Повторный запуск с вероятностями воспроизвёл {probe['matching_rechecks']} из "
           f"{probe['reference_checks']} исходных наблюдений. Во всех {probe['top_two_reversed']} "
           "сравнениях с расхождением два лидирующих ID поменялись местами.")
    p.callout("На этих трёх примерах для расхождения с AR достаточно изменить группировку "
              "вычислений цели. Причину на уровне конкретной операции Metal мы не установили. "
              "При подсчёте совпадений все различия учтены.")
    p.end()
