"""Quantitative pages. All values come from the validated measurements."""
from layout import (LEFT, RIGHT, BODY, STD, BOLD, SERIF, INK, GREEN, RUST, GREY, BLUE, PALE,
                    LIGHT, HAIR, num, pct, interval)

FAMILIES = {"translation": "Перевод", "qa": "Вопросы", "math": "Математика", "code": "Код"}
SHORT = {"dspark": "DSpark", "dflash2": "DFlash2", "eagle3": "EAGLE-3"}


def name(mode, compact=False):
    if mode == "ar":
        return "AR" if compact else "Greedy AR"
    if mode == "adaptive":
        return "Роутер" if compact else "Роутер DSpark K4"
    method, value = mode.split("-")
    if method == "fixed":
        return ("Фикс. " if compact else "Словарь ") + num(int(value), 0) + ("" if compact else " K4")
    return SHORT[method] + " K" + value


def confidence(pair):
    return " / ".join(pct(v) for v in pair)


def comparison_language(result):
    main = result["comparison"][result["primary"]["control"]]
    if main["ci95_pct"][0] > 0:
        return "По скорости роутер опередил лучший постоянный словарь."
    if main["ci95_pct"][1] < 0:
        return "Постоянный словарь оказался быстрее роутера."
    return "По этим данным преимущество роутера над постоянным словарём не установлено."


def rank_chart(p, methods, fixed):
    left = LEFT + 133
    full = RIGHT - left - 109
    best = max(v["tps"] for v in methods.values())
    p.text(LEFT, p.y+10, "Режим", 10.1, BOLD, GREY)
    p.text(left, p.y+10, "Выходных токенов в секунду", 10.1, BOLD, GREY)
    p.text(RIGHT-55, p.y+10, "TPS", 10.1, BOLD, GREY, "right")
    p.text(RIGHT-3, p.y+10, "К AR", 10.1, BOLD, GREY, "right")
    p.y += 20
    for m, v in sorted(methods.items(), key=lambda item: -item[1]["tps"]):
        face, col = (BOLD, GREEN) if m == "adaptive" else (STD, INK)
        fill = GREEN if m == "adaptive" else BLUE if m == "ar" else "#50918b" if m == fixed else "#a5b8c5"
        p.text(LEFT, p.y+14, name(m), 11.6, face, col, max_width=127)
        p.rect(left, p.y+4, full, 11, LIGHT)
        p.rect(left, p.y+4, full*v["tps"]/best, 11, fill)
        p.text(RIGHT-55, p.y+14, num(v["tps"]), 12, BOLD, col, "right")
        p.text(RIGHT-3, p.y+14, num(v["vs_ar"], 3) + "×", 11.4, face, col, "right")
        p.y += 25
    p.y += 4


def cover(p, result, followup=None):
    p.begin("Основной результат")
    methods = result["methods"]
    r = methods["adaptive"]
    fixed = result["primary"]["control"]
    primary = result["comparison"][fixed]
    external = max((key for key in methods if key.split("-")[0] in SHORT), key=lambda k: methods[k]["tps"])
    vs = result["comparison"][external]
    p.text(LEFT, 96, "Выбор словаря DSpark", 32, SERIF, INK)
    p.text(LEFT, 134, "для Qwen3-1.7B", 32, SERIF, INK)
    p.y = 154
    p.p("Обученная сеть выбирает один из трёх словарей перед каждым раундом. "
        f"На 120 отложенных запросах в двух проходах она дала **{num(r['tps'])} токена/с**. "
        + comparison_language(result), 13.8, 18.5, 15)
    p.rule(p.y)
    p.y += 10
    rank_chart(p, methods, fixed)
    p.note("Шкала начинается с нуля. Столбец «К AR» показывает отношение к обычной генерации. "
           "K задаёт максимум предложенных токенов за раунд. Для каждого драфтера глубина "
           "выбрана на отдельных данных. Во всех режимах одинаковая цель Q8_0.")
    p.h("Что даёт именно выбор словаря")
    p.p(f"При постоянном словаре из {num(int(fixed.split('-')[1]),0)} строк тот же движок дал "
        f"{num(methods[fixed]['tps'])} токена/с. Изменение скорости с роутером составило "
        f"**{pct(primary['effect_pct'])}**. Парный 95%-й интервал {interval(primary['ci95_pct'])}. "
        f"Роутер выиграл в {primary['wins']} из 12 блоков.")
    p.h("Сравнение с другими драфтерами")
    p.p(f"Среди трёх штатных реализаций быстрее всех работал {name(external)} с результатом "
        f"{num(methods[external]['tps'])} токена/с. Изменение относительно него составило "
        f"**{pct(vs['effect_pct'])}**. Интервал с поправкой на пять сравнений "
        f"{interval(vs['ci99_pct'])}. Уже при выключенной сети постоянный словарь "
        f"опередил {name(external)} на {pct(result['fixed_comparison'][external]['effect_pct'],2,False)}.")
    if result["leadership"]["all_exact"]:
        exact = "Во всех 1 200 парных проверках совпали ID токенов и причины остановки с AR."
    else:
        exact = (f"С AR полностью совпали {r['n']-r['any_mismatch']} из 240 ответов роутера. "
                 f"Хотя бы один режим разошёлся с AR на {result['unique_divergent_prompts']} "
                 "из 120 запросов.")
    p.callout(exact + " Вывод ограничен этой панелью, одним слотом на M1 Pro и проверенными "
              "версиями драфтеров.")
    if followup:
        p.h("Повторная проверка на 300 новых запросах", 3)
        p.p(followup, after=0)
    p.end()


def calibration(p, selection, diagnostic):
    scores = selection["scores"]
    selected = selection["selected"]
    p.begin("Калибровка", "Как выбраны контрольные режимы")
    p.p("Все 26 режимов получили одни и те же 60 запросов, всего 1 560 ответов. "
        "В каждой группе мы выбрали режим с наибольшей суммарной скоростью "
        "декодирования в токенах за секунду.", 13, 17)
    p.h("Глубина штатных драфтеров")
    columns = ["dspark", "dflash2", "eagle3"]
    x = [LEFT+10, LEFT+186, LEFT+338, RIGHT-10]
    p.rect(LEFT, p.y, BODY, 21, LIGHT)
    for i, label in enumerate(["Глубина K", "DSpark", "DFlash2", "EAGLE-3"]):
        p.text(x[i], p.y+14, label, 10.4, BOLD, GREY, "right" if i else "left")
    p.y += 21
    for k in range(1, 9):
        p.text(x[0], p.y+14, str(k), 11.5)
        for i, method in enumerate(columns, 1):
            key = f"{method}-{k}"
            best = key == selected[method]
            value = num(scores[key]["tps"]) if key in scores else "нет замера"
            if best:
                p.rect(x[i]-119, p.y+.5, 128, 19.5, PALE)
            p.text(x[i], p.y+14, value, 11.5 if key in scores else 10,
                   BOLD if best else STD, GREEN if best else INK if key in scores else GREY, "right")
        p.y += 20
        p.rule(p.y)
    p.y += 9
    p.note("Зелёным выделен лучший TPS в каждом столбце. На калибровке обычная генерация AR дала "
           + num(scores["ar"]["tps"]) + " токена/с. Итоговое сравнение проведено на отдельной выборке.")
    p.h("Постоянные словари в реализации роутера")
    heads = ["fixed-4096", "fixed-32768", "fixed-151936"]
    rows = []
    for key in heads:
        s = scores[key]
        rows.append([num(int(key[6:]),0), num(s["tps"]), num(s["rounds"],0),
                     num(s["ms_per_round"]), num(s["steps"]/s["rounds"],3)])
    p.table(["Строк", "TPS", "Раундов", "мс на раунд", "Токенов за раунд"], rows,
            [76, 80, 95, 106, 140], accents=[heads.index(selected["fixed"])], height=22)
    small, middle, large = selection["cost_s"]
    p.p("Допустим, для словаря 32 768 сеть ожидает один принятый токен. Полный словарь "
        f"дороже за раунд на {pct(100*(large/middle-1),2,False)}. Чтобы обойти средний, "
        f"ему нужен прогноз выше **{num(2*large/middle-1,3)} токена**. Подобным образом "
        "роутер сравнивает все три варианта перед каждым раундом.")
    p.h("Насколько устойчив выбор")
    sensitivity = diagnostic["calibration_sensitivity"]
    p.p("При исключении по одному блоку победители всех четырёх групп сохранились. "
        "В таблице приведено число совпадений с исходным выбором.")
    p.table(["DSpark", "DFlash2", "EAGLE-3", "Словарь K4"],
            [[str(sensitivity[m]["retained"]) + " из 6" for m in columns+["fixed"]]],
            [1, 1, 1, 1], align="cccc", height=21)
    a, b = diagnostic["calibration_path"]
    p.note(f"При K4 переход от штатного пути к нашей реализации с полным словарём дал "
           f"{pct(a['change_pct'])}. В {a['same_counts']} из 60 пар совпали ID, остановки и счётчики "
           f"черновиков. Постоянное сокращение до 32 768 строк дало ещё {pct(b['change_pct'])} к полному "
           "словарю. В обоих сравнениях сеть выключена.", after=0)
    p.end()


def paired(p, result):
    p.begin("Парные сравнения", "Устойчивость разницы в скорости")
    fixed = result["primary"]["control"]
    comp = result["comparison"]
    main = comp[fixed]
    p.p("В каждом блоке мы объединили два прохода. Затем 50 000 раз выбирали 12 блоков "
        "с возвращением, каждый раз одинаково для всех режимов. Для каждой выборки заново "
        "считали отношение суммарных TPS.", 13, 17)
    p.h("Прирост роутера относительно каждого контроля")
    order = [fixed] + [m for m in comp if m != fixed]
    rows = [[name(m, True), pct(comp[m]["effect_pct"]), confidence(comp[m]["ci95_pct"]),
             confidence(comp[m]["ci99_pct"]), str(comp[m]["wins"]) + " / 12"] for m in order]
    p.table(["Контроль", "Прирост", "Границы 95%", "Границы 99%", "Победы"],
            rows, [102, 71, 125, 125, 77], accents=(0,), height=24, size=11)
    p.note("Положительное число означает более высокий TPS у роутера. Первая строка отвечает "
           "на основной вопрос по 95%-му интервалу. Для проверки лидерства по всем пяти парам "
           "использованы 99%-е интервалы с поправкой Бонферрони.")
    p.h("Роутер и постоянный словарь в 12 блоках")
    values = main["block_effect_pct"]
    mid = p.y + 55
    step = BODY/len(values)
    scale = 34 / max(1, max(abs(v) for v in values))
    p.rule(mid, color=GREY, thick=.7)
    for i, v in enumerate(values):
        x = LEFT + step*(i+.5)
        height = v * scale
        p.rect(x-11, mid-max(height, 0), 22, max(.3, abs(height)), GREEN if v >= 0 else RUST)
        p.text(x, mid-height + (-5 if v >= 0 else 11), pct(v, 1), 9, BOLD, GREEN if v>=0 else RUST, "center")
        p.text(x, mid+62, str(i+1), 10, STD, GREY, "center")
    p.y += 132
    p.p("В первом проходе разница равна " + pct(main["pass_pct"][0]) + ", во втором "
        + pct(main["pass_pct"][1]) + ". При исключении по одному блоку общая оценка менялась "
        + interval(main["loo_range_pct"]) + ".")
    p.h("Проверка состава выборки")
    no_code = result["subsets"]["no_code"]["effects"][fixed]
    p.p("Если убрать код, остаются 96 разных запросов. Изменение составляет "
        f"**{pct(no_code['effect_pct'])}**, 95%-й интервал {interval(no_code['ci95_pct'])}. "
        "Так можно проверить зависимость общего результата от генерации функций.")
    p.note("Двенадцать блоков дают ограниченную точность оценки. Проходы помогают учесть "
           "порядок запуска, но не удваивают число независимых примеров. Интервалы для "
           "отдельных задач носят описательный характер.")
    p.callout("Весь интервал к DFlash2 лежит выше нуля. Для постоянного словаря это условие "
              "не выполнено. Поэтому максимальная измеренная скорость пока не доказывает "
              "преимущество именно обученного выбора.")
    p.end()


def mechanism(p, result):
    p.begin("Механизм и разные задачи", "Где меняется скорость")
    methods = result["methods"]
    fixed = result["primary"]["control"]
    r, c = methods["adaptive"], methods[fixed]
    p.p("На одном раунде можно сэкономить время и при этом получить меньше токенов. "
        "Сравним числитель и знаменатель отдельно. Оба режима сохраняют три проекции "
        "в оперативной памяти и используют длину K4.", 13, 17)
    p.table(["Режим", "Раундов", "Ток./раунд", "мс/раунд", "Принято", "TPS"],
            [[name(m, True), num(v["rounds"], 0), num(v["steps_per_round"], 3),
              num(v["ms_per_round"]), pct(v["accepted_fraction"]*100, 1, False), num(v["tps"])]
             for m, v in ((fixed, c), ("adaptive", r))],
            [107, 81, 85, 82, 77, 68], height=24, accents=(1,))
    p.note("Токены за раунд рассчитаны по всем выходным ID после первого. Время раунда включает "
           "завершающие шаги. Принято обозначает долю предложенных ID, которую сохранил проверяющий.")
    p.p(f"Для тех же {num(r['steps'],0)} токенов понадобилось на {c['rounds']-r['rounds']} "
        f"раундов меньше. При цене постоянного режима это сэкономило бы "
        f"{num((c['rounds']-r['rounds'])*c['ms_per_round']/1000,3)} с. "
        f"Чуть более дорогой раунд сократил экономию до **{num(c['decode_s']-r['decode_s'],3)} с** "
        f"за 240 ответов.", after=6)
    head = result["heads"]["all"]
    p.h("Выбор в каждом раунде")
    hrows = []
    for key, title in [*FAMILIES.items(), ("all", "Все задачи")]:
        h = result["heads"][key]
        hrows.append([title, num(sum(h["counts"]), 0),
                      *[pct(x*100, 1, False) for x in h["fractions"]], num(h["switches"],0)])
    p.table(["Задачи", "Раунды", "4 096", "32 768", "151 936", "Смены"], hrows,
            [113, 81, 75, 75, 83, 75], height=22, accents=(4,))
    p.p(f"Роутер менял словарь внутри {head['switched_requests']} из 240 ответов. "
        f"Одно решение в среднем занимало {num(head['mean_decision_us'],1)} мкс, "
        f"95-й процентиль составил {num(head['p95_decision_us'],1)} мкс. "
        f"Сеть вместе с подготовкой признаков заняла {pct(head['decision_pct'],2,False)} "
        "всего времени декодирования. Это время уже учтено в TPS.")
    p.h("Decode TPS на каждой группе запросов")
    order = [*list(methods)[:4], fixed, "adaptive"]
    labels = ["AR", "DSpark", "DFlash2", "EAGLE-3", "Фикс.", "Роутер"]
    rows = [[title, *[num(methods[m]["families"][key]["tps"]) for m in order]]
            for key, title in FAMILIES.items()]
    p.table(["Группа", *labels], rows, [92, 63, 67, 69, 73, 66, 70], size=11, height=23)
    family = {k: v["effects"][fixed]["effect_pct"] for k, v in result["subsets"].items() if k in FAMILIES}
    p.p(f"На переводе роутер опередил постоянный словарь на {pct(family['translation'],2,False)}, "
        "однако все драфтеры проиграли обычной генерации. На коде сильнейшим оказался "
        f"постоянный словарь. Разница у роутера {pct(family['code'])}. "
        "В каждой группе только 12 исходных объектов.", after=0)
    p.end()


def accuracy(p, result, quality, example_text):
    p.begin("Проверка воспроизведения", "Токены, остановки и качество")
    methods = result["methods"]
    p.p("Для каждого режима проверены все возвращённые ID и причина остановки на том же "
        "запросе и проходе. Даже один другой ID считается расхождением. Повторяемость "
        "оценивается отдельно между двумя проходами одного режима.", 13, 17)
    table = []
    for m, v in methods.items():
        table.append([name(m), str(v["limit"]), str(v["token_mismatches"]) if m != "ar" else "эталон",
                      str(v["stop_mismatches"]) if m != "ar" else "эталон",
                      str(v["repeat_mismatches"])])
    p.table(["Режим", "Лимит", "Другие ID", "Иная остановка", "Разница проходов"], table,
            [132, 62, 82, 106, 118], height=22, accents=(5,))
    p.note("Первые три счётчика относятся к 240 ответам каждого режима. Последний показывает, "
           "на скольких из 120 запросов различались ID или причина остановки между проходами.")
    fixed = result["primary"]["control"]
    pair = result["comparison"][fixed]
    common = result["subsets"]["exact_all"]
    assert pair["both_exact"] == common["n"] == 240
    p.p(f"На всех {common['n']} ответах шесть режимов выдали одни и те же токены и завершили "
        "генерацию по одной и той же причине. Разницу в скорости здесь нельзя объяснить "
        "более короткими ответами.")
    p.h("Проверка самих ответов")
    ar, adaptive = quality["ar"], quality["adaptive"]
    rows = []
    for key, label in FAMILIES.items():
        metric = {"translation": "Средний chrF2", "qa": "Точное совпадение фразы",
                  "math": "Последнее число и EOS", "code": "Синтаксис и имя функции"}[key]

        def fmt(score):
            v = score[key]
            if key == "translation":
                return num(v["value"])
            return str(v["value"]) + " из " + str(v["n"])
        rows.append([label, metric, fmt(ar), fmt(adaptive)])
    p.table(["Задачи", "Показатель", "AR", "Роутер"], rows,
            [98, 206, 93, 103], align="llrr", height=22)
    p.note("Только первый проход. chrF2 измеряет совпадение символьных фрагментов перевода "
           "с эталоном по шкале от 0 до 100. В XQuAD нормализованы регистр, пробелы и внешняя "
           "пунктуация. При проверке кода функции не запускались. Синтаксис не доказывает "
           "корректность алгоритма.")
    p.callout(example_text)
    p.h("Исключение на калибровке", 3)
    p.p("В MGSM 131 после 80 одинаковых ID обычная генерация выбрала «1», все драфтеры "
        "дали японскую запятую. Два ведущих токена поменялись местами. Разрыв по логарифму "
        "вероятности равен 0,00049 у AR и 0,00343 с черновиком. Итог в обоих случаях 30.", after=0)
    p.end()


def evidence(p, result, validation, hashes, takeaway):
    from chapters import MODELS
    p.begin("Условия и воспроизводимость", "Как проверить расчёт")
    methods = result["methods"]
    p.h("Исходные суммы и время до ответа в основном тесте", 0)
    rows = []
    for mode, v in methods.items():
        rows.append([name(mode), num(v["steps"],0), num(v["decode_s"],3), num(v["tps"]),
                     num(v["mean_wall_s"],3), num(v["p95_wall_s"],3)])
    p.table(["Режим", "ID после 1-го", "Декод., с", "TPS", "Ответ, с", "p95, с"], rows,
            [132, 90, 77, 63, 72, 66], accents=(5,), height=22.5)
    p.note("Время ответа замерено у клиента от отправки до разбора полного ответа. Включает "
           "обработку промпта и декодирование. Загрузка и прогрев исключены. Среднее время "
           "запуска процесса по режимам лежало в пределах от "
           + num(min(v['mean_startup_s'] for v in methods.values())) + " до "
           + num(max(v['mean_startup_s'] for v in methods.values())) + " с.")
    p.h("Проверки реализации")
    p.p("На четырёх отдельных отладочных входах новая полная проекция повторила все 548 "
        "предложений штатного DSpark K4. Независимая распаковка Q8_0 на CPU воспроизвела "
        "96 из 96 выбранных ID двух коротких списков. Прогнозы обученного роутера отдельно "
        f"проверены в NumPy на {validation['rounds']} раундах, расхождений в выборе "
        f"словаря {validation['choices_different']}.")
    p.p("Для обеих выборок использована одна сборка llama.cpp на Apple M1 Pro с 16 ГиБ "
        "памяти, 16 ядрами GPU и macOS 26.5.2. Ревизия движка 7b923e60af99, дополнения "
        "находятся в каталоге engine. В runs.json записаны команды, версии и хеши файлов. "
        "После повторного обучения на тех же признаках веса совпали побайтно.")
    p.h("Независимый пересчёт")
    p.p("В репозитории достаточно Python 3.12 и NumPy. Команда **python3 reproduce.py check** "
        "проверяет хеши, порядок и длины входов, фактическую глубину черновика и его "
        "соответствие выданным токенам. Затем заново вычисляет таблицы и интервалы. "
        "Архивы моделей для этой проверки не нужны.")
    p.note("Сокращённые SHA-256 для сверки. Входы " + hashes["panel"][:16] + ", частотный список "
           + hashes["list"][:16] + ", веса роутера " + hashes["router"][:16] + ".")
    p.refs(list(MODELS.items()) + [("Движок", "https://github.com/ggml-org/llama.cpp/tree/"
                                        "7b923e60af99239b876f33c192b736623ab573cf")])
    p.h("Границы применимости", 3)
    p.p(takeaway, after=0)
    p.end()
