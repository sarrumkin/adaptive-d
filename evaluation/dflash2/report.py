"""Generate the tables for the matched DFlash2 measurements after offline validation."""
import argparse
import json

from evaluation.design import read
from evaluation.traces import HEADS
from .design import OLD, STOCK
from .replay import RESULTS, replay

NAMES = dict(zip(HEADS, ("Full", "FR32", "Russian", "Python", "Spanish")))
NAMES.update({"ar": "AR", "ngram-2-4": "n-gram (2, 4)", "dspark-3": "DSpark K3",
              STOCK: "DFlash2 K4", "eagle3-1": "EAGLE-3 K1", OLD: "Adaptive-DSpark",
              "once": "Once", "round": "Round", "general": "Full + FR32", "specialists": "Только 8K",
              "shadow": "Fixed с расчётом сети", "transfer": "Перенос весов DSpark"})
PANELS = {"test": "Основная панель", "subset108": "Срез без es→de", "mixed": "Mixed",
          "python_heldout": "HumanEval вне обучения и калибровки",
          "python_all": "Весь HumanEval", "python_unseen": "HumanEval вне прежних панелей"}
TASKS = {"translation": "Перевод", "qa": "Ответы по тексту", "math": "Математика",
         "code": "Код", "mixed": "Mixed"}
REGIONS = {"explanation": "Объяснение", "code": "Блок Python", "walkthrough": "Разбор",
           "unclassified": "Вне разметки"}


def num(x, n=2, sign=False):
    if x is None:
        return "—"
    return format(x, f"{'+' if sign else ''}.{n}f").replace(".", ",").replace("-", "−")


def pct(x):
    return num(x, sign=True) + "%"


def table(headers, rows, text_columns=1):
    def line(values):
        assert len(values) == len(headers)
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(headers), line(["---"]*text_columns + ["---:"]*(len(headers)-text_columns)),
                      *[line(row) for row in rows]])


def contrasts(comps):
    seen = set()
    for key, c in comps.items():
        a, b = c["candidate"], c["reference"]
        if (a, b) in seen:
            continue
        seen.add((a, b))
        lo, hi = c["ci95_pct"]
        title = NAMES[a] + " / " + NAMES[b]
        if key.startswith("H"):
            title = f"{key} · {title}"
        yield [title, pct(c["delta_pct"]), f"{pct(lo)} … {pct(hi)}",
               *map(pct, c["by_pass_pct"]), f"{c['wins']}/{c['blocks']}",
               "да" if c["both_match_ar"] else "нет"]


def distribution(choices):
    total = sum(choices.values())
    return [num(100*choices.get(h, 0)/total, 1) if total else "—" for h in HEADS]


def task_value(item):
    return num(item["value"]) if item["metric"] == "chrf2" else f"{item['value']}/{item['n']}"


def panel_tables(name, panel, selected):
    methods = panel["methods"]
    order = sorted(methods, key=lambda mode: -methods[mode]["tps"])
    yield f"## {PANELS[name]} · n = {panel['prompts']}"
    yield table(["Сравнение", "Эффект", "95% ДИ", "Проход 1", "Проход 2", "Победы по блокам", "Оба как AR"],
                contrasts(panel["comparisons"]))
    yield table(["Метод", "Токенов/с", "К AR", "Ответ, мс", "p95, мс", "Раундов", "Принято/раунд",
                 "Продвижение", "мс/раунд", "Расхождения", "Лимит"],
                ([NAMES[m], num(t["tps"]), num(t["versus_ar"], 3)+"×", num(1000*t["mean_response_s"], 1),
                  num(1000*t["p95_response_s"], 1), t["rounds"] or "—", num(t.get("accepted_per_round"), 3),
                  num(t["tokens_per_round"], 3), num(t.get("round_ms")), t["mismatched_pairs"], t["limited"]]
                 for m in order for t in (methods[m],)))
    yield table(["Метод", *[NAMES[h]+", %" for h in HEADS], "Смен", "Ответов со сменой", "мкс/раунд"],
                ([NAMES[m], *distribution(t["choices"]), t["switches"],
                  f"{t['switched_responses']}/{t['with_draft']}", num(t["mean_decision_us"])]
                 for m in order for t in (methods[m],) if "choices" in t))
    if name == "test":
        fixed = selected["fixed"]
        yield "### По типам заданий"
        focus = list(dict.fromkeys(["round", fixed, "once", STOCK, OLD, "ngram-2-4", "ar"]))
        yield table(["Токенов/с", *(NAMES[m] for m in focus)],
                    ([TASKS[f], *[num(rates[m]) for m in focus]] for f, rates in panel["families"].items()))
        yield table(["Выбор Round", *[NAMES[h]+", %" for h in HEADS], "Раундов"],
                    ([task, *distribution(counts), sum(counts.values())]
                     for task, counts in sorted(methods["round"]["by_task"].items())))
    if name == "mixed":
        yield "### Головы Round по первому токену после опоры, первый проход"
        yield table(["Часть ответа", *[NAMES[h]+", %" for h in HEADS], "Раундов"],
                    ([REGIONS[part], *distribution(counts), sum(counts.values())]
                     for part, counts in methods["round"]["first_pass_regions"].items()))
    if name != "subset108":
        q = panel["quality"]
        tasks = list(panel["families"])
        yield table(["Первый проход", *[TASKS[t] for t in tasks]],
                    ([NAMES[m], *[task_value(q[m][t]) for t in tasks]] for m in order))


def mismatches(result):
    by_panel = {"Калибровка": result["calibration_differences"],
                "Проверка политики на калибровке": {m: s["differences"]
                                                    for m, s in result["validation"]["methods"].items()}}
    for key in ("test", "mixed", "python_all"):
        if key in result["panels"]:
            by_panel[PANELS[key]] = {m: s["differences"] for m, s in result["panels"][key]["methods"].items()}
    for panel, by_mode in by_panel.items():
        groups = {}
        for mode, diffs in by_mode.items():
            for d in diffs:
                key = (d["id"], d["rep"]+1, d["first_token"], d["ar_token"], d["token"],
                       d["ar_length"], d["length"], d["ar_stop"], d["stop"])
                groups.setdefault(key, []).append(NAMES[mode])
        if not groups:
            continue
        yield "### " + panel
        yield table(["Задача", "Методы", "Проход", "Позиция", "ID у AR", "ID у метода", "Длина AR", "Длина", "Стоп AR", "Стоп"],
                    ([k[0], ", ".join(names), *["—" if t is None else t for t in k[1:]]]
                     for k, names in groups.items()), text_columns=2)


def generate(result):
    selected = result["selected"]
    fixed = NAMES[selected["fixed"]]
    yield "# Adaptive-DFlash2 на Qwen3-1.7B · измерения"
    yield (f"По скорости на калибровке для Fixed выбран {fixed}. Лучшая короткая голова — "
           f"{NAMES[selected['compact']]}, лучшая 8K — {NAMES[selected['fixed8']]}. Эти варианты зафиксированы "
           "до теста для всех панелей. В заголовках n означает число уникальных запросов.")
    yield ("Эффект равен 100 × (скорость первого метода / скорость второго − 1). "
           f"Парный бутстреп блоков включает оба прохода, {result['resamples']:,} выборок с возвращением, "
           f"seed {result['seed']}. Основное сравнение — H2 на 120 запросах. Остальные интервалы описательные. "
           "«Оба как AR» требует совпадения всех выходных ID и остановок с жадной генерацией. "
           "Во всех расчётах скорости сохранены также расходящиеся ответы.").replace("50,000", "50 000")
    yield ("Скорость исключает первый токен каждого ответа. Время ответа включает обработку запроса. "
           "Принято — длина принятого префикса, продвижение — число учитываемых токенов на раунд. "
           "Для n-gram счётчик раундов пропускает шаги без черновика. Расхождения и остановки по лимиту "
           "считаются за два прохода. Доли голов относятся ко всем раундам. Столбец «мкс/раунд» даёт среднее время "
           "получения признаков и выбора, включая нулевые значения при повторном использовании решения Once.")
    yield ("На первом проходе для переводов приведён средний chrF2 по предложениям. "
           "Для остальных заданий указано число успехов по критериям совпадения ответа, "
           "завершённого числового решения, синтаксиса и имени функции или структуры Mixed. "
           "Сгенерированные программы не выполнялись.")
    for name, panel in result["panels"].items():
        yield from panel_tables(name, panel, selected)
    yield "## Расхождения с AR"
    details = list(mismatches(result))
    if details:
        yield ("Проходы и позиции отсчитываются с единицы. В строке объединены методы с одинаковым первым "
               "расхождением, длинами и остановками. Отсутствующий ID означает конец последовательности. "
               "Каждая панель показана один раз без повторного перечисления её срезов.")
        yield from details
    else:
        yield "Все проверенные ответы и остановки совпали с AR."


def render(summary):
    return "\n\n".join(generate(summary)) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stats = replay()
    assert json.loads(json.dumps(stats, allow_nan=False)) == read(RESULTS / "summary.json")
    assert set(stats["panels"]) == set(PANELS)
    output = RESULTS / "measurements.md"
    content = render(stats)
    if args.check:
        assert output.read_text() == content
    else:
        output.write_text(content)
    print(output)
