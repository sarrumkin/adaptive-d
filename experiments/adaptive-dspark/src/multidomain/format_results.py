"""Generate the study's aggregate tables using only validated metrics and preserved decisions."""
from pathlib import Path
import json
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
def read(path):return json.loads((DATA/path).read_bytes())
def n(x,d=2):return f"{x:.{d}f}".replace(".",",")
def delta(x):return ("+" if x>=1 else "−")+n(abs(x-1)*100)+"%"
def band(v):
    lo,hi=v["ci95"]
    return f"{delta(v['ratio'])} [{delta(lo)}, {delta(hi)}]"
NAMES={"stock":"Штатный DSpark K2","ar":"LFM без драфтера","legacy":"Прежние правила RU/Python","rules":"Многоязычные правила","centroid":"TF-IDF, ближайший центроид","bayes":"Мультиномиальный Байес","hybrid":"Центроид или Байес + правила","guarded":"Правила + распознавание языка","quoted":"Распознавание языка с обработкой цитат"}
ORDER=["FLORES-en-ru","FLORES-ru-es","FLORES-es-de","XQuAD-ru","XQuAD-de","MGSM-es","MGSM-ja","MGSM-ru","HumanEval-py","MultiPL-E-js"]
LABELS=["Перевод EN → RU","Перевод RU → ES","Перевод ES → DE","Вопрос по тексту, RU","Вопрос по тексту, DE","Арифметика с объяснением, ES","Арифметика с объяснением, JA","Арифметика, только число, RU","Функция Python","Функция JavaScript"]
def confusion(matrix):
    correct=sum(n for k,n in matrix.items() if k.split("/")[0]==k.split("/")[1])
    unsupported=sum(n for k,n in matrix.items() if k.startswith("stock/"))
    false=unsupported-matrix.get("stock/stock",0)
    return correct,unsupported,false
def threshold(effect):
    return "выполнен" if effect["ratio"]>=1.03 and effect["ci95"][0]>1 else "не достигнут"
def primary():
    s=read("summary.json");qa=read("data/quality.json")
    w=[];add=w.append
    add("# Внешняя проверка роутера на пяти публичных бенчмарках");add("")
    head=s["stats"]["all"]; c=s["over_stock"]["all"]
    add(f"**{n(head['centroid']['tps'])} ток./с** дал центроид, выбранный на калибровке, против **{n(head['stock']['tps'])}** у штатного DSpark. Изменение составило {band(c['centroid']['tps'])}. Кандидат с распознаванием языка дал **{n(head['guarded']['tps'])} ток./с**, {band(c['guarded']['tps'])} к штатному. Здесь и далее в скобках приведены парные 95%-е интервалы по десяти блокам.")
    add("");add("## Классификаторы на 100 внешних запросах");add("")
    add("| Режим | Ток./с | Изменение к штатному [95% ДИ] | Полный цикл 10 запросов, с | Выбрана ожидаемая голова | Специалист на 50 запросах без головы |")
    add("|---|---:|---|---:|---:|---:|")
    for mode in ("stock","ar","legacy","rules","centroid","bayes","hybrid","guarded"):
        a=head[mode];correct,unsupported,false=confusion(s["confusion"].get(mode,{}))
        add(f"| {NAMES[mode]} | {n(a['tps'])} | {band(c[mode]['tps']) if mode in c else 'база'} | {n(a['mean_full_s'])} | {str(correct)+'/100' if unsupported else '—'} | {str(false)+'/50' if unsupported else '—'} |")
    add("")
    add(f"Заранее заданный критерий ускорения (прирост не меньше 3% и нижняя граница выше нуля) для центроида {threshold(c['centroid']['tps'])}, для правил с детектором языка {threshold(c['guarded']['tps'])}. Изменение полного времени очереди для них составило {band(c['centroid']['full_s'])} и {band(c['guarded']['full_s'])} соответственно. Отрицательное изменение секунд означает более быстрый ответ на очередь.")
    add("")
    add("Классификаторы учились на 80 авторских фразах. На отдельных 36 запросах самый быстрый постоянный режим — штатный, 52,90 ток./с. Воспроизведение выбора на фиксированных временах дало 53,0882 для центроида, Байеса и совместного голосования, 53,0850 для правил. При ничьей протокол выбирал центроид. Полный цикл выше включает один запуск сервера, инициализацию правил или модели, прогрев, обработку запросов, загрузку специалистов, возврат к штатной голове и завершение процесса. [Выбор до внешнего измерения](calibration/results.md) · [Нативные таймеры](../../../benchmarks/multidomain/data/queues.jsonl)")
    add("")
    validation=read("data/input-audit.json")["validation"]
    add("| На 40 новых авторских формулировках | Правильная голова | Специалист на 16 неподдерживаемых |")
    add("|---|---:|---:|")
    for mode in ("legacy","rules","centroid","bayes","hybrid","guarded"):
        good=sum(v["outputs"][mode]==v["expected"] for v in validation)
        false=sum(v["expected"]=="stock" and v["outputs"][mode]!="stock" for v in validation)
        add(f"| {NAMES[mode]} | {good}/40 | {false}/16 |")
    add("")
    add("В английском вопросе фраза ‘into Spanish’ в одинарных кавычках заставила языковой вариант выбрать испанскую голову. После этой находки был заморожен вариант с обработкой цитат, а затем вариант с отдельной проверкой запрошенного результата. Каждый проверен на своих новых входах. [Проверка цитат](confirmation/results.md) · [Неподдерживаемые языки](open-set/results.md)")
    add("")
    add("## На каких заданиях меняется скорость");add("")
    add("| Задача | Штатный, ток./с | Центроид, ток./с | С языковым детектором, ток./с | Изменение с детектором [95% ДИ] |")
    add("|---|---:|---:|---:|---|")
    for k,label in zip(ORDER,LABELS,strict=True):
        a=s["stats"][k];add(f"| {label} | {n(a['stock']['tps'])} | {n(a['centroid']['tps'])} | {n(a['guarded']['tps'])} | {band(s['over_stock'][k]['guarded']['tps'])} |")
    add("")
    add("В каждой строке 10 разных исходных задач. Внутри семейства языковые версии одного примера входят в один блок. Каждая строка даёт 10% запросов; длины ответов различаются. По всей смеси скорость рассчитана из суммарных токенов после первого и серверных секунд. Короткий ответ-число или короткая выдержка особенно чувствительны к единичному дорогому шагу. Сравнения по отдельным строкам описательные.")
    add("")
    add("Ожидаемая голова задана по языку и формату ответа. Чтобы узнать, какая голова быстрее всего на каждом внешнем запросе, потребовалось бы прогнать на нём все четыре головы отдельно. Такой полный перебор выполнен только на калибровке. Во внешнем тесте однозначное попадание в ожидаемый класс и выигрыш в ток./с проверяются раздельно.")
    add("")
    add("| Доля предложенных токенов, которые приняла LFM | Штатный DSpark | Роутер с детектором |")
    add("|---|---:|---:|")
    for cell,label in (("FLORES-en-ru","Перевод на русский"),("FLORES-ru-es","Перевод на испанский"),("MGSM-es","Арифметика с испанским объяснением"),("HumanEval-py","Функция Python")):
        x=s["stats"][cell]
        acceptance=[n(100*x[m]["accepted"]/x[m]["proposed"],1)+"%" for m in ("stock","guarded")]
        add(f"| {label} | {acceptance[0]} | {acceptance[1]} |")
    add("")
    add("На переводе доля принятия близка к штатной. На испанских объяснениях вычислений и Python с компактными головами LFM отклоняла больше предложений. Это наблюдение согласуется с потерей части выигрыша от короткого словаря. Время отдельного умножения матрицы в этом опыте не измерялось.")
    add("");add("## Проверка ответов");add("")
    add(f"Сравнений с AR по каждому токену и stop reason — {s['compared_to_ar']}. Расхождений — {sum(map(len,s['mismatches'].values()))}. Лимита 128 достигли {head['ar']['limit']} из 100 ответов жадной LFM. Оценки задач относятся к полученным жадным ответам, одной попытке и нашему чат-шаблону.")
    add("");add("| Тест | Проверка | Результат |");add("|---|---|---:|")
    for k,label in zip(ORDER,LABELS,strict=True):
        if k.startswith("FLORES"):metric="корпусный chrF2";val=n(qa["corpus_chrf2"][k])
        else:
            metric="совпадение последнего числа" if k.startswith("MGSM") else ("точное совпадение после нормализации" if k.startswith("XQuAD") else "все тесты авторов после извлечения кода")
            v=qa['by_cell'][k];val=f"{v['passed']}/{v['n']}"
        add(f"| {label} | {metric} | {val} |")
    add("")
    first=read("panel.json")[0]["items"]
    answers={r["id"]:r["text"].strip() for r in map(json.loads,(DATA/"data/rows.jsonl").read_text().splitlines()) if r["mode"]=="ar"}
    for cell in ("XQuAD-ru","MGSM-ru"):
        i=next(it for it in first if it["cell"]==cell)
        answer=" ".join(answers[i["id"]].split())
        excerpt=answer[:140]+("…" if len(answer)>140 else "")
        reference=i["reference"][0] if isinstance(i["reference"],list) else i["reference"]
        add(f"- {i['id']}. Ответ модели «{excerpt}». Эталон «{reference}».")
    add("");add("Источники входят в разные части эксперимента. Для головы ES использованы 14 186 испанских предложений из обучающей части UD Spanish GSD (502 003 токена). Публичные тестовые примеры не использовались при обучении классификаторов или отборе строк голов. Проверены нормализованные полные дубликаты с авторскими входами и с текстами RU/ES, использованными для голов. Это не проверка полного предобучающего корпуса LFM. [Веса и происхождение](../../../benchmarks/multidomain/heads.json) · [Проверка пересечений](../../../benchmarks/multidomain/data/input-audit.json)")
    add("");add("[Протокол и пороги](protocol.md) · [Статистика и интервалы](../../../benchmarks/multidomain/summary.json) · [Разбор заданий](../../../benchmarks/multidomain/data/quality.json) · [Версии публичных данных](../../../benchmarks/multidomain/sources.json) · [Измеренный код и логи](../../../benchmarks/multidomain/runs.json)")
    return "\n".join(w)+"\n"
def confirmation():
    s=read("confirmation/summary.json");a=s["stats"]["benchmarks"];co=s["over_stock"]["benchmarks"]["quoted"]["tps"]
    all_s=s["stats"]["all"];t=s["over_stock"]["all"]["quoted"]
    w=["# Подтверждение на свежих задачах и цитатах","",f"На 60 новых запросах пяти публичных тестов роутер с обработкой цитат дал **{n(a['quoted']['tps'])} ток./с**, штатный DSpark — **{n(a['stock']['tps'])}**, изменение {band(co)}. Жадная LFM без драфтера дала {n(a['ar']['tps'])} ток./с. Двенадцать запросов про цитаты учитываются отдельно.","","| Входы | Число запросов | Штатный, ток./с | С обработкой цитат, ток./с | Изменение [95% ДИ] |","|---|---:|---:|---:|---|"]
    for k,l in [("benchmarks","Только пять бенчмарков"),("quote-unsupported","Цитата с названием языка"),("quote-supported","Настоящая просьба на языке специалиста"),("all","Вся смесь с диагностикой")]+list(zip(ORDER,LABELS,strict=True)):
        aa=s["stats"][k]
        w.append(f"| {l} | {aa['stock']['n']} | {n(aa['stock']['tps'])} | {n(aa['quoted']['tps'])} | {band(s['over_stock'][k]['quoted']['tps'])} |")
    w+=["",f"Один полный цикл из 12 запросов занял в среднем {n(all_s['quoted']['mean_full_s'])} с с роутером и {n(all_s['stock']['mean_full_s'])} с со штатным; изменение {band(t['full_s'])}. Для очереди из одних только десяти публичных запросов время полного цикла в этом запуске отдельно не измерялось.",""]
    r=confusion(s["confusion"]["quoted"]);w.append(f"Ожидаемая голова выбрана в {r[0]}/72 случаях. Ошибочное назначение специалиста для неподдерживаемых заданий — {r[2]}/{r[1]}. Сравнения ID и остановки с AR: {sum(map(len,s['mismatches'].values()))} расхождений в {s['compared_to_ar']} парах.")
    w+=["",f"Заранее заданный критерий ускорения на публичных заданиях {threshold(co)}. Шесть блоков дают предварительную оценку. Источники задач и фрагменты новые, формулировки инструкций берутся из того же набора шаблонов. Работа с произвольными формулировками, долями задач и одновременными клиентами требует отдельной проверки. Правку кавычек проверяли после анализа отдельной панели формулировок. Веса и порог 0,85 сохранены. [Протокол](protocol.md) · [Сырые ответы](../../../../benchmarks/multidomain/confirmation/rows.jsonl) · [Проверка качества](../../../../benchmarks/multidomain/confirmation/quality.json) · [Расчёт всех интервалов](../../../../benchmarks/multidomain/confirmation/summary.json) · [Реестр запусков](../../../../benchmarks/multidomain/runs.json)"]
    return "\n".join(w)+"\n"
def open_result():
    s=read("open-set/summary.json")
    decision=read("deployment.json")["open"]
    a=s["stats"]["benchmarks"]
    effect=s["over_stock"]["benchmarks"]["open"]["tps"]
    w=["# Перенос на незнакомые языки результата и кода","",
       f"На 60 новых публичных запросах роутер дал **{n(a['open']['tps'])} ток./с** при **{n(a['stock']['tps'])}** у штатного DSpark. Изменение {band(effect)}. Жадная LFM без драфтера дала {n(a['ar']['tps'])} ток./с. Порог ускорения {threshold(effect)}. Интервалы получены из шести парных блоков.",
       "","| Проверка | Запросы | Правильная голова, прежний → новый | Ложная специализация, прежний → новый |",
       "|---|---:|---:|---:|"]
    for group,label in (("public_benchmarks","Публичные задания"),("diagnostics","Новые языки, форматы и контрольные вопросы")):
        p=decision["prompts"][group]
        old,new=p["quoted"],p["open"]
        w.append(f"| {label} | {new['requests']} | {old['expected_head']} → {new['expected_head']} | {old['false_specialists']} → {new['false_specialists']} из {new['unsupported']} |")
    w+=["","Новый роутер измерен в живом сервере. Для сравнения выбора головы прежний классификатор применён к тем же текстам без повторной генерации. На всех 60 публичных запросах их решения одинаковы. Измеренный выигрыш в ток./с относится к переключению голов относительно штатного DSpark на этой выборке. Отдельный эффект новой проверки виден на диагностике: она исправила 11 маршрутов. Среди запросов есть переводы на корейский и греческий и просьбы написать функцию на Haskell или Erlang. Там нужен штатный DSpark. Поддерживаемые запросы включают объяснения по-русски и по-испански и реализацию на Python.",
        "","| Задача | Штатный, ток./с | Новый роутер, ток./с | Изменение [95% ДИ] |","|---|---:|---:|---|"]
    for k,label in zip(ORDER,LABELS,strict=True):
        x=s["stats"][k];w.append(f"| {label} | {n(x['stock']['tps'])} | {n(x['open']['tps'])} | {band(s['over_stock'][k]['open']['tps'])} |")
    full=s["stats"]["all"]
    w+=["",f"Полная очередь из 14 запросов с диагностикой заняла в среднем {n(full['open']['mean_full_s'])} с у роутера и {n(full['stock']['mean_full_s'])} с у штатного DSpark; изменение {band(s['over_stock']['all']['open']['full_s'])}. По токенам и остановке с AR найдено {sum(map(len,s['mismatches'].values()))} расхождений в {s['compared_to_ar']} сравнениях.",
        "",f"Решение по допуску в клиент: {'допущен' if decision['admitted'] else 'не прошёл порог'}. На таком объёме любое наблюдаемое отсутствие ошибок относится к конкретным запросам. Шаблоны публичных заданий общие для трёх выборок. Языки и форматы для специальной диагностики выбраны целенаправленно, их доли не отражают реальный трафик. [Критерии](protocol.md) · [Решения по каждому запросу](../../../../benchmarks/multidomain/open-set/rows.jsonl) · [Таймеры и интервалы](../../../../benchmarks/multidomain/open-set/summary.json) · [Качество ответов](../../../../benchmarks/multidomain/open-set/quality.json) · [Допуск в клиент](../../../../benchmarks/multidomain/deployment.json)"]
    return "\n".join(w)+"\n"
if __name__=="__main__":
    import sys
    report=open_result if "open-set" in sys.argv else confirmation if "confirmation" in sys.argv else primary
    print(report(),end="")
