"""Held-out bilingual questions, Python specifications and fixed queue orders."""
import json
from pathlib import Path
import random
import sys
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "adaptive-generation"
PREVIOUS = DATA.parent / "free-generation"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "free-generation"))
from code_tasks import TASKS

QUESTIONS = [
    ("thermos", "Почему термос стоит предварительно прогреть, прежде чем наливать горячий чай?", "Why would you warm a thermos before filling it with hot tea?"),
    ("recipes", "Почему одинаковая масса муки точнее, чем одинаковый объём, при сравнении двух рецептов?", "Why is equal flour mass more precise than equal volume when comparing two recipes?"),
    ("tiles", "Зачем оставляют швы между плитками на уличной дорожке?", "Why leave joints between the tiles of an outdoor path?"),
    ("calendar", "Почему два человека могут по-разному понимать фразу «в следующий четверг»?", "Why can two people understand the phrase 'next Thursday' differently?"),
    ("boats", "Почему пустая лодка сидит в воде выше нагруженной?", "Why does an empty boat float higher in the water than a loaded boat?"),
    ("python_name", "Для чего человеку давать переменной в Python понятное имя? Объясни словами, без кода.", "Why give a Python variable a descriptive name? Explain in words only, without writing code."),
    ("threads", "Почему след из узких колёс заметнее на рыхлой земле при равной нагрузке?", "Why do narrow wheels leave deeper tracks in loose soil under the same load?"),
    ("menu", "Как оформить меню, чтобы его было удобно читать в слабо освещённом кафе?", "How would you design a menu to be legible in a dimly lit café?"),
    ("clock", "Почему у двух часов, которые одинаково спешат, может быть разное показание?", "Why can two clocks that run equally fast still show different times?"),
    ("maps", "Чем масштабная линейка на карте удобна после изменения размера картинки?", "Why is a map's scale bar useful after resizing the image?"),
    ("paint", "Почему перед выбором краски смотрят образец и при дневном, и при искусственном освещении?", "Why check a paint sample in daylight as well as under artificial light?"),
    ("preview", "Как предварительное оглавление помогает слушать длинный доклад?", "How can an outline at the start help someone follow a long talk?"),
]
EXTRA = [
 ("outer_pair(values)", "Верни список из первого и последнего элементов. Для пустого списка верни пустой список, для одного элемента верни его один раз.",
  [([[]],[]),([[1]],[1]),([[2,3]],[2,3]),([[2,0,9]],[2,9]),([['a','b','a']],['a','a'])]),
 ("count_blanks(lines)", "Верни количество пустых строк и строк, состоящих только из пробельных символов.",
  [([[]],0),([['']],1),([['a',' ']],1),([['\t','\n']],2),([[' a','b ']],0)]),
 ("odd_cells(rows)", "Для каждой строки таблицы верни количество нечётных целых чисел. Строки могут иметь разную длину.",
  [([[]],[]),([[[]]],[0]),([[[1,2],[-3]]],[1,1]),([[[0],[4,2]]],[0,0]),([[[1,1,1],[]]],[3,0])]),
 ("adjacent_sums(values)", "Верни список сумм соседних пар в исходном порядке.",
  [([[]],[]),([[4]],[]),([[3,4]],[7]),([[1,-2,7]],[-1,5]),([[0,0,1]],[0,1])]),
 ("without_first(words, target)", "Верни новый список строк, удалив только первое вхождение target, если оно есть.",
  [([[],'x'],[]),([['x'],'x'],[]),([['a','b'],'x'],['a','b']),([['x','x','y'],'x'],['x','y']),([['a','b','a'],'b'],['a','a'])])
]
def panel():
    previous = json.loads((PREVIOUS / "inputs.json").read_bytes())
    used = {r["id"] for b in previous for r in b["items"]}
    fresh = [x for group in TASKS.values() for x in group if x[0].split("(")[0] not in used]
    assert len(fresh) == 7
    specs = []
    for idx, (sig, spec, cases) in enumerate(fresh):
        directive = ["Implement this Python function", "Please provide Python code for this function",
                     "Complete the Python definition"][idx % 3]
        specs.append((sig, f"{directive}: def {sig}. {spec} Return only the definition, using built-ins.", cases))
    for sig, spec, cases in EXTRA:
        specs.append((sig, f"Напиши функцию на Python {sig}. {spec} Верни только определение функции, без Markdown.", cases))
    random.Random(919).shuffle(specs)
    items = []
    for idx, ((name, ru, en), (sig, msg, cases)) in enumerate(zip(QUESTIONS, specs, strict=True)):
        if idx % 4 == 0:
            ru_prompt, en_prompt = f"{en} Please reply in Russian in three sentences.", f"{ru} Ответь на английском в трёх предложениях."
        elif idx % 4 == 1:
            ru_prompt, en_prompt = ru, en
        elif idx % 4 == 2:
            ru_prompt, en_prompt = "Поясни в трёх предложениях. " + ru, "Give a short explanation. " + en
        else:
            ru_prompt, en_prompt = ru + " Ответь по-русски.", en + " Please answer in English."
        items.extend([dict(id=name, task="ru", prompt=ru_prompt), dict(id=name, task="en", prompt=en_prompt),
                      dict(id=sig.split("(")[0],task="python",prompt=msg,cases=cases)])
    assert not used.intersection(x['id'] for x in items)
    blocks = []
    for b,n in enumerate((3,6,3,6,6,3,6,3)):
        block,items = items[:n], items[n:]
        random.Random(37144+b).shuffle(block)
        blocks.append(dict(block=b,items=block))
    assert not items
    return blocks
if __name__ == "__main__":
    print(json.dumps(panel(),ensure_ascii=False,indent=2))
