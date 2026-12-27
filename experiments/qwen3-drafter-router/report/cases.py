"""A complete eleven-round example from the held-out development trace."""
import sys
from pathlib import Path
from layout import GREEN, LEFT, BOLD, num

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit import accepted_per_round, events_for, tag
from evidence import DATA, read, rows_for
from traces import HEADS


def worked(p):
    rows = rows_for("validation")
    ar, sample = [r for r in rows if r["id"] == "dev/2"]
    assert sample["mode"] == "adaptive" and sample["tokens"] == ar["tokens"]
    assert sample["stop"] == ar["stop"] == "eos"
    assert read(DATA / "validation/dev.json")[2]["prompt"].startswith(
        "Write a Python function that adds up all the odd integers")
    assert sample["tokens"] == [73594, 12669, 198, 750, 2629, 74668, 4042, 67592, 46046, 982, 262,
                                470, 2629, 8068, 369, 1629, 304, 18845, 421, 1629, 1018, 220, 17,
                                961, 220, 15, 340, 73594, 151645]
    tape = events_for("validation")[tag(sample)]
    ev = tape[tape["request"] == sample["position"]+1]
    fragments = ["\x60\x60\x60", "sum", "_int", "return", "sum", "(num", "num", "lst", "2", "!=", "0"]
    counts = accepted_per_round(ev, sample)
    assert len(ev) == len(fragments) == 11
    assert counts.tolist() == [3, 1, 4, 0, 0, 1, 1, 4, 0, 1, 2]
    items = [[str(i+1), fragments[i], *[num(x) for x in e["score"]],
              num(HEADS[e["chosen"]], 0), str(n)] for i, (e, n) in enumerate(zip(ev, counts))]
    p.begin("Пример генерации", "Один ответ, одиннадцать решений")
    p.p("На отладочном запросе dev/2 нужно написать функцию Python для суммы нечётных чисел. "
        "Обычная генерация и роутер вернули одни и те же 29 ID с учётом разметки и EOS. "
        "Этот пример отделён от тестовых замеров.", 13, 17)
    p.text(LEFT+12, p.y+14, "def sum_odd_integers(lst):", 12.2, BOLD, GREEN)
    p.text(LEFT+31, p.y+31, "return sum(num for num in lst if num % 2 != 0)", 12.2, BOLD, GREEN)
    p.rect(LEFT, p.y+2, 2.4, 32, GREEN)
    p.y += 46
    p.h("Три прогноза и один вычисленный черновик")
    p.table(["Раунд", "После", "4 096", "32 768", "151 936", "Выбрано", "Принято"], items,
            [53, 78, 71, 72, 76, 80, 68], height=20.8, size=11, align="llrrrrr", accents=(2, 3, 7, 8))
    p.note("«После» показывает последний известный токен без внешних пробелов. Три средних "
           "столбца — прогнозы в токенах за секунду. В последнем столбце число принятых ID "
           "черновика, без собственного токена Qwen. На каждом раунде вычислен только выбранный вариант.")
    p.h("Почему прогноз не гарантирует совпадения")
    p.p("В третьем раунде модель уже написала начало имени функции sum_odd_int. Для "
        "окончания имени и сигнатуры сеть выбрала полный словарь. Все четыре предложения "
        "совпали с продолжением Qwen. После return сеть выбрала малый словарь. Черновик "
        "начинался с нуля, а Qwen выбрала sum. Ответ продолжился с токена цели.")
    p.p("В восьмом раунде словарь 32 768 предложил начало условия «if num %». Цель приняла "
        "четыре ID и выдала цифру 2. В следующем раунде словарь остался тем же, но сравнение "
        "с единицей было отвергнуто. В ответ попало условие «!= 0».")
    p.callout("Один и тот же словарь может дать четыре принятых токена или ни одного. "
              "Ценность правила выбора проверяется по общей скорости серии ответов.")
    p.end()
