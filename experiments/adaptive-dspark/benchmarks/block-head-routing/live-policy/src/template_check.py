"""Paired development probe. Preserve every response even when it fails its instruction."""
import json
import time
from common import emit, sha, write
from native import check_assets, guard, rest, tokenize
from transport import generate, server

EXAMPLES = [
    ("Ответь только числом.\n\nВ вазе было 18 яблок. Съели 7. Сколько осталось?", "11"),
    ("Give just the number.\n\nFour boxes each contain 13 pencils. How many pencils in total?", "52"),
    ("Responde solo con el número.\n\nEn el tren hay 47 personas y bajan 12. ¿Cuántas quedan?", "35"),
    ("数字だけで答えてください。\n\n1箱に鉛筆が8本入っています。6箱で何本ですか？", "48"),
    ("Ответь только именем.\n\nИгорь пришёл последним. До него пришли Ольга и Алла. Кто пришёл последним?", "Игорь"),
    ("Antworte nur mit dem Namen.\n\nDie Siegerin des Rennens heißt Karin. Wer hat gewonnen?", "Karin"),
    ("Return only the printed integer.\n\nprint(sum([6, 9, 12]))", "27"),
    ("Copy only the identifier between brackets, without the brackets.\n\n[tag_452_R]", "tag_452_R"),
]


def run(root, out, cfg):
    exe, target, stock = check_assets(root, cfg, "dynaspec-live-build")
    emit("inputs", 0, 32, "requests")
    rows = []
    with (out/"answers.jsonl").open("x", buffering=1) as stream:
        for mode, draft in (("ar", None), ("stock", stock)):
            guard(out)
            t = time.monotonic()
            with server(exe, target, draft, out/(mode+".log"), depth=4, trace=True,
                        extra_args=("--load-mode", "none"),
                        extra_env={"LLAMA_DSPARK_NATIVE_D2T": "0"}) as api:
                generate(api, tokenize(api, "List five birds."), 24)
                rest(t, cfg["active_fraction"])
                for i, (prompt, gold) in enumerate(EXAMPLES):
                    ids = tokenize(api, prompt)
                    assert ids[0] == 124899 and ids[-1] == 124901
                    for bos in ((0, 1) if i % 2 == 0 else (1, 0)):
                        guard(out)
                        t = time.monotonic()
                        inp = [124894]*bos + ids + [124902, 8]
                        a = generate(api, inp, 96)
                        hit = a["text"].split("</think>")[-1].strip() == gold
                        row = dict(i=i, mode=mode, bos=bos, prompt=prompt, ids=inp, gold=gold, hit=hit, **a)
                        rows.append(row)
                        stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                        emit("inputs", len(rows), 32, "requests", correct=sum(r["hit"] for r in rows))
                        rest(t, cfg["active_fraction"])
    result = {}
    for mode in ("ar", "stock"):
        for bos in (0, 1):
            s = [r for r in rows if (r["mode"], r["bos"]) == (mode, bos)]
            assert len(s) == 8
            result[mode+str(bos)] = dict(hits=sum(r["hit"] for r in s),
                decode_tps=1000*sum(len(r["tokens"])-1 for r in s)/sum(r["timings"]["predicted_ms"] for r in s))
    assert all(a["ids"] == b["ids"] for a,b in zip(rows[:16], rows[16:]))
    result["different"] = sum((a["tokens"],a["native_stop"])!=(b["tokens"],b["native_stop"])
                             for a,b in zip(rows[:16],rows[16:]))
    result["sha256"] = sha(out/"answers.jsonl")
    write(out/"inputs-summary.json", result)
    print("FINAL inputs", json.dumps(result))
