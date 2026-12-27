"""Construct the multilingual panel and independent vocabulary counts. No inference."""
import argparse
import csv
import gzip
import hashlib
import json
import random
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from fetch import sha, fetch

ROOT = Path(__file__).resolve().parents[1]
LANG = ("eng_Latn", "rus_Cyrl", "spa_Latn", "deu_Latn", "jpn_Jpan")
SPLITS = (("train", 24), ("cal", 6), ("test", 12))
N = sum(size for _, size in SPLITS)
SEED = 20261227
V = 151936


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def canonical(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def order(name, keys):
    return sorted(keys, key=lambda x: digest(f"{SEED}/{name}/{x}"))


def render(prompt):
    # Qwen3 chat template with one user turn and enable_thinking=false.
    return ("<|im_start|>user\n" + prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def flores(files, split):
    with tarfile.open(files / "flores.tgz") as archive:
        def lines(name):
            path = "./flores200_dataset/" + name
            return archive.extractfile(path).read().decode().splitlines()
        meta = list(csv.DictReader(lines(f"metadata_{split}.tsv"), delimiter="\t"))
        corpus = [lines(f"{split}/{lang}.{split}") for lang in LANG]
        assert all(len(seq) == len(meta) for seq in corpus)
        return [r["URL"] for r in meta], corpus


def question_map(files, lang):
    articles = json.loads((files / f"xquad.{lang}.json").read_bytes())["data"]
    return {q["id"]: (a["title"], p["context"], q["question"], [x["text"] for x in q["answers"]])
            for a in articles for p in a["paragraphs"] for q in p["qas"]}


def cluster(block):
    """Five waves of six articles. Different mode rotations for one article."""
    return (block % 6 + block // 6) % 6


def extra_questions(maps, tokenizer, titles):
    assert len(titles) == len(set(titles)) == 6
    by_article = {title: [] for title in titles}
    seen = set()
    for key in order("xquad", maps[0].keys() & maps[1].keys()):
        title = maps[0][key][0]
        assert title == maps[1][key][0]
        if title not in by_article:
            continue
        texts = [m[key][1] for m in maps]
        if seen.intersection(map(canonical, texts)):
            continue
        if max(len(tokenizer.encode(t).ids) for t in texts) > 1200:
            continue
        by_article[title].append(key)
        seen.update(map(canonical, texts))
    assert all(len(qs) >= 5 for qs in by_article.values())
    return [by_article[titles[cluster(b)]][b // 6] for b in range(30)]


def cases(files, tokenizer, replication=False):
    """Reserve the initial 42 groups first. Never split translations across partitions."""
    urls, corpus = flores(files, "devtest")
    passages, used = [], set()
    for i in order("flores", range(len(urls) - 1)):
        url = urls[i]
        if not url or url in used or url != urls[i + 1]:
            continue
        passage = [" ".join(x[i:i + 2]) for x in corpus[:4]]
        if all(45 <= len(s) <= 1000 for s in passage):
            passages.append((i, url, passage))
            used.add(url)
    maps = [question_map(files, lang) for lang in ("ru", "de")]
    questions, titles = [], set()
    for key in order("xquad", maps[0].keys() & maps[1].keys()):
        title = maps[0][key][0]
        if title in titles:
            continue
        if max(len(tokenizer.encode(m[key][1]).ids) for m in maps) > 1200:
            continue
        titles.add(title)
        questions.append(key)
    math = {lang: list(csv.reader((files / f"mgsm_{lang}.tsv").read_text().splitlines(),
                                  delimiter="\t")) for lang in ("ru", "es", "ja")}
    assert {len(rows) for rows in math.values()} == {250}
    nums = order("mgsm", range(250))
    py = {int(r["task_id"].split("/")[-1]): r
          for r in map(json.loads, gzip.open(files / "HumanEval.jsonl.gz", "rt"))}
    js = {int(r["name"].split("_")[1]): r for r in pq.read_table(
        files / "humaneval-js.parquet", columns=["name", "prompt"]).to_pylist()}
    codes = order("code", py.keys() & js.keys())
    assert min(map(len, (passages, questions, nums, codes))) >= N
    if replication:
        questions = extra_questions(maps, tokenizer, [maps[0][k][0] for k in questions[N:]])
        passages, nums, codes = passages[N:], nums[N:], codes[N:]
    for b in range(30 if replication else N):
        rows = []

        def put(family, cell, source, group, prompt, reference=None):
            rows.append(dict(family=family, cell=cell, id=f"{cell}/{source}",
                             group=str(group), prompt=prompt, reference=reference))

        idx, url, text = passages[b]
        for j, (pair, header) in enumerate((
            ("en-ru", "Переведи на русский. Верни только перевод."),
            ("ru-es", "Traduce al español. Devuelve solo la traducción."),
            ("es-de", "Übersetze ins Deutsche. Gib nur die Übersetzung aus."),
        )):
            put("translation", "flores-" + pair, idx + 1, url, header + "\n\n" + text[j], text[j + 1])
        qid = questions[b]
        for mapping, lang, header in zip(maps, ("ru", "de"), (
            "Ответь на вопрос короткой фразой из текста.",
            "Antworte mit einer kurzen Textstelle aus dem Absatz.",
        )):
            _, context, query, refs = mapping[qid]
            put("qa", "xquad-" + lang, qid, maps[0][qid][0],
                f"{header}\n\n{context}\n\n{query}", refs)
            rows[-1]["context_sha256"] = digest(canonical(context))
        i = nums[b]
        for lang, header in (("ru", "Реши задачу кратко. В конце укажи числовой ответ."),
                             ("es", "Resuelve brevemente y termina con el resultado numérico."),
                             ("ja", "簡潔に解き方を説明し、最後に答えを数字で書いてください。")):
            query, ref = math[lang][i]
            put("math", "mgsm-" + lang, i + 1, i + 1, header + "\n\n" + query, ref)
        code = codes[b]
        for data, lang, cell in ((py, "Python", "humaneval-py"), (js, "JavaScript", "multiple-js")):
            header = f"Implement this {lang} function. Return the complete function only, with no explanation."
            put("code", cell, code, code, header + "\n\n" + data[code]["prompt"])
        random.Random(SEED + b + (N if replication else 0)).shuffle(rows)
        yield rows


def write_panel(files, tok, dest, replication=False):
    pool = cases(files, tok, replication)
    blocked, seen, groups = set(), set(), set()
    lines = ["split\tblock\tposition\tfamily\tid\tgroup_sha256\tprompt_sha256\tinput_tokens\tids_sha256"]
    if replication:
        lines[0] += "\tcluster\tcontext_sha256"
    for part, count in ((("replication", 30),) if replication else SPLITS):
        prompts, refs = [], {}
        for block in range(count):
            cases_b = next(pool)
            sources = {(r["family"], r["group"]) for r in cases_b}
            assert len(sources) == 4 and len(cases_b) == 10
            assert all(replication and family == "qa" for family, _ in sources.intersection(groups))
            groups.update(sources)
            for pos, r in enumerate(cases_b):
                prompt = r["prompt"]
                assert canonical(prompt) not in seen
                seen.add(canonical(prompt))
                blocked.update((canonical(prompt), canonical(prompt.split("\n\n", 1)[-1])))
                ids = tok.encode(render(prompt), add_special_tokens=False).ids
                assert len(ids) + 128 + 9 <= 2048 and ids[0] == 151644
                token_sha = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
                fields = [part, block, pos, r["family"], r["id"], digest(r["group"]),
                          digest(prompt), len(ids), token_sha]
                if replication:
                    fields.extend([cluster(block), r.get("context_sha256", "-")])
                lines.append("\t".join(map(str, fields)))
                prompts.append(dict(block=block, position=pos, id=r["id"], family=r["family"],
                                    prompt=prompt, tokens=ids))
                refs[r["id"]] = r["reference"]
        for name, data in ((part, prompts), (part + "-refs", refs)):
            (dest / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False) + "\n")
        print(part, len(prompts), "max. input", max(len(r['tokens']) for r in prompts))
    (dest / ("replication.tsv" if replication else "panel.tsv")).write_text("\n".join(lines) + "\n")
    return blocked, {key for family, key in groups if family == "translation"}


def rank_vocab(files, tok, blocked, reserved, dest):
    counts = Counter()

    def include(text):
        counts.update(tok.encode(text, add_special_tokens=False).ids)

    chats = 0
    data = pq.ParquetFile(files / "ultrachat.parquet")
    for batch in data.iter_batches(batch_size=64, columns=["messages"], use_threads=False):
        for row in batch.to_pylist():
            texts = [m["content"] for m in row["messages"]]
            if any(canonical(x) in blocked for x in texts):
                continue
            for text in texts:
                include(text)
            chats += 1
            if chats == 4096:
                break
        if chats == 4096:
            break
    assert chats == 4096
    urls, corpus = flores(files, "dev")
    lines = 0
    for idx, url in enumerate(urls):
        if url in reserved:
            continue
        for seq in corpus:
            if canonical(seq[idx]) not in blocked:
                include(seq[idx])
                lines += 1
    special = sorted(t for t, obj in tok.get_added_tokens_decoder().items() if obj.special)
    rest = sorted(set(tok.get_vocab().values()) - set(special), key=lambda x: (-counts[x], x))
    ranked = special + rest
    assert max(ranked) < V and len(ranked) >= 32768
    path = dest / "shortlist.i32"
    np.asarray(ranked[:32768], dtype="<i4").tofile(path)
    print("counts", chats, lines, len(counts), sum(counts.values()), len(special), sha(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--panel-only", action="store_true")
    args = parser.parse_args()
    files, dest = args.work / "sources", args.work / "inputs"
    dest.mkdir(exist_ok=True, parents=True)
    spec = json.loads((ROOT / "data/sources.json").read_bytes())
    for name, entry in spec.items():
        if name == "ultrachat.parquet" and args.panel_only:
            continue
        if args.download:
            fetch(files, name, entry)
        if sha(files / name) != entry["sha256"]:
            raise ValueError(f"Incorrect source {name}")
    path = args.work / "models/tokenizer/tokenizer.json"
    assert sha(path) == json.loads((ROOT / "models.json").read_bytes())["tokenizer/tokenizer.json"]["sha256"]
    tok = Tokenizer.from_file(str(path))
    blocked, urls = write_panel(files, tok, dest)
    extra, more_urls = write_panel(files, tok, dest, replication=True)
    assert blocked.isdisjoint(extra) and urls.isdisjoint(more_urls)
    from evidence import check_replication
    check_replication(dest)
    if not args.panel_only:
        rank_vocab(files, tok, blocked | extra, urls | more_urls, dest)
    for name in ("panel.tsv", "replication.tsv", "shortlist.i32"):
        check = ROOT / "data" / name
        if check.exists() and (name.endswith(".tsv") or not args.panel_only):
            assert sha(check) == sha(dest / name), f"Manifest mismatch: {name}"


if __name__ == "__main__":
    main()
