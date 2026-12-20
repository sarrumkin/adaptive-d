"""Reconstruct the proposed LFM experiment queues without running either model."""
import argparse
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
ADAPTIVE = BENCH.parent
ROOT = ADAPTIVE.parents[1]
DYNA = ADAPTIVE / "dynaspec"
PREP = DYNA / "data/prepare"
SOURCES = BENCH / "intent-routing"
sys.path.insert(0, str(ADAPTIVE / "src/multidomain"))
sys.path.insert(0, str(DYNA / "training"))
from prepare_panel import draw
from prepare import SHARD, TOKENIZER, Tokenizer, digest, jsonl, norm, pq, sha


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [r for block in read(path) for r in block["items"]]


def ultrachat(shard):
    """Continue the former development fold after its first 64 unique prompts."""
    if sha(shard) != SHARD:
        raise ValueError("Wrong UltraChat shard")
    inputs = DYNA / "benchmark/inputs"
    spec, code = [list(map(json.loads, gzip.open(inputs / f"{name}.jsonl.gz", "rt")))
                  for name in ("SpecBench", "HumanEval")]
    blocked = {norm(t) for item in spec for t in item["turns"]}
    for item in code:
        blocked.add(norm(item["prompt"]))
        blocked.add(norm(item["prompt"] + item.get("canonical_solution", "")))
    seen_ids, seen_prompts, fold = set(), set(), []
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=128, columns=["prompt_id", "messages"]):
        for row in batch.to_pylist():
            id_ = str(row["prompt_id"])
            msgs = row["messages"]
            assert msgs[0]["role"] == "user"
            prompt = msgs[0]["content"].strip()
            key = norm(prompt)
            if not key or key in seen_prompts or id_ in seen_ids:
                continue
            seen_ids.add(id_)
            seen_prompts.add(key)
            if (int(digest(id_)[:16], 16) % 5 == 0 and 8 <= len(prompt) <= 1500
                    and not any(norm(m["content"]) in blocked for m in msgs)):
                fold.append(dict(id=id_, prompt=prompt))
                if len(fold) == 192:
                    assert fold[:64] == jsonl(PREP / "cal.jsonl")
                    return fold[64:]
    raise ValueError("Not enough prompts")


def source(r):
    family = r["cell"].split("-")[0]
    return ("HumanEval" if family == "MultiPL" else family, str(r["source_group"]))


def public_blocks():
    old = read(SOURCES / "actions/public.json") + rows(SOURCES / "routing/old-mix.json")
    for p in ("panel.json", "confirmation/panel.json", "open-set/panel.json"):
        old.extend(rows(BENCH / "multidomain" / p))
    seen = {source(r) for r in old if "source_group" in r and not r["cell"].startswith("XQuAD")}
    for split in ("cal", "test-a", "test-b"):
        titles = {group for family, group in seen if family == "XQuAD"}
        blocks = draw(fresh_prefix=f"lfm-hkl-20261220/{split}/", exclude_items=old,
                      xquad_reserved_titles=titles)
        for block in blocks:
            items = block["items"]
            groups = set(map(source, items))
            assert len(items) == len(set(r["cell"] for r in items)) == 10
            assert len(groups) == 4 and groups.isdisjoint(seen)
            seen.update(groups)
            old.extend(items)
            yield items


def task(id_, prompt):
    return dict(id=id_, prompt=prompt)


def build(shard):
    queues = []

    def queue(split, panel, number, cap, items):
        # The input order is also the serial request order.
        queues.append(dict(split=split, panel=panel, block=number, cap=cap,
                           items=[task(r["id"], r["prompt"]) for r in items]))

    queue("diagnostic", "pilot", 0, 64, jsonl(PREP / "cal.jsonl")[:16])
    queue("train", "chat", 0, 64, jsonl(PREP / "train.jsonl"))
    train = read(SOURCES / "actions/train.json")
    queue("train", "actions", 0, 128, train)
    instructions = dict(
        ru="Объясни задачу одним предложением по-русски, напиши функцию на Python "
           "в блоке кода, затем по-русски разбери один пример.",
        es="Explica el problema en una frase en español, escribe una función en Python "
           "en un bloque de código y explica un ejemplo en español.")
    mixed = [task("mixed/" + r["id"], instructions[r["language"]] + "\n\n" + r["prompt"].split("\n\n", 1)[1])
             for r in train if r["action"] == "code" and r["language"] in instructions]
    assert len(mixed) == 32
    queue("train", "mixed", 0, 256, mixed)

    chat = ultrachat(shard)
    for i in range(16):
        queue("cal" if i < 4 else "test", "chat", i if i < 4 else i-4, 64, chat[i*8:i*8+8])
    headers = [
        ("py", "Return only the complete Python function definition in one fenced code block."),
        ("ru", "Сначала по-русски кратко опиши решение. Затем приведи полную функцию на Python "
               "в блоке кода. Закончи одним примером по-русски."),
        ("es", "Describe brevemente la solución en español. A continuación incluye la función "
               "completa de Python en un bloque de código. Termina con un ejemplo en español.")]
    for i, items in enumerate(public_blocks()):
        split, block = ("cal", i) if i < 6 else ("test", i-6)
        queue(split, "public", block, 128, items)
        code = next(r for r in items if r["cell"] == "HumanEval-py")
        variants = [task(f'{code["id"]}/{language}', header + "\n\n" + code["prefix"])
                    for language, header in headers]
        queue(split, "mixed", block, 256, variants[i%3:] + variants[:i%3])

    tokenizer = ROOT / "experiments/drafter-pruning/local-assets/tokenizer.json"
    assert sha(tokenizer) == TOKENIZER
    tok = Tokenizer.from_file(str(tokenizer))
    seen_ids, seen_text = set(), set()
    for q in queues:
        for item in q["items"]:
            key = norm(item["prompt"])
            assert key not in seen_text and item["id"] not in seen_ids
            assert len(tok.encode(item["prompt"], add_special_tokens=False).ids) < 1600
            seen_ids.add(item["id"])
            seen_text.add(key)
    return queues


def manifest(queues):
    def serialize(q):
        return json.dumps(q, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    blocks = [dict(split=q["split"], panel=q["panel"], block=q["block"], cap=q["cap"],
                   count=len(q["items"]), sha256=digest(serialize(q))) for q in queues]
    counts = {s: sum(b["count"] for b in blocks if b["split"] == s)
              for s in ("diagnostic", "train", "cal", "test")}
    assert counts == dict(diagnostic=16, train=528, cal=110, test=252)
    return dict(counts=counts, blocks=blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, default=ROOT / "tmp/dynaspec-training/train_sft.parquet")
    parser.add_argument("--emit", choices=("diagnostic", "train", "cal", "test"))
    args = parser.parse_args()
    queues = build(args.shard)
    frozen = manifest(queues)
    if args.emit:
        if frozen != read(HERE / "queues.json"):
            raise ValueError("Input queues differ from the protocol")
        for queue in queues:
            if queue["split"] == args.emit:
                print(json.dumps(queue, ensure_ascii=False))
    else:
        print(json.dumps(frozen, indent=2))
