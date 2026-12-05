"""One-request CPU screening of code generation, math solving and other intents."""
import argparse
import csv
import hashlib
import json
import platform
import re
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer

LABELS = ("code", "math", "other")
CATEGORIES = ("coding", "agentic", "math", "knowledge", "long_context", "tool_use",
              "design", "summarisation", "general")
HYPOTHESES = (
    "The user wants the answer to include a working program, function or code implementation.",
    "The user wants to solve a mathematics problem and obtain a number, calculation or proof.",
    "The user wants some other kind of response such as a translation, a factual answer, an explanation of existing text or code, or a written message.",
)
PROSE = re.compile(r"translat|tradu[cz]|перев[ео]д|перевести|rephrase|перепиш|reformul|überset|翻訳")
CODE = re.compile(r"implement|write.{0,60}(?:code|function|program)|(?:python|javascript) function|fill in the body|def \w+\(|(?:функци|реализаци|скрипт)|(?:función|implementación)")
EXPLAIN = re.compile(r"explain|объясн|explica")
MATH = re.compile(r"calculat|how (?:many|much)|find the|solve|prove|what is the (?:sum|product)|вычисл|сколько|найди|реши|докаж|цифр|числом|calcula|cuánt[oa]|resuelve|halla|demuestra|numéric|計算|数値")


def rules(prompt):
    instruction = prompt.split("\n\n", 1)[0].casefold()
    if PROSE.search(instruction):
        return "other"
    if CODE.search(instruction) and not EXPLAIN.search(instruction):
        return "code"
    return "math" if MATH.search(instruction) else "other"


def load_model(mode, assets):
    if mode == "rules":
        return rules
    tokenizer = Tokenizer.from_file(str(assets / mode / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(512, strategy="only_second" if mode == "s1" else "only_first")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(assets / mode / "model.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    input_names = {item.name for item in session.get_inputs()}
    if mode == "nli":
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def predict(prompt):
        if mode == "s1":
            encodings = [tokenizer.encode("(new conversation)", prompt)]
        else:
            encodings = tokenizer.encode_batch([(prompt, hypothesis) for hypothesis in HYPOTHESES])
        features = {}
        for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                           ("token_type_ids", "type_ids")):
            if name in input_names:
                features[name] = np.asarray([getattr(e, attr) for e in encodings], dtype=np.int64)
        logits = session.run(None, features)[0]
        if mode == "nli":
            return LABELS[int(logits[:, 0].argmax())]
        category = CATEGORIES[int(logits[0].argmax())]
        return {"coding": "code", "math": "math"}.get(category, "other")
    return predict


def load_items(panel, contrast):
    items = []
    for block in json.loads(panel.read_bytes()):
        for row in block["items"]:
            cell = row["cell"]
            if cell.startswith("probe-"):
                continue
            family = cell.split("-")[0]
            label = {"HumanEval": "code", "MultiPL": "code", "MGSM": "math",
                     "FLORES": "other", "XQuAD": "other"}[family]
            items.append(("public", row["id"], str(block["block"]), label, row["prompt"]))
    with contrast.open() as stream:
        for i, row in enumerate(csv.DictReader(stream, delimiter="\t")):
            for lang in ("ru", "es", "en"):
                items.append(("contrast", f"{row['group']}/{i}/{lang}", row["group"],
                              row["label"], row[lang]))
    return items


def summarize(rows):
    result = {}
    for panel in ("public", "contrast"):
        part = [r for r in rows if r["panel"] == panel]
        f1, confusion = [], {}
        for label in LABELS:
            counts = {p: sum(r["gold"] == label and r["pred"] == p for r in part) for p in LABELS}
            confusion[label] = counts
            f1.append(2 * counts[label] / (sum(counts.values()) + sum(r["pred"] == label for r in part)))
        ms = [statistics.median(r["ms"]) for r in part]
        result[panel] = {"n": len(part), "correct": sum(r["gold"] == r["pred"] for r in part),
                         "macro_f1": statistics.mean(f1), "confusion": confusion,
                         "p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}
    return result


def event(**fields):
    print("::orx:: " + json.dumps(fields), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("rules", "s1", "nli"))
    parser.add_argument("assets", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    event(phase="load")
    assert hashlib.sha256(args.panel.read_bytes()).hexdigest() == "817e487fac0e96c4a22a53d4e1382cfc46d5a6cdc33f5fa778cdf98bd735f7a1"
    if args.mode != "rules":
        model = json.loads((base / "models.json").read_bytes())[args.mode]
        for name, (_, expected) in model["files"].items():
            with (args.assets / args.mode / name).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    items = load_items(args.panel, base / "contrast.tsv")
    assert len(items) == len({row[1] for row in items}) == 96
    start = time.perf_counter()
    predict = load_model(args.mode, args.assets)
    load_s = time.perf_counter() - start
    predict("Describe a bicycle.")
    print("CONFIG", args.mode, platform.platform(), platform.python_version(),
          {"onnxruntime": ort.__version__, "tokenizers": tokenizers.__version__, "numpy": np.__version__},
          "CPU; public=60 contrast=36 repeats=3", flush=True)
    records = {}
    event(phase="classify", step=0, of=288, unit="requests")
    for repeat in range(3):
        for i, (panel, key, group, label, prompt) in enumerate(items, 1):
            start = time.perf_counter_ns()
            prediction = predict(prompt)
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            row = records.setdefault(key, dict(panel=panel, id=key, group=group, gold=label,
                                               pred=prediction, ms=[]))
            assert row["pred"] == prediction
            row["ms"].append(elapsed_ms)
            if i % 12 == 0:
                event(step=repeat * len(items) + i, of=288)
    rows = list(records.values())
    result = {"mode": args.mode, "load_s": load_s, **summarize(rows)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.mode}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("RESULT", json.dumps(result), flush=True)
    event(step=288, of=288, m={"macro_f1": result["contrast"]["macro_f1"],
                               "p95_ms": result["public"]["p95_ms"]})


if __name__ == "__main__":
    main()
