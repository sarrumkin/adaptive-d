"""Descriptive block bootstrap for a single complete pass, including interrupted runs."""
import argparse
import gzip
import json
from pathlib import Path
import shutil

from ..comparisons import paired, resample, SEED, RESAMPLES
from ..design import read, save, sha
from ..engine import tps
from .analyze import check_response
from .design import METHODS, schedule
from .panel import BLOCKS, INDEX, PANELS, index, in_panel
from .replication import LFM_METHODS
from .results import LABELS, PANELS as NAMES, decimal, percent, task_count


def analyze_pass(rows, methods, panel, rep):
    expected = ((job, item) for job in schedule(methods) if job[1] == rep
                for item in panel if int(item["block"]) == job[2])
    for row, (job, item) in zip(rows, expected, strict=True):
        check_response(row)
        assert tuple(row[k] for k in ("split", "rep", "block", "mode")) == job
        assert (row["id"], row["position"], row["timings"]["prompt_n"]) == (
            item["id"], int(item["position"]), int(item["input_tokens"]))
    assert len(rows) == len(methods) * 164
    draws = resample(BLOCKS)
    result = {}
    for name in PANELS:
        ids = {p["id"] for p in panel if in_panel(p["history"], name)}
        groups = {m: [r for r in rows if r["mode"] == m and r["id"] in ids] for m in methods}
        ar = {r["id"]: r for r in groups["ar"]}
        summary = {}
        for m, g in groups.items():
            summary[m] = dict(tps=tps(g), limit=sum(r["stop"] == "limit" for r in g),
                              mismatched_ids=sum(r["tokens"] != ar[r["id"]]["tokens"] for r in g),
                              mismatched_stops=sum(r["stop"] != ar[r["id"]]["stop"] for r in g))
        result[name] = dict(tasks=len(ids), methods=summary,
                            contrasts={m: paired(groups["round"], g, draws)
                                       for m, g in groups.items() if m != "round"})
    return result


def describe(folder, number, dest):
    state = read(folder / "provenance.json")
    assert state["index_sha256"] == sha(INDEX) and number in (1, 2)
    methods, panel = METHODS, index()
    if (folder / "lfm-panel.json").exists():
        methods, panel = LFM_METHODS, read(folder / "lfm-panel.json")
    assert list(methods) == state["methods"]
    path = folder / "responses.jsonl.gz"
    lines = gzip.open(path, "rt") if path.exists() else (folder / "responses.jsonl").open()
    with lines:
        rows = [r for r in (json.loads(s) for s in lines if s.endswith("\n")) if r["rep"] == number - 1]
    result = analyze_pass(rows, methods, panel, number - 1)
    output = [f"# HumanEval Python · {state['model']} · проход {number}", "",
              f"Отдельная оценка по одному проходу. ORX `{state['run']}`, коммит `{state['revision']}`. "
              "Основной протокол требует объединить оба прохода. Здесь интервалы описательные, "
              f"с повторной выборкой {BLOCKS} блоков, {RESAMPLES} повторов, seed {SEED}. "
              "Положительная разница означает, что Round быстрее.", ""]
    for name, group in result.items():
        output += [f"## {NAMES[name]} · {task_count(group['tasks'])}", "",
                   "| Метод | Токенов/с | Разница Round | Парный 95% интервал | По лимиту | Различия с AR, ID / стоп |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for m, stat in sorted(group["methods"].items(), key=lambda item: -item[1]["tps"]):
            c = group["contrasts"].get(m)
            effect = f"{percent(c['delta_pct'])} | " + " … ".join(map(percent, c["ci95_pct"])) if c else "— | —"
            output.append(f"| {LABELS[m]} | {decimal(stat['tps'])} | {effect} | {stat['limit']} | "
                          f"{stat['mismatched_ids']} / {stat['mismatched_stops']} |")
        output.append("")
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve() != folder.resolve():
        if (dest / "responses.jsonl.gz").exists():
            raise FileExistsError("Use a separate output directory for each pass")
        with gzip.open(dest / "responses.jsonl.gz", "wt") as stream:
            for r in rows:
                print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=stream)
        for name in ("provenance.json", "lfm-panel.json"):
            if (folder / name).exists():
                shutil.copyfile(folder / name, dest / name)
    save(dest / f"pass-{number}.json", result)
    (dest / f"pass-{number}.md").write_text("\n".join(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("number", type=int, choices=[1, 2])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    describe(args.folder, args.number, args.dest)
