"""CPU-only mechanism audit of the frozen 16-task broad-native run.

Stage as run.py beside workspace.txt and analysis-config.json. The three
effective-ID JSON exports are the verified physical d2t lists; GGUF weights
are not opened. Prompt and completion text are never written to the result.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics


STUDY = Path("experiments/dspark-round-cost/lfm-llama-k3-training")
SOURCE_RUN = "cf3f5eb7-67d1-4b2d-8151-222a658280d9"
GAZETA_EXPORT = "f4b7484b-6a2d-43ac-b25e-8fb5fb3d87a5"
BROAD_EXPORT = "6f232e7f-a940-4877-ab4e-da022c90a839"
MODES = ("ar", "stock-k2", "stock-k3", "gazeta-8192-k2", "broad-8192-k2", "broad-16384-k2")
VOCABS = {"gazeta-8192-k2": (GAZETA_EXPORT, "freq-8192", "gazeta8192", 8192),
          "broad-8192-k2": (BROAD_EXPORT, "broad-8192", "broad8192", 8192),
          "broad-16384-k2": (BROAD_EXPORT, "broad-16384", "broad16384", 16384)}
DRAFT_ASSET = {"stock-k2": "stock", "stock-k3": "stock", "gazeta-8192-k2": "gazeta8192",
               "broad-8192-k2": "broad8192", "broad-16384-k2": "broad16384"}
EOS = {124895, 124900}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jsha(value):
    return sha(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def checked(root, pins, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts or str(relative) not in pins:
        raise ValueError(f"Unpinned or unsafe source: {relative}")
    data = (root / relative).read_bytes()
    if sha(data) != pins[str(relative)]:
        raise ValueError(f"Source SHA changed: {relative}")
    return data


def schedule():
    result = []
    for p, indices in ((0, range(16)), (1, range(15, -1, -1))):
        for index in indices:
            shift = index % len(MODES)
            order = MODES[shift:] + MODES[:shift]
            if p:
                order = tuple(reversed(order))
            result.extend((p, index, mode) for mode in order)
    return result


def load(root, manifest):
    pins = manifest["files"]
    if manifest["source_run"] != SOURCE_RUN or manifest.get("broad_export_run", BROAD_EXPORT) != BROAD_EXPORT:
        raise ValueError("Different frozen native or broad-export run")
    source = STUDY / "data" / SOURCE_RUN
    paths = {"environment": source / "environment.json", "rows": source / "test.jsonl",
             "prompts": source / "prompt-ids.json", "tasks": STUDY / "broad/inputs.json",
             "gazeta_summary": STUDY / "data" / GAZETA_EXPORT / "summary.json",
             "broad_summary": STUDY / "data" / BROAD_EXPORT / "summary.json"}
    for _, (run, name, _, _) in VOCABS.items():
        paths[name] = STUDY / "data" / run / f"{name}-ids.json"
    raw = {name: checked(root, pins, path) for name, path in paths.items()}
    env = json.loads(raw["environment"])
    cfg = env["config"]
    tasks = json.loads(raw["tasks"])["tasks"]
    prompts = json.loads(raw["prompts"])
    if (cfg["split"] != "test" or cfg["passes"] != 2 or cfg["cap"] != 256 or
            tuple(cfg["modes"]) != MODES or cfg["vocabulary_export_run"] != BROAD_EXPORT or
            cfg["inputs_sha256"] != pins[str(paths["tasks"])] or
            len(tasks) != 16 or len(prompts) != 16 or
            set(prompts) != {t["id"] for t in tasks}):
        raise ValueError("Frozen workload, task inventory, or input hash changed")
    vocab = {}
    exports = {GAZETA_EXPORT: json.loads(raw["gazeta_summary"]),
               BROAD_EXPORT: json.loads(raw["broad_summary"])}
    for mode, (run, name, asset, width) in VOCABS.items():
        export = exports[run]["models"][name]
        ids = json.loads(raw[name])["ids"]
        model = cfg["assets"][asset]
        if (export["effective_ids_sha256"] != pins[str(paths[name])] or
                export["sha256"] != model["sha256"] or
                Path(export["path"]) != Path(model["path"]) or
                not export["all_rows_verified"] or export["size"] != width or
                len(ids) != width or len(set(ids)) != width or
                any(type(t) is not int or not 0 <= t < 128000 for t in ids)):
            raise ValueError(f"Physical effective ID provenance changed: {mode}")
        vocab[mode] = set(ids)
    for task in tasks:
        item = prompts[task["id"]]
        ids = item["ids"]
        if (not ids or any(type(t) is not int or not 0 <= t < 128000 for t in ids) or
                item["ids_sha256"] != jsha(ids) or
                item["rendered_sha256"] != sha(item["prompt"].encode())):
            raise ValueError(f"Frozen prompt ID evidence changed: {task['id']}")
    lines = raw["rows"].splitlines()
    if len(lines) != 192 or not raw["rows"].endswith(b"\n"):
        raise ValueError("Expected 192 complete native rows")
    rows = [json.loads(line) for line in lines]
    by_key = {}
    for n, (row, (p, index, mode)) in enumerate(zip(rows, schedule()), 1):
        task = tasks[index]
        prompt = prompts[task["id"]]
        timings = row["timings"]
        tokens = row["tokens"]
        if ((row["pass"], row["index"], row["mode"]) != (p, index, mode) or
                row["task_id"] != task["id"] or row["family"] != task["family"] or
                row["group"] != task["group"] or
                row["prompt_ids_sha256"] != prompt["ids_sha256"] or
                row["prompt_rendered_sha256"] != prompt["rendered_sha256"] or
                row["prompt_source_sha256"] != task["prompt_sha256"] or
                row["target_sha256"] != cfg["target_sha256"] or
                row["draft_sha256"] != (None if mode == "ar" else
                    cfg["assets"][DRAFT_ASSET[mode]]["sha256"]) or
                row["prompt_length"] != len(prompt["ids"]) or
                timings["prompt_n"] != len(prompt["ids"]) or timings["cache_n"] != 0 or
                row["submitted"] != 1 or row["concurrent"] != 1 or
                not tokens or len(tokens) > 256 or
                any(type(t) is not int or not 0 <= t < 128000 for t in tokens) or
                any(t in EOS for t in tokens[:-1]) or
                row["content_tokens"] != len(tokens) - int(row["stop"] == "stop") or
                (row["stop"], row["native_stop"]) not in (("stop", "eos"), ("length", "limit")) or
                (tokens[-1] in EOS) != (row["stop"] == "stop") or
                (row["stop"] == "length" and len(tokens) != 256) or
                timings["predicted_n"] != len(tokens) or
                any(not isinstance(row[k], (int, float)) or not math.isfinite(row[k]) or row[k] < 0
                    for k in ("seconds", "accepted", "proposed")) or
                row["seconds"] == 0 or row["accepted"] > row["proposed"] or
                any(not isinstance(timings[k], (int, float)) or not math.isfinite(timings[k]) or timings[k] < 0
                    for k in ("prompt_ms", "predicted_ms"))):
            raise ValueError(f"Frozen row integrity failed at {n}")
        by_key[p, index, mode] = row
    for i in range(16):
        a, b = by_key[0, i, "ar"], by_key[1, i, "ar"]
        if (a["tokens"], a["stop"]) != (b["tokens"], b["stop"]):
            raise ValueError(f"AR repeat changed: {tasks[i]['id']}")
    exact = {mode: 0 for mode in MODES}
    for p in (0, 1):
        for i in range(16):
            ar = by_key[p, i, "ar"]
            for mode in MODES:
                row = by_key[p, i, mode]
                exact[mode] += (row["tokens"], row["stop"]) == (ar["tokens"], ar["stop"])
    if any(n != 32 for n in exact.values()):
        raise ValueError(f"Exact ID/stop mismatch against paired AR: {exact}")
    return cfg, tasks, prompts, rows, by_key, vocab, exact, paths, env


def coverage(reference, prompts, tasks, kept, indexes, late=False):
    positions = covered = prompted = 0
    missing_ids = set()
    prompt_missing_ids = set()
    tasks_with_prompted = 0
    windows = full_windows = prefix = hypothetical_prefix = window_positions = 0
    for index in indexes:
        ids = reference[index]
        prompt = set(prompts[tasks[index]["id"]]["ids"])
        found_task = False
        for position, token in enumerate(ids, 1):
            if late and position < 65:
                continue
            positions += 1
            if token in kept:
                covered += 1
            else:
                missing_ids.add(token)
                if token in prompt:
                    prompted += 1
                    prompt_missing_ids.add(token)
                    found_task = True
        if found_task:
            tasks_with_prompted += 1
        for start in range(1, len(ids), 2):
            if late and start + 1 < 65:
                continue
            block = ids[start:start+2]
            if not block:
                continue
            n = next((k for k, token in enumerate(block) if token not in kept), len(block))
            h = next((k for k, token in enumerate(block) if token not in kept and token not in prompt), len(block))
            windows += 1
            window_positions += len(block)
            full_windows += n == len(block)
            prefix += n
            hypothetical_prefix += h
    return {"tasks": len(indexes), "positions": positions, "covered": covered,
            "coverage": covered / positions if positions else None,
            "missing_positions": positions - covered,
            "missing_unique_ids": len(missing_ids),
            "missing_positions_found_in_prompt": prompted,
            "missing_unique_ids_found_in_prompt": len(prompt_missing_ids),
            "tasks_with_prompt_recovery": tasks_with_prompted,
            "hypothetical_covered_with_prompt": covered + prompted,
            "hypothetical_coverage_with_prompt": (covered + prompted) / positions if positions else None,
            "k2": {"windows": windows, "positions": window_positions,
                   "full_prefix_windows": full_windows, "prefix_ceiling": prefix,
                   "prefix_fraction": prefix / window_positions if window_positions else None,
                   "hypothetical_prefix_ceiling_with_prompt": hypothetical_prefix,
                   "hypothetical_prefix_fraction_with_prompt": hypothetical_prefix / window_positions if window_positions else None}}


def timing(group):
    seconds = [r["seconds"] for r in group]
    prefill = [r["timings"]["prompt_ms"] for r in group]
    decode = [r["timings"]["predicted_ms"] for r in group]
    accepted = sum(r["accepted"] for r in group)
    proposed = sum(r["proposed"] for r in group)
    return {"rows": len(group), "total_seconds": sum(seconds),
            "mean_seconds": statistics.mean(seconds), "median_seconds": statistics.median(seconds),
            "prefill_ms": sum(prefill), "decode_ms": sum(decode),
            "unattributed_wall_ms": sum(seconds) * 1000 - sum(prefill) - sum(decode),
            "accepted": accepted, "proposed": proposed,
            "acceptance_fraction": accepted / proposed if proposed else None,
            "stop_eos": sum(r["stop"] == "stop" for r in group)}


def summarize(cfg, tasks, prompts, by_key, vocab, exact):
    groups = {"all": list(range(16)),
              "russian_text": [i for i, t in enumerate(tasks) if t["family"] == "text_ru"],
              "other_families": [i for i, t in enumerate(tasks) if t["family"] != "text_ru"]}
    groups.update({"family/" + family: [i for i, t in enumerate(tasks) if t["family"] == family]
                   for family in sorted({t["family"] for t in tasks})})
    reference = [by_key[0, i, "ar"]["tokens"][:by_key[0, i, "ar"]["content_tokens"]] for i in range(16)]
    metrics = {}
    comparisons = {}
    pairs = (("broad-8192-k2", "gazeta-8192-k2"),
             ("broad-16384-k2", "gazeta-8192-k2"),
             ("broad-16384-k2", "broad-8192-k2"),
             ("broad-8192-k2", "stock-k2"), ("broad-16384-k2", "stock-k2"),
             ("broad-8192-k2", "ar"), ("broad-16384-k2", "ar"))
    for name, indices in groups.items():
        metrics[name] = {mode: timing([by_key[p, i, mode] for p in (0, 1) for i in indices])
                         for mode in MODES}
        comparisons[name] = {}
        for candidate, control in pairs:
            a, b = metrics[name][candidate], metrics[name][control]
            wins = sum(by_key[p, i, candidate]["seconds"] < by_key[p, i, control]["seconds"]
                       for p in (0, 1) for i in indices)
            comparisons[name][candidate + "_vs_" + control] = {
                "paired_rows": 2 * len(indices), "candidate_wins": wins,
                "candidate_total_seconds": a["total_seconds"], "control_total_seconds": b["total_seconds"],
                "ratio_total_seconds": a["total_seconds"] / b["total_seconds"],
                "prefill_ms_delta": a["prefill_ms"] - b["prefill_ms"],
                "decode_ms_delta": a["decode_ms"] - b["decode_ms"]}
    cover = {mode: {name: {"all": coverage(reference, prompts, tasks, kept, indices),
                           "late_from_position_65": coverage(reference, prompts, tasks, kept, indices, True)}
                    for name, indices in groups.items()}
             for mode, kept in vocab.items()}
    return {"design": "descriptive physical-vocabulary and timing decomposition; prompt substitution is hypothetical",
            "reference": {"unique_ar_tasks": 16, "ar_repeat_id_stop_matches": 16,
                          "paired_rows_per_mode": 32, "exact_id_stop_matches": exact,
                          "content_token_positions": sum(map(len, reference)),
                          "russian_definition": "family=text_ru only"},
            "groups": {name: {"task_ids": [tasks[i]["id"] for i in indices], "unique_tasks": len(indices),
                               "rows_per_mode": 2 * len(indices)} for name, indices in groups.items()},
            "timing": metrics, "time_comparisons": comparisons, "vocabulary": cover,
            "late_rule": "1-based output content positions >=65; K2 nonoverlapping windows start at content index 1 (0-based), as lexical_ceiling.summarize",
            "hypothetical_rule": "A missing output ID is counted only if the exact ID appears in that task's frozen prompt; no substitution time or speed is assumed"}


def main():
    here = Path(__file__).resolve().parent
    root = Path((here / "workspace.txt").read_text().strip()).resolve()
    manifest_path = here / "analysis-config.json"
    manifest = json.loads(manifest_path.read_text())
    cfg, tasks, prompts, rows, by_key, vocab, exact, paths, env = load(root, manifest)
    result = summarize(cfg, tasks, prompts, by_key, vocab, exact)
    result["run_id"] = os.environ["ORX_RUN_ID"]
    result["source"] = {"source_run": SOURCE_RUN, "source_commit": env["orx_commit"],
                        "analysis_config_sha256": sha(manifest_path.read_bytes()),
                        "pinned_files": manifest["files"],
                        "vocabulary_export_run": BROAD_EXPORT, "gazeta_export_run": GAZETA_EXPORT,
                        "physical_model_sha256": {mode: cfg["assets"][asset]["sha256"]
                                                  for mode, (_, _, asset, _) in VOCABS.items()}}
    output = root / STUDY / "data" / os.environ["ORX_RUN_ID"] / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f".json.{os.getpid()}.partial")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print("::orx:: " + json.dumps({"phase": "analyze", "step": 1, "of": 1,
                                  "m": {"tasks": 16, "exact_rows": sum(exact.values())}}), flush=True)
    print("SUMMARY " + json.dumps({"source_run": SOURCE_RUN,
                                   "broad8192_coverage": result["vocabulary"]["broad-8192-k2"]["all"]["all"]["coverage"],
                                   "broad16384_coverage": result["vocabulary"]["broad-16384-k2"]["all"]["all"]["coverage"],
                                   "output_sha256": sha(output.read_bytes())}), flush=True)


if __name__ == "__main__":
    main()
