"""Verify one local ORX run, export portable evidence and render its paired comparisons."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from ..design import ROOT, read, save, sha
from ..comparisons import SEED, RESAMPLES
from .analyze import check_response, replay
from .design import METHODS, schedule
from .panel import HERE, INDEX, SOURCE
from .replication import LFM_METHODS

LABELS = {"ar": "AR", "ngram-2-4": "n-gram (2, 4)", "dspark-3": "DSpark K3", "dspark-4": "DSpark K4",
          "dflash2-4": "DFlash2 K4", "eagle3-1": "EAGLE-3 K1", "fr32": "FR32", "full": "Full",
          "python": "Python 8K", "once": "Once", "round": "Round"}
PANELS = {"heldout": "Без обучения и калибровки роутера", "all": "Все задачи",
          "unseen": "Без пересечений с учтёнными панелями", "common": "Общий набор без обучения и калибровки обеих моделей",
          "v2": "Только исключения калибровки LFM v2.0"}


def records(file):
    with gzip.open(file, "rt") as stream:
        return [json.loads(line) for line in stream]


def verify(folder):
    exported = (folder / "sha256.json").exists()
    if exported:
        manifest = read(folder / "sha256.json")
        for name, digest in manifest.items():
            if name != Path(name).name or sha(folder / name) != digest:
                raise ValueError(f"Hash mismatch for {name}")
    state = read(folder / "provenance.json")
    is_lfm = state["model"] == "LFM2.5-2.6B Q8_0"
    if exported:
        expected = {"provenance.json", "summary.json", "additional.json", "README.md", "rounds.zip",
                    "responses.jsonl.gz", "servers.jsonl.gz", "check.jsonl.gz"}
        if is_lfm:
            expected.add("lfm-panel.json")
        if set(manifest) != expected:
            raise ValueError(f"Unexpected manifest entries: {sorted(set(manifest) ^ expected)}")
    methods = LFM_METHODS if is_lfm else METHODS
    assert state["primary"] == ("full" if is_lfm else "fr32")
    assert state["seed"] == SEED and state["resamples"] == RESAMPLES
    protocol = "lfm.md" if is_lfm else "protocol.md"
    assert state["methods"] == list(methods) and state["requests"] == 328 * len(methods)
    assert state["hardware"] == "Apple M1 Pro" and state["index_sha256"] == sha(INDEX)
    assert state["protocol_sha256"] == sha(HERE / protocol) and state["source"] == SOURCE
    if is_lfm:
        assert state["assets"]["panel_sha256"] == sha(folder / "lfm-panel.json")
        assert state["assets"]["history_sha256"] == sha(HERE / "lfm-history.json")
        lfm_ids = {r["id"]: r["ids_sha256"] for r in read(folder / "lfm-panel.json")}
    else:
        assert state["model"] == "Qwen3-1.7B Q8_0"
        assert state["assets"]["binaries"] == read(ROOT / "results/data/test/provenance.json")["binaries"]
    checks = records(folder / "check.jsonl.gz")
    assert [r["mode"] for r in checks] == list(methods)
    assert len({r["id"] for r in checks}) == 1
    for row in checks:
        check_response(row)
    rows = records(folder / "responses.jsonl.gz")
    # Check EOS independently of AR. A shared error across methods would otherwise pass.
    eos = {124895, 124900} if is_lfm else {151643, 151645}
    for r in checks + rows:
        ids = r["tokens"]
        if (not ids or (ids[-1] in eos) != (r["stop"] == "eos") or not eos.isdisjoint(ids[:-1])
                or max(ids) >= (128000 if is_lfm else 151936)):
            raise ValueError(f"Token sequence inconsistent with stop at {r['tag']} {r['id']}")
    tags = Counter(row["tag"] for row in rows)
    servers = records(folder / "servers.jsonl.gz")
    for server, (split, rep, block, mode) in zip(servers, schedule(methods), strict=True):
        tag = server["tag"]
        assert tag.startswith(f"{split}-p{rep}-b{block:02d}-{mode}-a")
        assert tags.pop(tag) == server["responses"]
        for key in ("before", "after"):
            s = server[key]
            assert s["ac"] and s["pressure"] < 4 and s["cpu_limit"] == 100
        batch = [r for r in rows if r["tag"] == tag]
        assert all((r["mode"], r["rep"], r["block"]) == (mode, rep, block) for r in batch)
        if is_lfm:
            assert server["input_hashes"] == {r["id"]: lfm_ids[r["id"]] for r in batch}
    assert not tags
    result = replay(folder, extra=True)
    recorded = read(folder / "summary.json")
    assert set(recorded) == {"all", "heldout", "unseen"}
    assert all(result[k] == v for k, v in recorded.items())
    if exported:
        assert read(folder / "additional.json") == {k: v for k, v in result.items() if k not in recorded}
    assert result["all"]["methods"]["ngram-2-4"]["proposed"] > 0
    return state, result


def counted(n, one, few, many):
    word = many
    if n % 100 not in range(11, 15):
        if n % 10 == 1:
            word = one
        elif n % 10 in (2, 3, 4):
            word = few
    return f"{n} {word}"


def task_count(n):
    return counted(n, "задача", "задачи", "задач")


def percent(value):
    return f"{value:+.2f}%".replace(".", ",")


def decimal(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def render(state, result):
    primary = state["primary"]
    control = LABELS[primary]
    main = result["heldout"]
    effect = main["contrasts"][primary]
    low, high = effect["ci95_pct"]
    verdict = ("Round быстрее" if low > 0 else "Round медленнее" if high < 0
               else "Направление эффекта не установлено")
    diff = main["methods"]["round"]["mismatched_pairs"]
    if diff:
        verdict = "Критерий полного совпадения с AR не выполнен"
    agree = (f"Расхождений Round с AR по токенам или остановкам — {diff}."
             if diff else "Все ответы Round совпали с AR по токенам и остановкам.")
    lines = [f"# HumanEval Python · {state['model']}", "",
             f"**{verdict}.** На {main['tasks']} задачах разница с {control} по скорости декодирования "
             f"составила **{percent(effect['delta_pct'])}** "
             f"(парный 95%-й интервал от {percent(low)} до {percent(high)}). {agree}", "",
             f"ORX `{state['run']}`, коммит `{state['revision']}`, {state['hardware']}, Metal. "
             "Два прохода, лимит 128 токенов. Учитываем время декодирования после первого токена. "
             "Время ответа включает обработку входа. Прогрев и загрузку исключаем. "
             "Все ответы участвуют в расчёте скорости. Сгенерированный код не исполнялся.", "",
             "Главное сравнение приведено выше. Остальные интервалы описательные. "
             "Во всех случаях парная выборка сохраняет оба прохода каждого из 16 блоков. "
             "Срезы пересекаются.", ""]
    for name, group in result.items():
        stats = group["methods"]
        responses = counted(stats["ar"]["responses"], "ответ", "ответа", "ответов")
        lines += [f"## {PANELS[name]} · {task_count(group['tasks'])}", "",
                  f"На каждый метод получено {responses}. В последнем столбце указаны ответы, "
                  "где отличались выходные ID, причина остановки или хотя бы одно из двух.", "",
                  "| Метод | Ток/с | Проход 1 | Проход 2 | × AR | Ответ, с | По лимиту | Расхождения с AR, ID / стоп / любое |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key, s in sorted(stats.items(), key=lambda item: -item[1]["tps"]):
            first, second = s["tps_by_pass"]
            lines.append(f"| {LABELS[key]} | {decimal(s['tps'])} | {decimal(first)} | {decimal(second)} | "
                         f"{decimal(s['versus_ar'], 3)} | {decimal(s['mean_response_s'], 3)} | {s['limits']} | "
                         f"{s['mismatched_ids']} / {s['mismatched_stops']} / {s['mismatched_pairs']} |")
        lines += ["", "| Round относительно | Разница | Парный 95% интервал | Выиграно блоков |",
                  "| --- | ---: | ---: | ---: |"]
        for key, c in group["contrasts"].items():
            lo, hi = c["ci95_pct"]
            lines.append(f"| {LABELS[key]} | {percent(c['delta_pct'])} | {percent(lo)} … "
                         f"{percent(hi)} | {c['wins']}/{c['blocks']} |")
        r = stats["round"]
        lines += ["", f"Round сменил словарь {r['switches']} раз в {r['switched_responses']} "
                  f"из {r['responses']} ответов. Словарь Python выбрал в {r['choices']['python']} "
                  f"из {r['rounds']} раундов. Принято {r['accepted']} из {r['proposed']} предложенных токенов.", ""]
    for key, s in result["all"]["methods"].items():
        if s["differences"]:
            lines += [f"## Расхождения {LABELS[key]} с AR", ""]
            for d in s["differences"]:
                detail = ", ".join(label for field, label in (("tokens", "ID"), ("stop", "остановка")) if d[field])
                lines.append(f"- {d['id']}, проход {d['rep'] + 1}, {detail}")
            lines.append("")
    return "\n".join(lines)


def export(source, parent):
    state, result = verify(source)
    label = "lfm" if state["primary"] == "full" else "qwen"
    dest = parent / label
    parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        if read(dest / "provenance.json")["run"] != state["run"]:
            raise FileExistsError(dest)
        verify(dest)
        return dest
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / label
        stage.mkdir()
        for name in ("provenance.json", "summary.json", "responses.jsonl.gz", "servers.jsonl.gz",
                     "check.jsonl.gz", "lfm-panel.json"):
            if name != "lfm-panel.json" or label == "lfm":
                shutil.copyfile(source / name, stage / name)
        with ZipFile(stage / "rounds.zip", "w", ZIP_DEFLATED) as archive:
            for file in sorted(source.glob("*.events")):
                archive.write(file, file.name)
        save(stage / "additional.json", {k: v for k, v in result.items() if k in ("v2", "common")})
        (stage / "README.md").write_text(render(state, result))
        save(stage / "sha256.json", {p.name: sha(p) for p in sorted(stage.iterdir())})
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires assertions")
    if args.out:
        print(export(args.source, args.out))
    else:
        print(render(*verify(args.source)))
