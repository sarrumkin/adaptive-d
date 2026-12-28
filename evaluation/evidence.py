"""Cross-check the archived measurements against the frozen panel and model lineage."""
import csv

from .design import ROOT, modes, read, schedule, sha, size
from .traces import HEADS


def panel_index(root):
    path = root / "panel.tsv"
    if sha(path) != read(ROOT / "evaluation/data/manifest.json")["inputs"]["panel.tsv"]:
        raise ValueError("Panel differs from the frozen prompt index")
    with path.open(encoding="utf-8") as stream:
        return {(r["split"], int(r["block"]), int(r["position"])):
                (r["id"], r["family"], int(r["input_tokens"]))
                for r in csv.DictReader(stream, delimiter="\t")}


def check_rows(rows, stage, selected, index):
    """Match even the calibration runs to their planned IDs, order and input lengths."""
    plan = [(split, rep, block, mode, i)
            for split, rep, block, mode in schedule(stage, modes(stage, selected))
            for i in range(size(split))]
    actual = [(r["split"], r["rep"], r["block"], r["mode"], r["position"]) for r in rows]
    if actual != plan:
        raise ValueError(f"{stage} is incomplete or out of order")
    for row in rows:
        t = row["timings"]
        slot = row["split"], row["block"], row["position"]
        if row["split"] != "dev" and index[slot] != (row["id"], row["family"], t["prompt_n"]):
            raise ValueError(f"Unexpected {stage} input at {slot}")
        if (row["slot"] != 0 or t["cache_n"] or t["predicted_n"] != len(row["tokens"])
                or not row["tokens"] or row["stop"] not in ("eos", "limit")):
            raise ValueError(f"Inconsistent server response at {slot}")


def check_lineage(root, selection, model, splits):
    """Join measurements through immutable inputs, revisions and dependency hashes."""
    manifest = read(ROOT / "evaluation/data/manifest.json")["inputs"]
    stage_names = ("verify", "teacher", "calibrate", "train", *splits)
    runs = {s: read(root / s / "provenance.json") for s in stage_names}
    first = runs["verify"]
    for stage, run in runs.items():
        spec = read(root / stage / "stage.json")
        methods = modes(stage, selection["selected"])
        inputs = {f"{split}.json" for split, *_ in schedule(stage, methods) if split != "dev"}
        if (run["config"] != spec or spec["stage"] != stage or spec["modes"] != methods or
                spec["inputs"] != {name: manifest[name] for name in inputs} or
                spec["panel_sha256"] != manifest["panel.tsv"] or
                run["binaries"] != first["binaries"] or run["hardware"] != first["hardware"] or
                any(run["input_hashes"].get(k) != v for k, v in first["input_hashes"].items())):
            raise ValueError(f"Unexpected configuration or executable for {stage}")
        for key in inputs:
            if run["input_hashes"]["inputs/" + key] != manifest[key]:
                raise ValueError(f"Unexpected {stage} input {key}")

    def linked(stage, parent, filename, digest):
        dep = runs[stage]["config"]["dependencies"][filename]
        if dep != dict(run=runs[parent]["run"], sha256=digest):
            raise ValueError(f"Unexpected {filename} from {parent} in {stage}")

    for split, field in (("train", "train_examples"), ("cal", "calibration_examples")):
        labels = read(root / "teacher" / f"{split}-labels.json")
        linked("train", "teacher", f"{split}.npz", labels["matrix_sha256"])
        if model[field] != labels["used"]:
            raise ValueError(f"Unexpected number of {split} examples")
    for stage in ("train", *splits):
        linked(stage, "calibrate", "selection.json", sha(root / "calibrate/selection.json"))
    for stage in splits:
        linked(stage, "train", "router.bin", model["weights_sha256"])
    winner = max(model["checkpoints"], key=lambda r: r["proxy_ratio"])
    policy = model["policy"]
    if (policy["heads"] != list(HEADS) or policy["prices_ms"] != selection["prices_ms"]
            or model["epoch"] != winner["epoch"] or policy["lambda"] != winner["rate"]):
        raise ValueError("The router differs from calibration")
    return first["input_hashes"]
