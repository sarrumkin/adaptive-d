"""Fit only the pre-specified unconditional and head-only statistics on calibration."""
import json

from common import STUDY, emit, sha, write
from depth_inputs import CAL, Selected, clauses, head_means, targets


def baseline(study, tick=lambda i: None):
    result = {}
    for i, key in enumerate(CAL, 1):
        split = Selected(study, key)
        panels = {}
        for panel, take in split.panels.items():
            panels[panel] = head_means(targets(split.bounds[take, 0]), split.head[take])
        result[key] = dict(choice_sha256=split.fingerprint, panels=panels)
        tick(i)
    return result


def run(root, out, cfg):
    study = root/STUDY
    clauses(study, cfg)
    result = baseline(study, lambda i: emit("baseline", i, len(CAL), "formats"))
    write(out/"base.json", result)
    cal = result["cal"]["panels"]["public"]
    means = [sum(v) for v in cal["by_head"]]
    emit("lock", 1, 1, "files", mean=sum(cal["global_mean"]), anchors=cal["n"])
    print("FINAL depth baseline", json.dumps(dict(
        counts=cal["counts"], mean=sum(cal["global_mean"]), per_head=means,
        choice=result["cal"]["choice_sha256"], sha256=sha(out/"base.json"))))
