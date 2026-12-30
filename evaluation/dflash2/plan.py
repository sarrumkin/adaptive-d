"""Print or install the exact local ORX workload for one launch."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from evaluation.design import read
from .design import POLICY, STAGES, requests


def configuration(launch):
    selected = read(POLICY / "locked.json")["selected"] if launch in ("main", "python") else None
    phases = [("setup", 1, "checks")]
    for stage in STAGES[launch]:
        if stage == "train":
            phases.append(("train", 16, "epochs"))
        phases.append(("validation" if stage == "train" else stage, requests(stage, selected), "requests"))
    phases.append(("audit", 1, "checks"))
    questions = {
        "pilot": "Do Full and teacher reproduce stock greedy DFlash2, and do shortlists agree with the CPU?",
        "learn": "How does the new DFlash2 policy compare to fixed heads and transferred DSpark weights?",
        "main": "Does Round beat the best fixed DFlash2 head at identical greedy Qwen output?",
        "python": "Does the calibrated router help on held-out Python tasks compared to a static vocabulary?",
    }
    return dict(plan=[dict(phase=p, of=n, unit=u) for p, n, u in phases],
                brief=dict(question=questions[launch],
                           healthy="One process at a time. The pilot also builds a Metal server.",
                           noise="Resource pauses and slower long responses are expected.",
                           worth_a_flag="A failed parity check, build failure, stale hash or incomplete panel."))


def view(launch):
    phase = dict(pilot="pilot", learn="validation", main="test", python="humaneval")[launch]
    signals = {"dflash2_4_tps": "DFlash2 K4"}
    if launch == "pilot":
        signals.update(full_tps="Full", fr32_tps="FR32", python_tps="Python")
    else:
        signals.update(round_tps="Round", once_tps="Once", gain_pct="Round vs Fixed")
        if launch == "learn":
            signals["transfer_tps"] = "DSpark weights"
        else:
            signals["dspark_round_tps"] = "Adaptive-DSpark"
    names, lines = [], []
    for key, label in signals.items():
        name = f"{phase}_{key}"
        names.append(name)
        unit = "%" if key.endswith("_pct") else "tok/s"
        lines.append(f'<signal name="{name}" label="{label}" digits="2" unit="{unit}" better="higher"/>')
    headline = "pilot_fr32_tps" if launch == "pilot" else f"{phase}_gain_pct {phase}_round_tps"
    lines.append(f'<view headline="{headline}"><stats of="{" ".join(names)}"/></view>')
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch", choices=STAGES)
    parser.add_argument("--experiment")
    args = parser.parse_args()
    cfg, markup = json.dumps(configuration(args.launch), indent=2), view(args.launch)
    if args.experiment:
        with tempfile.TemporaryDirectory() as d:
            config, xml = Path(d) / "plan.json", Path(d) / "view.xml"
            config.write_text(cfg)
            xml.write_text(markup)
            subprocess.run(["orx", "exp", "view", "set", args.experiment, "--config", config, "--file", xml],
                           check=True)
    else:
        print(cfg, markup, sep="\n")
