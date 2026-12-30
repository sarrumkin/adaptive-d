"""Original bilingual explanation → Python → walkthrough tasks with separate checks."""

import json
from pathlib import Path

from evaluation.data import PROMPTS


def mixed_cases():
    """Only the first three examples are rendered. The last three stay in the references."""
    with Path(__file__).with_name("mixed.json").open(encoding="utf-8") as f:
        tasks = json.load(f)
    for task in tasks:
        lang = task["language"]
        name = task["signature"].split("(")[0]
        cases = [{"args": args, "expected": expected} for args, expected in task["cases"]]
        examples = "\n".join(
            f"{name}({', '.join(map(str, c['args']))}) → {c['expected']}" for c in cases[:3]
        )
        prompt = PROMPTS["mixed"][lang].format(**task, examples=examples)
        ref = dict(language=lang, function=name, examples=cases[:3], tests=cases[3:])
        yield f"mixed-{lang}/{name}", prompt, ref
