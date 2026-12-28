"""Original bilingual explanation → Python → walkthrough tasks with separate checks."""

import json
from pathlib import Path

TEMPLATES = {
    "ru": (
        "Ответь по-русски. {task}\n\n"
        "Сначала объясни идею в двух или трёх предложениях. Затем напиши функцию {signature} "
        "в одном блоке Markdown с меткой python без импортов. После блока пошагово разбери "
        "первый пример по-русски. Больше кода не добавляй.\n\n{examples}"
    ),
    "es": (
        "Responde en español. {task}\n\n"
        "Primero explica la idea en dos o tres frases. Luego escribe la función {signature} "
        "en un único bloque Markdown con la etiqueta python, sin importaciones. Después del "
        "bloque explica paso a paso el primer ejemplo en español. No añadas más código.\n\n{examples}"
    ),
}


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
        prompt = TEMPLATES[lang].format(**task, examples=examples)
        ref = dict(language=lang, function=name, examples=cases[:3], tests=cases[3:])
        yield f"mixed-{lang}/{name}", prompt, ref
