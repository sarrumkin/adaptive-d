"""Build the frozen prompt manifests from the three pinned Parquet files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import duckdb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = {}
    for key, columns in (("bcb", "task_id, instruct_prompt"), ("es", "id, question"),
                         ("ru", "id, question")):
        data[key] = dict(duckdb.read_parquet(str(args.sources / f"{key}.parquet")).project(columns).fetchall())
    instructions = {
        "bcb": "Return the complete Python implementation.",
        "ru": "Приведи решение на русском языке и выдели окончательный ответ в конце.",
        "es": "Muestra la solución en español y destaca la respuesta final al final.",
    }
    cells = (("bcb", "bigcodebench_task_id"), ("ru", "polymath_ru_id"), ("es", "polymath_es_id"))
    with args.split_csv.open() as stream:
        assigned = list(csv.DictReader(stream))
    for split in ("calibration", "test"):
        items = []
        for row in assigned:
            if row["split"] != split:
                continue
            for key, column in cells:
                uid = row[column]
                items.append(dict(id=uid, family=key, block=int(row["block"]),
                                  prompt=instructions[key] + "\n\n" + data[key][uid]))
        items.sort(key=lambda i: (i["block"], hashlib.sha256(("order|41205|" + i["id"]).encode()).digest()))
        (args.out / f"{split}.json").write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
