"""Rebuild the drafter comparison inputs from the published sources, without inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "learned-policy"))
import panel
import prepare_panel


def previous():
    rows = panel.read(panel.SOURCES / "actions/public.json")
    rows.extend(panel.rows(panel.SOURCES / "routing/old-mix.json"))
    for path in ("panel.json", "confirmation/panel.json", "open-set/panel.json"):
        rows.extend(panel.rows(panel.BENCH / "multidomain" / path))
    for items in panel.public_blocks():
        rows.extend(items)
    for stage, names in (("test", ("cal", "test")), ("fixed_l", ("depth-cal", "depth-test"))):
        with tarfile.open(HERE / "data/orx" / stage / "source.tar.gz") as archive:
            for name in names:
                for block in json.load(archive.extractfile(name + ".json")):
                    if block.get("panel", "public") == "public":
                        rows.extend(block["items"])
    return rows


def build(assets):
    # Keep the versioned generator and panels here, read only raw files from assets.
    prepare_panel.ROOT = assets
    tokenizer = assets / "experiments/drafter-pruning/local-assets/tokenizer.json"
    assert panel.sha(tokenizer) == panel.TOKENIZER
    tok = panel.Tokenizer.from_file(str(tokenizer))
    prior = previous()
    ids = {r["id"] for r in prior}
    prompts = {panel.norm(r["prompt"]) for r in prior}
    groups = {panel.source(r) for r in prior if "source_group" in r}
    # draw() checks Python IDs. The earlier length panel kept only JS in some blocks.
    prior.extend(dict(cell="HumanEval-py", source_group=key)
                 for family, key in groups if family == "HumanEval")
    titles = set()
    lines = ["split\tblock\tposition\tid\tprompt_sha256\tinput_tokens"]
    queues = {"calibration": [], "reserve": [], "test": []}
    for part in ("cal", "test-a", "test-b"):
        blocks = panel.draw(fresh_prefix=f"lfm-open-drafters-v1/{part}/",
                            exclude_items=prior, xquad_reserved_titles=titles)
        for block in blocks:
            split = ("calibration" if block["block"] < 3 else "reserve") if part == "cal" else "test"
            index = len(queues[split])
            rows = block["items"]
            sources = set(map(panel.source, rows))
            assert len(sources) == 4 and len({r["cell"] for r in rows}) == len(rows) == 10
            for family, key in sources:
                if family == "XQuAD":
                    assert key not in titles
                    titles.add(key)
                else:
                    assert (family, key) not in groups
            groups.update(sources)
            prior.extend(rows)
            items = []
            for pos, row in enumerate(rows):
                uid, prompt = row["id"], row["prompt"]
                assert uid not in ids and panel.norm(prompt) not in prompts
                ids.add(uid)
                prompts.add(panel.norm(prompt))
                text = ("<|startoftext|><|im_start|>user\n" + prompt
                        + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n")
                tokens = tok.encode(text, add_special_tokens=False).ids
                assert tokens[0] == 124894 and tokens[-3:] == [124901, 124902, 8]
                assert len(tokens) + 512 + 17 <= 2048
                digest = hashlib.sha256(prompt.encode()).hexdigest()
                lines.append(f"{split}\t{index}\t{pos}\t{uid}\t{digest}\t{len(tokens)}")
                items.append(dict(id=uid, prompt=prompt))
            queues[split].append(dict(block=index, cap=512, items=items))
    assert [len(q) for q in queues.values()] == [3, 3, 12]
    return ("\n".join(lines) + "\n").encode(), queues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=panel.ROOT)
    parser.add_argument("--split", choices=("calibration", "test"), help="emit verified inputs as JSON")
    args = parser.parse_args()
    manifest, queues = build(args.assets_root.resolve())
    if manifest != (HERE / "data/drafter-comparison.tsv").read_bytes():
        raise SystemExit("Input manifest mismatch")
    if args.split:
        print(json.dumps(queues[args.split], ensure_ascii=False))
    else:
        print("Verified 30 calibration, 30 reserve and 120 test prompts.", hashlib.sha256(manifest).hexdigest())


if __name__ == "__main__":
    main()
