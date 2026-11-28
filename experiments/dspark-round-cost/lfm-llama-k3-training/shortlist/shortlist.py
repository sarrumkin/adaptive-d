"""CPU-only train/export of a physical DSpark shortlist GGUF for llama.cpp b11201.

The training signal is token frequency in teacher *train* completions. No target
or draft inference runs here. Both 8192 and 16384 models use prefixes of one
fixed, global-token-ID ranking. Only output.weight and markov_w2.weight are
shortened; d2t restores global IDs after sampling.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DRAFT = Path.home() / "models/LFM2.5-2.6B/LFM2.5-2.6B-DSpark-Q8_0.gguf"
DEFAULT_TARGET = Path.home() / "models/LFM2.5-2.6B/LFM2.5-2.6B-Q8_0.gguf"
DEFAULT_TEACHER = ROOT / "experiments/russian-dspark/lfm-gazeta/data/800fbb09-87e0-4f14-a182-9e6c2415939d/teacher.jsonl"
DEFAULT_IDS = ROOT / "tmp/lfm-shortlist-assets/teacher-train-ranked-ids.json"
DEFAULT_OUT = ROOT / "tmp/lfm-shortlist-assets"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pack_string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


class GGUF:
    def __init__(self, path):
        self.path = Path(path)
        self.tensors = []
        with self.path.open("rb") as f:
            assert f.read(4) == b"GGUF"
            self.version, count, self.kv_count = struct.unpack("<IQQ", f.read(20))
            assert self.version == 3

            def read(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

            def string():
                return f.read(read("Q")).decode("utf-8")

            def value(kind):
                if kind == 8:
                    return string()
                if kind == 9:
                    element, length = read("I"), read("Q")
                    h = hashlib.sha256()
                    h.update(struct.pack("<IQ", element, length))
                    if element == 8:
                        for _ in range(length):
                            n = read("Q")
                            h.update(struct.pack("<Q", n))
                            h.update(f.read(n))
                    else:
                        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
                                7: 1, 10: 8, 11: 8, 12: 8}[element] * length
                        while size:
                            block = f.read(min(size, 1 << 20))
                            h.update(block)
                            size -= len(block)
                    return (element, length, h.hexdigest())
                fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
                       7: "?", 10: "Q", 11: "q", 12: "d"}[kind]
                return read(fmt)

            metadata_start = f.tell()
            self.metadata = {}
            for _ in range(self.kv_count):
                name, kind = string(), read("I")
                self.metadata[name] = value(kind)
            metadata_end = f.tell()
            f.seek(metadata_start)
            self.metadata_raw = f.read(metadata_end - metadata_start)
            for _ in range(count):
                name = string()
                dims = [read("Q") for _ in range(read("I"))]
                kind, offset = read("I"), read("Q")
                self.tensors.append({"name": name, "dims": dims, "kind": kind, "offset": offset})
            alignment = self.metadata.get("general.alignment", 32)
            assert alignment == 32
            self.data_start = (f.tell() + alignment - 1) // alignment * alignment
        self.by_name = {x["name"]: x for x in self.tensors}
        assert len(self.by_name) == len(self.tensors)
        for i, item in enumerate(self.tensors):
            later = [x["offset"] for x in self.tensors if x["offset"] > item["offset"]]
            item["length"] = (min(later) if later else self.path.stat().st_size - self.data_start) - item["offset"]
            assert item["length"] > 0

    def tensor_rows(self, name, ids):
        item = self.by_name[name]
        assert item["kind"] == 8 and len(item["dims"]) == 2, (name, item)
        rows = item["dims"][1]
        width = item["dims"][0]
        assert width % 32 == 0
        row_bytes = width // 32 * 34
        assert item["length"] >= rows * row_bytes
        with self.path.open("rb") as f:
            for token_id in ids:
                assert 0 <= token_id < rows
                f.seek(self.data_start + item["offset"] + token_id * row_bytes)
                block = f.read(row_bytes)
                assert len(block) == row_bytes
                yield block


def required_ids(gguf):
    fields = ("bos_token_id", "eos_token_id", "padding_token_id", "mask_token_id", "unknown_token_id")
    return {field: gguf.metadata["tokenizer.ggml." + field]
            for field in fields if "tokenizer.ggml." + field in gguf.metadata}


def tokenizer_check(draft, target):
    for key in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
                "tokenizer.ggml.token_type", "tokenizer.ggml.merges"):
        assert draft.metadata[key] == target.metadata[key], key
    a, b = required_ids(draft), required_ids(target)
    for key, val in b.items():
        assert a[key] == val, (key, a.get(key), val)
    assert draft.metadata["tokenizer.ggml.tokens"][1] == 128000
    assert a["bos_token_id"] == 124894 and a["eos_token_id"] == 124900
    return a


def load_ids(path):
    document = json.loads(path.read_text())
    ids = document["ids"] if isinstance(document, dict) else document
    assert isinstance(ids, list) and all(isinstance(x, int) for x in ids)
    assert len(ids) == len(set(ids)) and all(0 <= x < 128000 for x in ids)
    return ids


def train(args):
    draft, target = GGUF(args.draft), GGUF(args.target)
    specials = required_ids(draft)
    tokenizer_check(draft, target)
    counts = Counter()
    records = 0
    with args.teacher.open() as source:
        for line in source:
            row = json.loads(line)
            counts.update(row["tokens"])
            records += 1
    assert records == 96 and all(0 <= x < 128000 for x in counts)
    # Specials are forced into every prefix; the rest are ranked only on train.
    front = list(dict.fromkeys(specials.values()))
    ranking = front + [x for x, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])) if x not in front]
    used = set(ranking)
    ranking += [x for x in range(128000) if x not in used]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"ids": ranking, "source": str(args.teacher), "source_sha256": digest(args.teacher),
              "train_rows": records, "train_tokens": counts.total(), "unique_train_tokens": len(counts),
              "special_ids": specials, "rule": "special IDs, then teacher train token frequency descending (ID tie break), then unused IDs ascending"}
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "ids"}, indent=2))


def write_tensor_info(f, item, offset):
    f.write(pack_string(item["name"]))
    f.write(struct.pack("<I", len(item["dims"])))
    for dim in item["dims"]:
        f.write(struct.pack("<Q", dim))
    f.write(struct.pack("<IQ", item["kind"], offset))


def copy_range(out, source, start, length):
    source.seek(start)
    while length:
        block = source.read(min(length, 1 << 20))
        assert block
        out.write(block)
        length -= len(block)


def export_one(draft, target, ids, output):
    replacements = {"markov_w2.weight": (draft, "markov_w2.weight", [256, len(ids)], 8),
                    "output.weight": (target, "token_embd.weight", [2048, len(ids)], 8),
                    "d2t": (None, None, [len(ids)], 26)}  # GGML_TYPE_I32 = 26 in b11201
    tensors = [x.copy() for x in draft.tensors]
    assert "output.weight" not in draft.by_name and "d2t" not in draft.by_name
    assert draft.by_name["markov_w2.weight"]["dims"] == [256, 128000]
    assert target.by_name["token_embd.weight"]["dims"] == [2048, 128000]
    for name in ("markov_w2.weight", "output.weight", "d2t"):
        _, _, dims, kind = replacements[name]
        if name == "markov_w2.weight":
            item = next(x for x in tensors if x["name"] == name)
            item["dims"] = dims
        else:
            tensors.append({"name": name, "dims": dims, "kind": kind})
    offsets = []
    position = 0
    for item in tensors:
        position = (position + 31) // 32 * 32
        offsets.append(position)
        name = item["name"]
        if name == "markov_w2.weight":
            position += len(ids) * 272
        elif name == "output.weight":
            position += len(ids) * 2176
        elif name == "d2t":
            position += len(ids) * 4
        else:
            position += item["length"]
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.gguf")
    with partial.open("wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), draft.kv_count))
        out.write(draft.metadata_raw)
        for item, offset in zip(tensors, offsets):
            write_tensor_info(out, item, offset)
        out.write(bytes((-out.tell()) % 32))
        data_start = out.tell()
        with draft.path.open("rb") as source:
            for item, offset in zip(tensors, offsets):
                out.write(bytes(data_start + offset - out.tell()))
                name = item["name"]
                if name in ("markov_w2.weight", "output.weight"):
                    source_model, original, _, _ = replacements[name]
                    for row in source_model.tensor_rows(original, ids):
                        out.write(row)
                elif name == "d2t":
                    for token_id in ids:
                        out.write(struct.pack("<i", token_id))
                else:
                    copy_range(out, source, draft.data_start + item["offset"], item["length"])
    partial.replace(output)
    result = GGUF(output)
    assert result.by_name["d2t"]["kind"] == 26
    assert result.by_name["output.weight"]["dims"] == [2048, len(ids)]
    assert result.by_name["markov_w2.weight"]["dims"] == [256, len(ids)]
    assert result.metadata == draft.metadata
    mapping = result.by_name["d2t"]
    with result.path.open("rb") as source:
        source.seek(result.data_start + mapping["offset"])
        recovered_ids = list(struct.unpack("<" + "i" * len(ids), source.read(len(ids) * 4)))
    assert recovered_ids == ids, "d2t must restore exact global token IDs"
    for name, original, parent in (("output.weight", "token_embd.weight", target),
                                   ("markov_w2.weight", "markov_w2.weight", draft)):
        for actual, expected in zip(result.tensor_rows(name, range(len(ids))), parent.tensor_rows(original, ids)):
            assert actual == expected, (name, "row mismatch")
    return {"path": str(output), "sha256": digest(output), "bytes": output.stat().st_size,
            "draft_vocab_size": len(ids), "physical_output_rows": len(ids), "physical_w2_rows": len(ids),
            "d2t_type": "I32", "global_ids_preserved": True, "all_copied_rows_exact": True}


def export(args):
    draft, target = GGUF(args.draft), GGUF(args.target)
    specials = tokenizer_check(draft, target)
    ids = load_ids(args.ids)
    assert len(ids) >= max(args.sizes)
    mandatory = list(dict.fromkeys(specials.values()))
    mandatory_set = set(mandatory)
    effective_ranking = mandatory + [x for x in ids if x not in mandatory_set]
    results = {}
    for size in args.sizes:
        chosen = effective_ranking[:size]
        chosen_set = set(chosen)
        assert len(chosen) == size and mandatory_set.issubset(chosen_set)
        displaced = [x for x in ids[:size] if x not in chosen_set]
        actual_file = args.output_dir / f"actual-ids-{size}.json"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        actual_file.write_text(json.dumps({"ids": chosen, "source_ids_sha256": digest(args.ids),
                                           "mandatory": specials, "displaced_from_source_prefix": displaced},
                                          ensure_ascii=False, separators=(",", ":")) + "\n")
        output = args.output_dir / f"LFM2.5-2.6B-DSpark-shortlist-{size}.gguf"
        results[str(size)] = export_one(draft, target, chosen, output)
        results[str(size)]["actual_ids"] = {"path": str(actual_file), "sha256": digest(actual_file),
                                              "count": size, "displaced_count": len(displaced),
                                              "displaced_ids": displaced}
    manifest = {"method": "teacher-train global-ID prefix; native physical Q8_0 row copies; I32 d2t",
                "ids": {"path": str(args.ids), "sha256": digest(args.ids)},
                "draft": {"path": str(args.draft), "sha256": digest(args.draft)},
                "target": {"path": str(args.target), "sha256": digest(args.target)},
                "special_ids": specials, "tokenizer_equal": True, "results": results,
                "runtime_modes": {"stock": "stock GGUF, same patched llama build",
                                  "native_d2t": "LLAMA_DSPARK_NATIVE_D2T=1 with shortlist GGUF",
                                  "shortlist_graph": "LLAMA_DSPARK_NATIVE_D2T=0 with shortlist GGUF"}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "export.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("train")
    a.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    a.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    a.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    a.add_argument("--output", type=Path, default=DEFAULT_IDS)
    a.set_defaults(func=train)
    b = sub.add_parser("export")
    b.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    b.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    b.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    b.add_argument("--sizes", nargs="+", type=int, default=[8192, 16384])
    b.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    b.set_defaults(func=export)
    args = parser.parse_args()
    args.func(args)
