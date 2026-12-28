"""Reproduce the training and calibration inputs and draw disjoint evaluation blocks."""

import csv
import gzip
import hashlib
import json
import random
import tarfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from evaluation.data import render
from evaluation.data.mixed import mixed_cases

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "manifest.json").read_bytes())
TRAIN_SEED = 20261227
TEST_SEED = 20261228
LANGUAGES = ("eng_Latn", "rus_Cyrl", "spa_Latn", "deu_Latn", "jpn_Jpan")
SIZES = {"train": 240, "cal": 60, "test": 120, "mixed": 12}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def flores(cache, split):
    """FLORES IDs index parallel sentences, starting at one in the manifests."""
    with tarfile.open(cache / "flores.tgz") as archive:
        def lines(filename):
            member = archive.extractfile("./flores200_dataset/" + filename)
            return member.read().decode("utf-8").splitlines()

        metadata = csv.DictReader(lines(f"metadata_{split}.tsv"), delimiter="\t")
        urls = [row["URL"] for row in metadata]
        texts = [lines(f"{split}/{lang}.{split}") for lang in LANGUAGES]
        if any(len(part) != len(urls) for part in texts):
            raise ValueError(f"Unaligned FLORES {split}")
        return urls, texts


@dataclass(frozen=True)
class Block:
    flores: int
    xquad: str
    mgsm: int
    humaneval: int


def previous_blocks():
    """Each previous group in the exclusion list corresponds to ten prompts."""
    path = HERE / "previous.tsv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST["previous_sha256"]:
        raise ValueError("Historical panel IDs changed")
    with path.open(encoding="utf-8") as f:
        parts = {}
        for row in csv.DictReader(f, delimiter="\t"):
            part = parts.setdefault(row["split"], [])
            if len(part) != int(row["block"]):
                raise ValueError("Invalid previous block order")
            part.append(Block(int(row["flores"]), row["xquad"],
                              int(row["mgsm"]), int(row["humaneval"])))
    sizes = {k: len(v) for k, v in parts.items()}
    if sizes != {"train": 24, "cal": 6, "test": 12, "replication": 30, "cutoff": 12}:
        raise ValueError(f"Incomplete panel history: {sizes}")
    return parts


def _questions(cache, lang):
    articles = json.loads((cache / f"xquad.{lang}.json").read_bytes())["data"]
    return {
        q["id"]: (a["title"], p["context"], q["question"], [x["text"] for x in q["answers"]])
        for a in articles for p in a["paragraphs"] for q in p["qas"]
    }


class Sources:
    def __init__(self, cache):
        self.urls, self.texts = flores(cache, "devtest")
        self.qa = [_questions(cache, language) for language in ("ru", "de")]
        self.math = {}
        for language in ("ru", "es", "ja"):
            with (cache / f"mgsm_{language}.tsv").open(encoding="utf-8") as f:
                self.math[language] = list(csv.reader(f, delimiter="\t"))
        with gzip.open(cache / "HumanEval.jsonl.gz", "rt", encoding="utf-8") as f:
            self.py = {int(row["task_id"].split("/")[-1]): row["prompt"] for row in map(json.loads, f)}
        js = pq.read_table(cache / "humaneval-js.parquet", columns=["name", "prompt"])
        self.js = {int(row["name"].split("_")[1]): row["prompt"] for row in js.to_pylist()}

    def fresh_blocks(self, tokenizer, history):
        """Reserve old groups before sampling. Both maps share source question IDs."""
        previous = [block for part in history.values() for block in part]
        used_urls = {self.urls[b.flores - 1] for b in previous}
        used_math = {b.mgsm for b in previous}
        used_code = {b.humaneval for b in previous}
        used_questions = {b.xquad for b in previous}
        used_texts = {canonical(text) for k in used_questions for qa in self.qa for text in qa[k][1:3]}

        def ordered(family, values):
            return sorted(values, key=lambda val: digest(f"{TEST_SEED}/{family}/{val}"))

        paragraphs = []
        for i in ordered("flores", range(len(self.urls) - 1)):
            url = self.urls[i]
            if not url or url in used_urls or url != self.urls[i + 1]:
                continue
            if all(45 <= len(" ".join(part[i:i + 2])) <= 1000 for part in self.texts[:4]):
                paragraphs.append(i + 1)
                used_urls.add(url)

        # All article titles occurred in prior panels. Reuse only held-out titles.
        # Both language versions must have an unseen question and paragraph.
        ru, de = self.qa
        titles = [ru[b.xquad][0] for b in history["test"]]
        selected = {}
        for key in ordered("xquad", (ru.keys() & de.keys()) - used_questions):
            title = ru[key][0]
            if title not in titles or title in selected or de[key][0] != title:
                continue
            texts = {canonical(text) for qa in self.qa for text in qa[key][1:3]}
            if texts & used_texts:
                continue
            if any(len(tokenizer.encode(qa[key][1]).ids) > 1200 for qa in self.qa):
                continue
            selected[title] = key
            used_texts.update(texts)
        math = ordered("mgsm", set(range(1, 251)) - used_math)
        codes = ordered("code", (self.py.keys() & self.js.keys()) - used_code)
        if min(len(paragraphs), len(selected), len(math), len(codes)) < 12:
            raise ValueError("Not enough fresh parallel examples to construct all 12 blocks")
        return [Block(paragraphs[i], selected[title], math[i], codes[i])
                for i, title in enumerate(titles)]

    def groups(self, block):
        return {
            "translation": self.urls[block.flores - 1],
            "qa": self.qa[0][block.xquad][0],
            "math": str(block.mgsm),
            "code": str(block.humaneval),
        }

    def prompts(self, b):
        """Yield task, ID, unrendered prompt and reference in the original within-block order."""
        start = b.flores - 1
        if not self.urls[start] or self.urls[start] != self.urls[start + 1]:
            raise ValueError(f"FLORES sentences from different articles at {b.flores}")
        passage = [" ".join(x[start:start + 2]) for x in self.texts[:4]]
        for j, (pair, header) in enumerate((
            ("en-ru", "Переведи на русский. Верни только перевод."),
            ("ru-es", "Traduce al español. Devuelve solo la traducción."),
            ("es-de", "Übersetze ins Deutsche. Gib nur die Übersetzung aus."),
        )):
            yield "translation", f"flores-{pair}/{b.flores}", header + "\n\n" + passage[j], passage[j + 1]
        for qa, (lang, header) in zip(self.qa, (
            ("ru", "Ответь на вопрос короткой фразой из текста."),
            ("de", "Antworte mit einer kurzen Textstelle aus dem Absatz."),
        ), strict=True):
            _, context, query, refs = qa[b.xquad]
            yield "qa", f"xquad-{lang}/{b.xquad}", f"{header}\n\n{context}\n\n{query}", refs
        for lang, header in (
            ("ru", "Реши задачу кратко. В конце укажи числовой ответ."),
            ("es", "Resuelve brevemente y termina con el resultado numérico."),
            ("ja", "簡潔に解き方を説明し、最後に答えを数字で書いてください。"),
        ):
            query, ref = self.math[lang][b.mgsm - 1]
            yield "math", f"mgsm-{lang}/{b.mgsm}", header + "\n\n" + query, ref
        for source, lang, cell in ((self.py, "Python", "humaneval-py"), (self.js, "JavaScript", "multiple-js")):
            header = f"Implement this {lang} function. Return the complete function only, with no explanation."
            yield "code", f"{cell}/{b.humaneval}", header + "\n\n" + source[b.humaneval], None


def prompt_texts(prompt):
    """Match both the complete prompt and its payload after the first instruction."""
    return canonical(prompt), canonical(prompt.split("\n\n", 1)[-1])


def exclusions(sources, history):
    """Check all reconstructed IDs, source groups and prompts against the archived TSVs."""
    records, banned, urls = [], set(), set()
    for part, blocks in history.items():
        for index, block in enumerate(blocks):
            groups = sources.groups(block)
            urls.add(groups["translation"])
            for family, key, prompt, _ in sources.prompts(block):
                group_hash = digest(groups[family])
                records.append("\t".join((part, str(index), key, group_hash, digest(prompt))))
                banned.update(prompt_texts(prompt))
    expected = MANIFEST["archive"]["groups_and_prompts_sha256"]
    if len(records) != 840 or digest("\n".join(sorted(records))) != expected:
        raise ValueError("The reconstructed inputs differ from the 840 historical prompts")
    return banned, urls


def panels(sources, history, tokenizer, urls):
    """Shuffle within a group, keeping all language variants in the same split."""
    old_count = sum(len(part) for part in history.values())
    parts = (
        ("train", history["train"], TRAIN_SEED),
        ("cal", history["cal"], TRAIN_SEED + len(history["train"])),
        ("test", sources.fresh_blocks(tokenizer, history), TEST_SEED + old_count),
    )
    groups = set()
    for part, blocks, seed in parts:
        batches = []
        for index, block in enumerate(blocks):
            source_groups = sources.groups(block)
            if groups.intersection(source_groups.items()):
                raise ValueError(f"Repeated source in {part} block {index}")
            groups.update(source_groups.items())
            urls.add(source_groups["translation"])
            batch = list(sources.prompts(block))
            random.Random(seed + index).shuffle(batch)
            batches.append(batch)
        yield part, batches
    yield "mixed", [[("mixed", *sample)] for sample in mixed_cases()]


def build_inputs(cache, tokenizer, out):
    """Freeze the panel and return exclusion sets for computing vocabulary frequencies."""
    sources = Sources(cache)
    previous = previous_blocks()
    banned, urls = exclusions(sources, previous)
    prompts = set()
    out.mkdir(parents=True, exist_ok=True)
    records = ["split\tblock\tposition\tfamily\tid\tprompt_sha256\tinput_tokens\tids_sha256"]
    for part, batches in panels(sources, previous, tokenizer, urls):
        inputs, references = [], {}
        for block, batch in enumerate(batches):
            for position, (family, key, prompt, reference) in enumerate(batch):
                normalized, body = prompt_texts(prompt)
                if normalized in prompts or (part in {"test", "mixed"} and normalized in banned):
                    raise ValueError(f"Duplicate input {key}")
                prompts.add(normalized)
                banned.update((normalized, body))
                ids = tokenizer.encode(render(prompt), add_special_tokens=False).ids
                limit = 512 if part == "mixed" else 128
                if len(ids) + limit + 9 > 2048:
                    raise ValueError(f"Context limit exceeded for {key}")
                if ids[0] != 151644 or ids[-4:] != [151667, 271, 151668, 271]:
                    raise ValueError(f"Invalid chat template for {key}")
                inputs.append(dict(block=block, position=position, id=key, family=family,
                                   prompt=prompt, tokens=ids))
                references[key] = reference
                ids_hash = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
                fields = [part, block, position, family, key, digest(prompt), len(ids), ids_hash]
                records.append("\t".join(map(str, fields)))
        if len(inputs) != len(references) or len(inputs) != SIZES[part]:
            raise ValueError(f"Invalid panel or repeated IDs in {part}")
        for suffix, data in (("", inputs), ("-refs", references)):
            text = json.dumps(data, ensure_ascii=False) + "\n"
            (out / f"{part}{suffix}.json").write_bytes(text.encode("utf-8"))
        print(f"{part}: {len(inputs)} prompts, max {max(len(r['tokens']) for r in inputs)} input IDs")
    (out / "panel.tsv").write_bytes(("\n".join(records) + "\n").encode("utf-8"))
    return banned, urls
