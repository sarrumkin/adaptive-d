"""Fix fresh, article-disjoint Gazeta test inputs for the vocabulary control."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[2]
SALT = "gazeta-language-control-20261203/"

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def canonical(url):
    u = urlsplit(url)
    return u.netloc.lower().removeprefix("www.") + u.path.rstrip("/")

def freeze():
    old = json.loads((STUDY / "data/inputs.json").read_bytes())
    extension = json.loads((STUDY / "gazeta-60/inputs.json").read_bytes())
    exclusions = json.loads((STUDY / "data/exclude.json").read_bytes())
    assets = json.loads((STUDY / "model/assets.json").read_bytes())
    urls = {canonical(u) for u in exclusions["urls"]}
    excerpts = set(exclusions["prefix_sha256"])
    for stage in (old, extension):
        for key in ("test", "reserve", "calibration", "selection"):
            for item in stage.get(key, []):
                urls.add(canonical(item["url"]))
                excerpts.add(item["excerpt_sha256"])
    head, body = old["test"][0]["text"].split("\n\n", 1)
    footer = body[2000:]
    tokenizer = Tokenizer.from_file(str(STUDY / "local-assets/tokenizer.json"))
    candidates = []
    for split in ("train", "val", "test"):
        h = hashlib.sha256()
        name = f"gazeta_{split}.jsonl"
        with (STUDY / "local-assets/Gazeta" / name).open("rb") as stream:
            for number, line in enumerate(stream, 1):
                h.update(line)
                row = json.loads(line)
                url = canonical(row["url"])
                excerpt = row["text"][:2000]
                fp = sha(excerpt.encode())
                if split != "test":
                    urls.add(url)
                    excerpts.add(fp)
                elif len(excerpt) == 2000 and url not in urls and fp not in excerpts:
                    candidates.append((sha((SALT + url).encode()), number, row["url"], fp, sha(line), excerpt, row["date"]))
        assert h.hexdigest() == assets["dataset"]["files_sha256"][name]
    chosen = []
    for _, number, url, fp, row_sha, excerpt, date in sorted(candidates):
        prompt = head + "\n\n" + excerpt + footer
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if canonical(url) in urls or fp in excerpts or len(ids) + 256 > 2048:
            continue
        chosen.append(dict(line=number, url=url, date=date, row_sha256=row_sha, excerpt_sha256=fp, text=prompt, ids=ids))
        urls.add(canonical(url))
        excerpts.add(fp)
        if len(chosen) == 12:
            break
    assert len(chosen) == 12
    return dict(seed=SALT, warmup=old["warmup"], test=chosen)

if __name__ == "__main__":
    print(json.dumps(freeze(), ensure_ascii=False, indent=1))
