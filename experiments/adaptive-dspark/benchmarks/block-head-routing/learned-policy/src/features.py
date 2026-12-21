"""Causal covariates. This module has no access to any draft ranking or future token."""
from functools import lru_cache
import gzip
import re

import numpy as np

from common import STUDY, read, sha

V = 128000
D = 2048
K = 4
PHASES = ("reasoning", "before", "code", "after")
SCRIPTS = ("digit", "line", "whitespace", "code_punct", "backtick", "ascii_alpha",
           "cyrillic", "cjk", "accent", "underscore", "subword_start", "replacement")


def supports(root):
    study = root/STUDY
    prep = study.parents[2]/"dynaspec/data/prepare"
    fr = prep/"frequency.i32"
    assert sha(fr) == read(prep/"corpus.json")["files"][fr.name]
    freq = np.fromfile(fr, "<i4")
    assert np.array_equal(np.sort(freq), np.arange(V))
    rank = np.empty(V)
    rank[freq] = np.log(np.arange(1, V+1))
    path = study.parents[1]/"free-generation/data/head-ids.json.gz"
    assert sha(path) == "66ea74dcd10f698dbed97f394110120d2bacf43edb8abebb4a71c662a2083e6a"
    with gzip.open(path) as f:
        import json
        small = json.load(f)
    spanish = study.parent/"spanish.i32"
    assert sha(spanish) == "059f703ad84cdc498c1bc4e98b2b072e1a58b1994d02babb0846b96b5f3382f3"
    ids = [np.arange(V), freq[:32768], small["gazeta"], small["python"], np.fromfile(spanish, "<i4")]
    masks = np.zeros((len(ids), V), dtype=bool)
    for h, vocab in enumerate(ids):
        assert min(vocab) >= 0 and max(vocab) < V
        masks[h, vocab] = True
    assert masks.sum(1).tolist() == [V, 32768, 8192, 8192, 8192]
    return masks, rank


def script(text):
    return [any(ch.isdigit() for ch in text), "\n" in text, text.isspace(),
            any(ch in "()[]{}=:+*-<>/|#" for ch in text), chr(96) in text,
            any(ch.isascii() and ch.isalpha() for ch in text),
            any("\u0400" <= ch <= "\u052f" for ch in text),
            any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in text),
            any("\u00c0" <= ch <= "\u02af" for ch in text), "_" in text, text.startswith(" "),
            "\ufffd" in text]


def segment(direct, prefix, pieces):
    # Count only actual Markdown fences outside an open reasoning section.
    last_end = max((i for i, t in enumerate(prefix) if t == 124902), default=-1)
    if last_end < 0 and not direct:
        return 0
    count = "".join(pieces[last_end+1:]).count(chr(96)*3)
    if count == 0:
        return 1
    return 2 if count % 2 else 3


def pilot7(rank, masks, verified):
    recent = verified[-16:]
    return [rank[recent[-1]], rank[recent].mean(), float(len(verified) == 1),
            masks[1, recent[-1]], masks[1, recent].mean(),
            masks[4, recent[-1]], masks[4, recent].mean()]


class Prefix:
    """Token-level indicators can be tabulated once for the entire vocabulary."""
    def __init__(self, root):
        from tokenizers import Tokenizer
        self.masks, self.rank = supports(root)
        path = root/"experiments/drafter-pruning/local-assets/tokenizer.json"
        assert sha(path) == "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"
        self.tok = Tokenizer.from_file(str(path))
        names = ("logrank", "fr", "gazeta", "python", "spanish", *SCRIPTS)
        self.names = ["rank", "rank16", "first", "fr", "fr16", "es", "es16"]
        self.names += [f"{window}_{k}" for window in (
            "current", "last4", "last16", "last64", "prompt", "prompt32") for k in names]
        self.names += ["log_position", "log_prompt", "in_prompt", "in_output",
                       "window_in_prompt", "window_distinct", "rare", "recent_max_rank",
                       "repeated_pair", "repeated_triple", *PHASES]

    @classmethod
    def from_table(cls, table):
        """ID-only inference requires no tokenizer module or device model files."""
        obj = object.__new__(cls)
        obj.rank = table["rank"]
        obj.masks = table["masks"]
        obj.indicators = table["indicators"]
        obj.pieces = table["patterns"][table["piece"]].tolist()
        obj.names = table["names"].tolist()
        return obj

    @lru_cache(maxsize=V)
    def token(self, value):
        if hasattr(self, "indicators"):
            text, flags = self.pieces[value], self.indicators[value]
        else:
            text = self.tok.decode([int(value)], skip_special_tokens=False)
            flags = script(text)
        row = np.array([self.rank[value], *self.masks[1:, value], *flags], dtype=np.float32)
        return row, text

    def export(self, filename, confidence, tick):
        # Preserve only character classes and sequences of backticks for fences.
        flags = np.empty((V, len(SCRIPTS)), bool)
        patterns = {}
        piece = np.empty(V, "i4")
        for i in range(V):
            text = self.tok.decode([i], skip_special_tokens=False)
            flags[i] = script(text)
            code = re.sub("[^"+chr(96)+"]+", " ", text)
            piece[i] = patterns.setdefault(code, len(patterns))
            if i % 1024 == 0:
                tick()
        anchor_terms = np.empty(V, "f")
        for start in range(0, V, 512):
            positions = slice(start, start+512)
            anchor_terms[positions] = confidence.anchor_term(positions)
            tick()
        np.savez_compressed(filename, masks=self.masks, rank=self.rank, names=self.names,
            indicators=flags, patterns=list(patterns), piece=piece, anchor_terms=anchor_terms,
            h_term=confidence.weight[:D], intercept=confidence.bias)

    def request(self, prompt):
        matrix = np.stack([self.token(i)[0] for i in prompt])
        return (set(prompt), len(prompt), matrix.mean(0), matrix[-32:].mean(0),
                prompt[-3:] == [124901, 124902, 8])

    def build(self, request, verified):
        prompt_ids, prompt_n, mean, recent_mean, direct = request
        last = verified[-1]
        local = verified[-16:]
        rows = np.stack([self.token(i)[0] for i in verified[-64:]])
        phase = segment(direct, verified, [self.token(i)[1] for i in verified])
        repeats = [any(verified[j:j+n] == verified[-n:] for j in range(len(verified)-n))
                   for n in (2, 3)]
        extra = [np.log(len(verified)), np.log(prompt_n), last in prompt_ids, last in verified[:-1],
                 sum(t in prompt_ids for t in local)/len(local), len(set(local))/len(local),
                 self.rank[last] > np.log(32768), self.rank[local].max(), *repeats,
                 *(phase == j for j in range(len(PHASES)))]
        x = np.concatenate((pilot7(self.rank, self.masks, verified), rows[-1], rows[-4:].mean(0),
                            rows[-16:].mean(0), rows.mean(0), mean, recent_mean, extra))
        assert x.size == len(self.names) and np.isfinite(x).all()
        return x.astype(np.float32), phase


class Confidence:
    """The first DSpark confidence logit is causal, later W1 inputs are not."""
    def __init__(self, root):
        import sys
        sys.path.insert(0, str(root/"experiments/drafter-pruning/model"))
        from shortlist import GGUF
        path = root/"experiments/drafter-pruning/local-assets/models/LFM2.5-2.6B-DSpark-Q8_0.gguf"
        assert sha(path) == "85a98fafdaf1328b6876fd1360d7ed69e74c6cefc14dd07fb6306e1940386c87"
        model = GGUF(path)
        def tensor(name, kind, shape):
            item = model.by_name[name]
            assert item["dims"] == shape and item["kind"] == kind
            return model.data_start+item["offset"]
        w = tensor("conf_proj.weight", 1, [D+256])
        b = tensor("conf_proj.bias", 0, [1])
        a = tensor("markov_w1.weight", 8, [256, V])
        self.weight = np.fromfile(path, "<f2", count=D+256, offset=w).astype("f")
        self.bias = np.fromfile(path, "<f4", count=1, offset=b)[0]
        q8 = np.dtype([("scale", "<f2"), ("quant", "i1", (32,))])
        self.w1 = np.memmap(path, mode="r", offset=a, dtype=q8, shape=(V, 8))

    def anchor_term(self, ids):
        marks = self.w1[ids]
        markov = (marks["scale"].astype("f")[:, :, None]*marks["quant"]).reshape(-1, 256)
        return markov @ self.weight[D:]

    def __call__(self, trace, offsets, tick):
        blocks = []
        for start in range(0, len(offsets), 256):
            pos = offsets[start:start+256]
            # Read ONLY the already accepted anchor's ID. No proposed previous IDs.
            h = trace["hidden"][pos[:, None]+np.arange(1, K)]
            partial = (h.reshape(-1, D) @ self.weight[:D]).reshape(-1, K-1) + self.bias
            partial[:, 0] += self.anchor_term(trace["prev"][pos])
            blocks.append(partial)
            tick()
        result = np.concatenate(blocks)
        assert np.isfinite(result).all()
        return result
