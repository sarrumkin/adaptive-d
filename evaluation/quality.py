"""First-pass task quality, independent of decoding speed and token parity.

The code metrics check syntax and the requested declaration. They never run answers.
Mixed also checks for text on both sides of one Python fence. It does not grade
the explanation, its language, or correctness on the example calls.
"""

import ast
from bisect import bisect_left
from decimal import Decimal, InvalidOperation
from functools import cache, lru_cache
import os
import re
import subprocess
import unicodedata

METRICS = {"translation": "chrf2", "qa": "exact", "math": "correct",
           "code": "syntax", "mixed": "structure"}
NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:[,. ]\d{3})+(?!\d)|\d+)(?:[.,]\d+)?")
FUNCTION = re.compile(r"^(function|def)\s+([A-Za-z_]\w*)\s*\(", re.MULTILINE)
FENCE = re.compile(r"^[ \t]*(?P<ticks>\x60{3,})(?P<label>[^\r\n]*)\r?$", re.MULTILINE)


@cache
def translation_metric():
    from sacrebleu.metrics import CHRF
    return CHRF(char_order=6, word_order=0, beta=2, lowercase=False, whitespace=False)


def normalize(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return text.strip(" \"'«»“”.,?!:;。")


def last_number(text):
    """Return the last numeric result only if it represents an integer."""
    matches = NUMBER.findall(unicodedata.normalize("NFKC", text).replace("−", "-"))
    if not matches:
        return None
    token = matches[-1]
    # Keep the original MGSM convention for thousands separators in all three languages.
    if re.fullmatch(r"[-+]?[1-9]\d{0,2}(?:[,.\s]\d{3})+", token):
        token = re.sub(r"[,.\s]", "", token)
    try:
        number = Decimal(token.replace(" ", "").replace(",", "."))
    except InvalidOperation:
        return None
    return int(number) if number == number.to_integral_value() else None


def fence_pair(text):
    """A single Markdown block, delimited by backticks on lines of their own."""
    matches = list(FENCE.finditer(text))
    if len(matches) != 2:
        return None
    opening, closing = matches
    if closing["label"].strip() or len(closing["ticks"]) < len(opening["ticks"]):
        return None
    return opening, closing


@lru_cache(maxsize=512)
def code_syntax(code, name, python):
    """Check a named Python definition or JavaScript function declaration once per answer."""
    if python:
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            return False
        return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
                   for n in tree.body)
    if not re.search(r"^\s*(?:async\s+)?function\s+" + re.escape(name) + r"\s*\(", code, re.M):
        return False
    # Node reads stdin in syntax-check mode. Drop inherited NODE_OPTIONS and preloads.
    check = subprocess.run(["node", "--check", "--input-type=commonjs"],
                           input=code.encode("utf-8"), capture_output=True, timeout=5,
                           env={"PATH": os.environ.get("PATH", os.defpath)})
    return check.returncode == 0


def score_code(text, prompt):
    declaration = FUNCTION.search(prompt)
    if not declaration:
        raise ValueError("Code prompt has no function signature")
    code = text.strip()
    pair = fence_pair(code)
    if pair and pair[0].start() == 0 and pair[1].end() == len(code):
        code = code[pair[0].end():pair[1].start()].strip()
    return code_syntax(code, declaration[2], declaration[1] == "def")


def segment_bounds(tokenizer, ids, text, opening, closing):
    """Half-open response-ID spans. Include both fence tokens and omit trailing EOS."""
    def token_count(char_count):
        # Re-encoding can merge tokens and single-token decoding can split a UTF-8 character.
        # Search the actual decoded prefixes for the first one containing this fence byte.
        prefix = text[:char_count]

        def contains(n):
            return tokenizer.decode(ids[:n], skip_special_tokens=True).startswith(prefix)

        return bisect_left(range(len(ids) + 1), True, key=contains)

    start = token_count(opening.start("ticks") + 1) - 1
    end = token_count(closing.end("ticks"))
    visible = len(ids)
    while visible and not tokenizer.decode([ids[visible - 1]], skip_special_tokens=True):
        visible -= 1
    if not 0 <= start < end <= visible:
        raise ValueError("Markdown fences do not align with the decoded output")
    return {"explanation": [0, start], "code": [start, end], "walkthrough": [end, visible]}


def score_mixed(tokenizer, ids, text, reference):
    pair = fence_pair(text)
    if not pair:
        return {"structure": False, "explanation": False, "code": False, "walkthrough": False}, None
    opening, closing = pair
    explanation = any(ch.isalpha() for ch in text[:opening.start()])
    walkthrough = any(ch.isalpha() for ch in text[closing.end():])
    source = text[opening.end():closing.start()].strip()
    code = (opening["label"].strip().casefold() == "python"
            and code_syntax(source, reference["function"], True))
    scores = dict(structure=explanation and code and walkthrough, explanation=explanation,
                  code=code, walkthrough=walkthrough)
    return scores, segment_bounds(tokenizer, ids, text, opening, closing)


def score(family, prompt, reference, text, stop):
    if family == "translation":
        return {"chrf2": translation_metric().sentence_score(text, [reference]).score}
    if family == "qa":
        answer = normalize(text)
        return {"exact": any(answer == normalize(ref) for ref in reference)}
    if family == "math":
        given, gold = last_number(text), last_number(reference)
        if gold is None:
            raise ValueError("MGSM reference must contain a numeric answer")
        return {"given": given, "gold": gold, "correct": stop == "eos" and given == gold}
    if family == "code":
        return {"syntax": score_code(text, prompt)}
    raise ValueError(f"Unknown task family {family!r}")


def evaluate(rows, prompts, references, tokenizer):
    """Score one split at rep=0, preserving order and IDs without saving response text."""
    inputs = {p["id"]: p for p in prompts}
    if len(inputs) != len(prompts):
        raise ValueError("Repeated prompt ID")
    records, answers = [], {}
    for row in rows:
        key = row["id"]
        prompt = inputs[key]
        if row.get("rep", 0) != 0:
            raise ValueError("Quality is defined on the first pass only")
        if any(row[k] != prompt[k] for k in ("family", "block", "position") if k in row and k in prompt):
            raise ValueError(f"Response and source metadata differ for {key}")
        family, ids, stop = row["family"], row["tokens"], row["stop"]
        identity = key, stop, tuple(ids)
        if identity not in answers:
            text = tokenizer.decode(ids, skip_special_tokens=True)
            if family == "mixed":
                answers[identity] = score_mixed(tokenizer, ids, text, references[key])
            else:
                answers[identity] = score(family, prompt["prompt"], references[key], text, stop), None
        scores, segments = answers[identity]
        fields = ("id", "mode", "family", "split", "block", "position", "rep", "stop")
        record = {field: row[field] for field in fields if field in row}
        record["scores"] = scores.copy()
        if family == "mixed":
            record["segments"] = segments
        records.append(record)
    return records


def summarize(records):
    """By mode and family, report mean sentence chrF2 or the number of successes."""
    summary = {}
    for row in records:
        family = row["family"]
        metric = METRICS[family]
        by_family = summary.setdefault(row["mode"], {})
        item = by_family.setdefault(family, dict(n=0, limit=0, metric=metric, value=0))
        item["n"] += 1
        item["limit"] += row["stop"] == "limit"
        item["value"] += row["scores"][metric]
    for by_family in summary.values():
        if "translation" in by_family:
            item = by_family["translation"]
            item["value"] /= item["n"]
    return summary
