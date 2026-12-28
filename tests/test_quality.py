"""Synthetic first-pass quality checks. No model outputs or code execution."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from evaluation import quality

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = Path(os.environ.get("QWEN_DATA_CACHE", ROOT / "tmp/inputs-cache")) / "tokenizer.json"
TICKS = chr(96) * 3


class Bytes:
    """One token per byte, including split Unicode characters. 256 is an invisible EOS."""
    @staticmethod
    def decode(ids, *, skip_special_tokens):
        return bytes(i for i in ids if not skip_special_tokens or i != 256).decode("utf-8", "replace")


def response(family, text, *, mode="ar", stop="eos", ident="synthetic"):
    tokens = list(text.encode("utf-8"))
    if stop == "eos":
        tokens.append(256)
    return dict(id=ident, family=family, split="mixed" if family == "mixed" else "test",
                block=0, position=0, mode=mode, rep=0, stop=stop, tokens=tokens)


class QualityTest(unittest.TestCase):
    def test_normalization_and_nonfirst_qa_reference(self):
        scores = quality.score("qa", "", ["x", "Straße Neu"], " «STRASSE\u00a0NEU!» ", "eos")
        self.assertTrue(scores["exact"])
        self.assertFalse(quality.score("qa", "", ["München"], "in München", "eos")["exact"])

    def test_mgsm_needs_final_integer_and_eos(self):
        self.assertEqual(quality.last_number("30 − 20. Ответ: −１\u202f２００."), -1200)
        self.assertEqual(quality.last_number("Resultado: 2.350"), 2350)
        self.assertEqual(quality.last_number("-8,0"), -8)
        self.assertIsNone(quality.last_number("Попробуем 2. Затем 3,5."))
        self.assertIsNone(quality.last_number("пусто"))
        self.assertTrue(quality.score("math", "", "42", "6 × 7 = 42", "eos")["correct"])
        self.assertFalse(quality.score("math", "", "42", "6 × 7 = 42", "limit")["correct"])

    @unittest.skipUnless(importlib.util.find_spec("sacrebleu"), "Install evaluation/requirements.txt")
    def test_chrf2_is_a_mean_over_sentences(self):
        rows = [response("translation", "Пример ответа", ident="a"),
                response("translation", "XYZ", ident="b", stop="limit")]
        prompts = [dict(id=row["id"], prompt="", family="translation") for row in rows]
        refs = {"a": "Пример ответа", "b": "другая строка"}
        scores = quality.evaluate(rows, prompts, refs, Bytes())
        self.assertAlmostEqual(scores[0]["scores"]["chrf2"], 100)
        table = quality.summarize(scores)["ar"]["translation"]
        self.assertAlmostEqual(table["value"], 50)
        self.assertEqual((table["n"], table["limit"]), (2, 1))

    def test_named_python_function_and_syntax(self):
        prompt = "Return only the function.\n\ndef solve(x):\n    pass"
        code = "raise RuntimeError('never run')\ndef solve(x):\n    return x"
        self.assertTrue(quality.score_code(f"{TICKS}python\n{code}\n{TICKS}", prompt))
        self.assertFalse(quality.score_code("def solve():\n", prompt))
        self.assertFalse(quality.score_code("def another(): pass", prompt))
        self.assertFalse(quality.score_code("class C:\n    def solve(x): pass", prompt))

    @unittest.skipUnless(shutil.which("node"), "JavaScript syntax checks require Node.js")
    def test_javascript_syntax_only(self):
        prompt = "function f(x) {"
        self.assertTrue(quality.score_code("function f(x) { return x }\nthrow Error()", prompt))
        self.assertFalse(quality.score_code("function f(x) { return x", prompt))
        self.assertFalse(quality.score_code("function g(x) { return x }", prompt))

    def test_first_pass_order_cache_and_safe_node_invocation(self):
        text = "function cached(x) { return x + 1 }"
        prompts = [dict(id="synthetic", family="code", prompt="function cached(x) {")]
        rows = [response("code", text, mode=m, stop=s)
                for m, s in (("round", "eos"), ("ar", "eos"), ("once", "limit"))]
        quality.code_syntax.cache_clear()
        with patch("evaluation.quality.subprocess.run") as check:
            check.return_value.returncode = 0
            records = quality.evaluate(rows, prompts, {"synthetic": None}, Bytes())
            check.assert_called_once()
            self.assertEqual(check.call_args.args[0], ["node", "--check", "--input-type=commonjs"])
            self.assertEqual(check.call_args.kwargs["input"], text.encode())
            self.assertEqual(set(check.call_args.kwargs["env"]), {"PATH"})
        self.assertEqual(len(records), len(rows))
        for row, record in zip(rows, records, strict=True):
            self.assertEqual({k: v for k, v in row.items() if k != "tokens"},
                             {k: v for k, v in record.items() if k != "scores"})
        self.assertNotIn(text, json.dumps(records))
        table = quality.summarize(records)
        self.assertEqual(table["once"]["code"], dict(n=1, limit=1, metric="syntax", value=1))
        self.assertEqual(table["ar"]["code"]["limit"], 0)

    def test_rejects_repeated_pass_or_misaligned_prompt(self):
        row = response("math", "42")
        prompts = [dict(id="synthetic", family="math", prompt="", block=0)]
        for change in ({"rep": 1}, {"block": 1}, {"family": "qa"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                quality.evaluate([{**row, **change}], prompts, {"synthetic": "42"}, Bytes())


class MixedTest(unittest.TestCase):
    before = "Сначала дадим определение.\n"
    fence = f"{TICKS}python\ndef f(x):\n    return x\n{TICKS}"
    after = "\nЗатем подставим число 4."

    @staticmethod
    def evaluate(text):
        rows = [response("mixed", text)]
        prompts = [dict(id="synthetic", family="mixed", prompt="")]
        refs = {"synthetic": {"function": "f"}}
        return quality.evaluate(rows, prompts, refs, Bytes())[0]

    def test_multibyte_fences_and_eos(self):
        record = self.evaluate(self.before + self.fence + self.after)
        start = len(self.before.encode())
        end = start + len(self.fence.encode())
        self.assertTrue(record["scores"]["structure"])
        self.assertEqual(record["segments"], {"explanation": [0, start], "code": [start, end],
                                              "walkthrough": [end, end + len(self.after.encode())]})
        self.assertEqual(quality.summarize([record])["ar"]["mixed"]["value"], 1)

    def test_missing_parts_and_invalid_declarations(self):
        valid = self.before + self.fence + self.after
        for bad in (self.fence + self.after, self.before + self.fence, valid.replace("def f", "def z"),
                    valid.replace("python", "js"), valid.replace("def f", "bad syntax")):
            with self.subTest(text=bad):
                record = self.evaluate(bad)
                self.assertFalse(record["scores"]["structure"])
                self.assertIsNotNone(record["segments"])
        for bad in ("no code", self.before + self.fence[:-3], valid + "\n" + self.fence):
            record = self.evaluate(bad)
            self.assertFalse(record["scores"]["structure"])
            self.assertIsNone(record["segments"])

    @unittest.skipUnless(importlib.util.find_spec("tokenizers") and TOKENIZER.is_file(),
                         "Supply the cached Qwen tokenizer for the real boundary check")
    def test_actual_ids_instead_of_retokenized_offsets(self):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(TOKENIZER))

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False).ids

        # A generated sequence can represent three backticks with three separate IDs.
        before, after = encode("Explicación.\n"), encode("\nAhora usamos f(4).")
        ticks = encode(chr(96)) * 3
        code = ticks + encode("python\ndef f(x): return x\n") + ticks
        ids = before + code + after + [151645]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        self.assertNotEqual(ids[:-1], encode(text))
        scores, bounds = quality.score_mixed(tokenizer, ids, text, {"function": "f"})
        self.assertTrue(scores["structure"])
        self.assertEqual(bounds["code"], [len(before), len(before) + len(code)])
        self.assertEqual(bounds["walkthrough"][1], len(ids) - 1)
