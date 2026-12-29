"""Offline checks for Qwen vocabulary packing, mixed references and panel separation."""

from collections import Counter
import importlib.util
from itertools import accumulate, groupby, pairwise
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evaluation.data import render
from evaluation.data.mixed import mixed_cases
from src.qwen_vocabulary import DEFAULT, HEADS, MODEL_SIZE, SPECIAL, TOKEN_COUNT, pack, read_head

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("QWEN_DATA_CACHE", ROOT / "tmp/inputs-cache"))
HAS_DATA_LIBS = all(importlib.util.find_spec(lib) for lib in ("pyarrow", "tokenizers"))


class VocabularyTest(unittest.TestCase):
    def test_equal_width_specialists_change_membership(self):
        ids = {name: set(read_head(DEFAULT, name)) for name in HEADS}
        self.assertEqual(len(ids["russian"] & ids["python"]), 948)
        self.assertEqual(len(ids["python"] - ids["fr32"]), 3731)
        specialists = [ids[head] for head in ("russian", "python", "spanish")]
        self.assertEqual(len(set.intersection(*specialists)), 575)
        self.assertEqual(len(set.union(*specialists)), 21288)

    def test_packed_rows_match_all_four_heads(self):
        names = ("fr32", "russian", "python", "spanish")
        self.assertEqual(list(HEADS.items()), list(zip(names, (32768, 8192, 8192, 8192))))
        with TemporaryDirectory() as work:
            folder = Path(work)
            pack(folder)
            with (folder / "lexicon.bin").open("rb") as stream:
                rank = np.fromfile(stream, "<f8", MODEL_SIZE)
                rows = np.fromfile(stream, "<f4", MODEL_SIZE * 17).reshape(MODEL_SIZE, 17)
                fences = np.fromfile(stream, "S6")
            self.assertEqual(len(fences), MODEL_SIZE)
            self.assertEqual(max(map(len, fences)), 5)
            self.assertTrue(all(set(s) <= {32, 96} for s in np.unique(fences)))
            np.testing.assert_array_equal(rows[:, 0], rank.astype("<f4"))
            np.testing.assert_allclose(np.sort(rank), np.log(np.arange(1, MODEL_SIZE + 1)), rtol=1e-15)
            np.testing.assert_array_equal(rows[TOKEN_COUNT:, 1:], 0)
            np.testing.assert_array_equal(np.unique(rows[:, 1:]), [0, 1])
            for i, name in enumerate(names, 1):
                ids = read_head(folder, name)
                np.testing.assert_array_equal(ids[:14], SPECIAL)
                np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(rows[:, i]))
                if name == "fr32":
                    np.testing.assert_array_equal(ids, np.argsort(rank)[:32768])
            self.assertFalse(np.array_equal(rows[:, 2], rows[:, 3]))
            self.assertFalse(np.array_equal(rows[:, 2], rows[:, 4]))
            self.assertFalse(np.array_equal(rows[:, 3], rows[:, 4]))

    def test_rejects_duplicate_and_padding_ids(self):
        ids = read_head(DEFAULT, "python")
        with TemporaryDirectory() as work:
            folder = Path(work)
            for bad_id in (ids[0], TOKEN_COUNT, -1):
                ids[-1] = bad_id
                ids.tofile(folder / "python.i32")
                with self.subTest(id=bad_id), self.assertRaises(ValueError):
                    read_head(folder, "python")


class MixedTest(unittest.TestCase):
    def test_template_preserves_user_prompt(self):
        prompt = "\n  Текст\n"
        self.assertEqual(render(prompt), "<|im_start|>user\n\n  Текст\n<|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_all_72_reference_results(self):
        # Independent implementations check the hand-written examples without executing model code.
        answers = {
            "count_restarts": lambda xs: sum(a > b for a, b in pairwise(xs)),
            "batch_totals": lambda xs, n: [sum(xs[i:i+n]) for i in range(0, len(xs), n)],
            "first_shortage": lambda s, xs: next((i for i, n in enumerate(accumulate(xs)) if n > s), -1),
            "runs_of_silence": lambda xs: [len(list(g)) for v, g in groupby(xs) if v == 0],
            "peak_indices": lambda xs: [i for i in range(1, len(xs)-1) if xs[i-1] < xs[i] > xs[i+1]],
            "extra_pages": lambda xs, k: sum(max(0, v-k) for v in xs),
            "days_to_target": lambda xs, k: next(
                (i for i, n in enumerate(accumulate(xs, initial=0)) if n >= k), -1),
            "adjacent_gaps": lambda xs: [b-a for a, b in pairwise(xs)],
            "clamp_readings": lambda xs, a, b: [max(a, min(x, b)) for x in xs],
            "late_positions": lambda xs, ys: [i for i, (x, y) in enumerate(zip(xs, ys)) if x > y],
            "rotate_queue": lambda xs, k: [xs[(i+k) % len(xs)] for i in range(len(xs))],
            "occupied_slots": lambda pairs, t: sum(a <= t < b for a, b in pairs),
        }
        mixed = list(mixed_cases())
        self.assertEqual(Counter(ref["language"] for _, _, ref in mixed), {"ru": 6, "es": 6})
        self.assertEqual({ref["function"] for _, _, ref in mixed}, set(answers))
        for key, prompt, ref in mixed:
            name = ref["function"]
            for field in ("examples", "tests"):
                self.assertEqual(len(ref[field]), 3)
                for case in ref[field]:
                    with self.subTest(task=key, args=case["args"]):
                        self.assertEqual(answers[name](*case["args"]), case["expected"])
                        call = f"{name}({', '.join(map(str, case['args']))})"
                        self.assertEqual(call in prompt, field == "examples")


@unittest.skipUnless(HAS_DATA_LIBS, "Install evaluation/data/requirements.txt for panel tests")
class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from evaluation.data.prepare import HERE, VOCAB_ONLY, get_sources

        files = set(json.loads((HERE / "sources.json").read_bytes())) - VOCAB_ONLY
        missing = [name for name in files | {"tokenizer.json"} if not (CACHE / name).is_file()]
        if missing:
            raise unittest.SkipTest("Supply panel files in QWEN_DATA_CACHE or tmp/inputs-cache")
        cls.tokenizer = get_sources(CACHE, download=False, rebuild_vocab=False)

    def test_hashes_order_and_counts(self):
        from evaluation.data.panel import MANIFEST, SIZES, build_inputs
        from src.qwen_vocabulary import digest

        with TemporaryDirectory() as work:
            folder = Path(work)
            banned, urls = build_inputs(CACHE, self.tokenizer, folder)
            self.assertEqual(len(urls), 96)
            self.assertEqual(len(banned), 2 * (840 + 120 + 12))
            for filename, expected in MANIFEST["inputs"].items():
                self.assertEqual(digest(folder / filename), expected)
            for part, size in SIZES.items():
                rows = json.loads((folder / f"{part}.json").read_bytes())
                width = 1 if part == "mixed" else 10
                self.assertEqual(len(rows), size)
                for i, row in enumerate(rows):
                    self.assertEqual((row["block"], row["position"]), divmod(i, width))
                for start in range(0, size, width):
                    counts = Counter(r["family"] for r in rows[start:start+width])
                    expected = {"translation": 3, "qa": 2, "math": 3, "code": 2}
                    self.assertEqual(counts, {"mixed": 1} if part == "mixed" else expected)

    def test_source_groups_and_question_texts(self):
        from evaluation.data.panel import Sources, canonical, previous_blocks

        sources = Sources(CACHE)
        history = previous_blocks()
        old = [b for part in history.values() for b in part]
        fresh = sources.fresh_blocks(self.tokenizer, history)
        self.assertEqual(len(fresh), 12)
        for family in ("translation", "math", "code"):
            previous = {sources.groups(b)[family] for b in old}
            current = {sources.groups(b)[family] for b in fresh}
            self.assertEqual(len(current), 12)
            self.assertFalse(previous & current)
        for language in sources.qa:
            prior_titles = {language[b.xquad][0] for b in history["train"] + history["cal"]}
            test_titles = {language[b.xquad][0] for b in fresh}
            self.assertFalse(prior_titles & test_titles)
            self.assertEqual(test_titles, {language[b.xquad][0] for b in history["test"]})
            for index in (1, 2):  # paragraph, question
                old_texts = {canonical(language[b.xquad][index]) for b in old}
                new_texts = {canonical(language[b.xquad][index]) for b in fresh}
                self.assertEqual(len(new_texts), 12)
                self.assertFalse(old_texts & new_texts)
