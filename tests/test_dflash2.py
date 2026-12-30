"""Contracts for the DFlash2 router and matched experiments."""
import os
from pathlib import Path
import re
import tempfile
import unittest
import zipfile

import numpy as np

from evaluation.analyze import responses
from evaluation.design import DEV, ROOT
from evaluation.dflash2.design import (DSPARK, MAGIC, OLD, PANELS, POLICY, STOCK, methods, requests,
                                       runtime, schedule, select)
from evaluation.dflash2.fit import oracle
from evaluation.dflash2.plan import configuration
from evaluation.dflash2.replay import RESULTS, check_matrix, differences, pairs
from evaluation.dflash2.verify import LATTICE, T, selection_errors, walk
from evaluation.humaneval import panel as human
from evaluation.traces import EVENT, HEADS
from scripts.qwen import generate
from training.qwen import export, load


class DFlash2Test(unittest.TestCase):
    def setUp(self):
        self.selected = dict(fixed="fr32", compact="fr32", fixed8="python")

    def test_unique_balanced_pairs(self):
        planned = {"verify": 45, "pilot": 40, "calibrate": 420, "teacher": 300,
                   "train": 485, "test": 3600, "mixed": 192, "humaneval": 3280}
        for stage, count in planned.items():
            modes = methods(stage, self.selected)
            self.assertEqual(len(modes), len(set(modes)))
            self.assertEqual(requests(stage, self.selected), count)
            if stage in PANELS:
                jobs = list(schedule(stage, self.selected))
                for b in range(16 if stage == "humaneval" else 12):
                    orders = [[m for s, p, j, m in jobs if j == b and p == rep] for rep in (0, 1)]
                    self.assertCountEqual(orders[0], modes)
                    self.assertEqual(orders[0], orders[1][::-1])
        self.assertIn(OLD, methods("test", self.selected))
        self.assertIn(STOCK, methods("test", self.selected))
        for fixed in HEADS:
            cfg = dict(fixed=fixed, fixed8="python")
            self.assertIn(fixed, methods("humaneval", cfg))
            self.assertEqual(requests("humaneval", cfg), 3280 if fixed in ("python", "fr32") else 3608)
        self.assertEqual(requests("mixed", dict(fixed="python", fixed8="python")), 168)

    def test_pretraining_plan_needs_no_winner(self):
        sizes = {p["phase"]: p["of"] for p in configuration("learn")["plan"]}
        self.assertEqual(sizes, dict(setup=1, calibrate=420, teacher=300, train=16, validation=485, audit=1))
        for fixed in HEADS:
            self.assertEqual(requests("train", {"fixed": fixed}), sizes["validation"])

    def test_humaneval_overlap(self):
        history = human.index()
        self.assertEqual([sum(human.in_panel(r["history"], p) for r in history)
                          for p in ("all", "heldout", "unseen")], [164, 134, 68])

    def test_strict_measurement_matrix(self):
        rows = [dict(split=s, rep=p, block=b, mode=m, position=i, id=f"dev/{i}", family="dev",
                     slot=0, tokens=[7, 9], stop="eos",
                     timings=dict(prompt_n=6, cache_n=0, predicted_ms=10, predicted_n=2))
                for s, p, b, m in schedule("verify") for i in range(5)]
        check_matrix(rows, "verify", None)
        for bad in (rows[:-1], [rows[1], *rows[1:]], rows[::-1], [dict(rows[0], slot=1), *rows[1:]]):
            with self.assertRaises(ValueError):
                check_matrix(bad, "verify", None)

    def test_primary_contrast_and_compact_fallback(self):
        selected = dict(self.selected, fixed="full")
        observed = {label: (a, b) for label, a, b in pairs(selected, methods("test", selected))}
        self.assertEqual({k: observed[k] for k in ("H1", "H2", "H3", "H4", "H5")}, {
            "H1": ("fr32", "full"), "H2": ("round", "full"), "H3": ("round", "once"),
            "H4": ("round", STOCK), "H5": ("round", OLD)})

    def test_preserve_first_difference_and_stop_only(self):
        base = dict(id="x", block=0, position=0, rep=1, tokens=[1, 7, 6], stop="eos")
        self.assertEqual(differences([base], [base]), [])
        for tokens, token, at in (([1, 8, 6], 8, 2), ([1], None, 2), ([1, 7, 6], None, None)):
            delta, = differences([dict(base, tokens=tokens, stop="limit")], [base])
            self.assertEqual((delta["first_token"], delta["token"], delta["stop"]), (at, token, "limit"))

    def test_replay_candidate_membership_skips_rejected_suffix(self):
        # Match the first ID. Then miss the second ID inside the top 16 on
        # four heads. A fifth head cannot propose the second ID at all.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            stream = np.zeros(2, dtype=EVENT)
            stream[1]["pos"], stream[1]["request"] = 4, 1
            stream["ids"] = [3, 5, 9, 0]
            lattice = np.zeros((2, 5), dtype=LATTICE)
            lattice["ids"] = np.arange(16)
            lattice["ids"][1, 4, 1, 6] = 18
            stream.tofile(path / "tag.events")
            lattice.tofile(path / "tag.lattice")
            rows = [dict(tag="tag", tokens=[7, 3, 6, 9], split="cal", timings=dict(prompt_n=4))]
            summary = selection_errors(path, rows)
            self.assertEqual(summary, selection_errors(path, rows, archived_events={"tag": stream}))
            self.assertEqual(summary["full"][0]["chosen"], 1)
            self.assertEqual(summary["full"][1]["selector_miss"], 1)
            self.assertEqual(summary["spanish"][1]["missing"], 1)
            self.assertEqual(summary["full"][2]["positions"], 0)

    def test_route_and_instrumentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            model = dict(weights=work/"new", transfer=work/"transfer", fixed="python")
            model["weights"].touch()
            model["transfer"].touch()

            def run(mode, split="test", stage="test"):
                return runtime(work, work, "batch", model, stage, split, mode)

            self.assertEqual(run(STOCK), (STOCK, STOCK, {}, None))
            self.assertEqual(run(OLD)[0], "dspark-4")
            self.assertEqual(run(OLD)[2]["QROUTER_WEIGHTS"], str(DSPARK))
            for mode in (*HEADS, "once", "round", "general", "specialists"):
                backend, actual, env, events = run(mode)
                self.assertEqual((backend, actual), (STOCK, mode))
                self.assertEqual(env["QROUTER_EVENTS"], str(events))
                self.assertFalse({"QROUTER_LATTICE", "QROUTER_LOGITS", "QROUTER_PROFILE",
                                  "QROUTER_STATES"} & env.keys())
            self.assertEqual(run("round")[2]["QROUTER_WEIGHTS"], str(model["weights"]))
            self.assertEqual(run("transfer", "cal", "train")[2]["QROUTER_WEIGHTS"], str(model["transfer"]))
            self.assertEqual(run("shadow", "cal", "train")[1], model["fixed"])
            self.assertIn("QROUTER_SHADOW", run("shadow", "cal", "train")[2])
            self.assertIn("QROUTER_AUDIT", run(STOCK, "dev", "verify")[2])
            self.assertIn("QROUTER_LOGITS", run("teacher", "dev", "verify")[2])
            self.assertNotIn("QROUTER_LOGITS", run("teacher", "cal", "teacher")[2])

    def test_header_prevents_cross_load(self):
        with self.assertRaises(ValueError):
            load(DSPARK, magic=MAGIC)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "router.bin"
            w, cost, rate = load(DSPARK)
            export(path, w, cost, rate, magic=MAGIC)
            with self.assertRaises(ValueError):
                load(path)
            check, other, lam = load(path, magic=MAGIC)
            for k in w:
                np.testing.assert_array_equal(w[k], check[k])
            np.testing.assert_array_equal(cost, other)
            self.assertEqual(rate, lam)

    def test_dflash2_limits_and_unpatched_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "K4/L4"):
                generate(Path(tmp), DEV[2], drafter="dflash2", verification="l2")
            with self.assertRaisesRegex(FileNotFoundError, "dflash2"):
                generate(Path(tmp), DEV[2], drafter="dflash2")

    def test_selector_uses_actual_predecessor_indices(self):
        ids = np.arange(4*T).reshape(4, T) + 6000
        scores = np.zeros((4, T, T))
        scores[0, 0, 4], scores[1, 4, 9], scores[2, 9, 2], scores[3, 2, 8] = 9, 8, 7, 6
        scores[1:, 0, 15] = 20
        self.assertEqual(walk(ids, scores), [6004, 6025, 6034, 6056])

    def test_oracle_and_truncation(self):
        y = np.zeros((2, 5, 2), dtype="i1")
        y[0, 0] = 4
        y[1, 1] = [3, 4]
        bounds = oracle(y, np.ones(5))
        self.assertAlmostEqual(bounds["lower"]["proxy_tps"], 4500)
        self.assertAlmostEqual(bounds["upper"]["proxy_tps"], 5000)
        self.assertAlmostEqual(bounds["lower"]["delta_pct"], 50)
        self.assertEqual(bounds["lower"]["selections"], [1, 1, 0, 0, 0])

    def test_calibration_price_is_weighted_by_round(self):
        rows = []
        for m in methods("calibrate"):
            n = 0 if m == "ar" else 2 if m == "russian" else 1
            ms = 1 if m in ("fr32", "python") else 2
            for i in range(60):
                rows.append(dict(mode=m, id=str(i), tokens=[1, 2], stop="eos",
                                 timings=dict(draft_rounds=n, predicted_ms=ms)))
        selected = select(rows)
        self.assertEqual(selected["selected"], self.selected)
        self.assertEqual(selected["prices_ms"], [2, 1, 1.25, 1.25, 1.25])


WORK = Path(os.environ.get("DFLASH2_RUNTIME", ROOT/"build/dflash2"))


@unittest.skipUnless((WORK / "metal/bin/llama-server").exists() and (POLICY/"router.bin").is_file()
                     and (RESULTS/"data/train/rounds.zip").is_file(), "prepare the DFlash2 runtime first")
class DFlash2MetalTest(unittest.TestCase):
    def test_demo_matches_training_snapshot(self):
        row = next(r for r in responses(RESULTS / "data", "train")[0]
                   if r["split"] == "dev" and r["position"] == 2)
        with zipfile.ZipFile(RESULTS / "data/train/rounds.zip") as archive:
            events = np.frombuffer(archive.read(row["tag"] + ".events"), dtype=EVENT)
        want = [(int(e["pos"]), HEADS[e["chosen"]]) for e in events if e["request"] == 3]
        result, trace = generate(WORK, DEV[2], limit=128, trace=True, drafter="dflash2")
        self.assertEqual((result["tokens"], result["stop_type"]), (row["tokens"], row["stop"]))
        self.assertTrue(want)
        got = []
        for item in trace:
            parsed = re.fullmatch(r"adaptive pos=(\d+) head=(\w+) L=4", item)
            self.assertIsNotNone(parsed)
            got.append((int(parsed[1]), parsed[2]))
        self.assertEqual(want, got)
