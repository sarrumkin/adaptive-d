"""Synthetic HumanEval measurements exercise the complete frozen schedule offline."""
import json
import unittest

from evaluation.humaneval.analyze import analyze, check_design, check_response
from evaluation.humaneval.design import METHODS, schedule
from evaluation.humaneval.panel import index
from evaluation.traces import HEADS
from evaluation.humaneval.replication import LFM_METHODS, lfm_index


def measurements(methods=METHODS, panel=None):
    panel = index() if panel is None else panel
    rows = []
    for split, rep, block, mode in schedule(methods):
        for p in panel:
            if int(p["block"]) != block:
                continue
            pos = int(p["position"])
            tokens = [10] * 128 if pos == 0 else [10] * 8 + [151645]
            seconds = (rep + 1) * (1 if mode == "round" else 2)
            timing = dict(predicted_n=len(tokens), predicted_ms=1000 * seconds, cache_n=0,
                          prompt_n=int(p["input_tokens"]))
            heads = []
            if mode != "ar":
                rounds = len(tokens) // 2
                k = {"dspark-3": 3, "eagle3-1": 1}.get(mode, 4)
                timing.update(draft_n=rounds*k, draft_n_accepted=rounds,
                              draft_rounds=rounds, draft_max_actual=k)
                if mode in HEADS:
                    heads = [HEADS.index(mode)] * rounds
                elif mode in ("once", "round"):
                    heads = [pos % 2] * rounds
                    if mode == "round":
                        heads[-1] = 3
            rows.append(dict(mode=mode, block=block, position=pos, rep=rep, split=split, slot=0,
                             family="code", id=p["id"], tokens=tokens, stop="eos" if pos else "limit",
                             timings=timing, wall_s=seconds+.1, heads=heads))
    return rows


class HumanEvalTest(unittest.TestCase):
    def test_paired_estimates_and_disagreements_on_nested_panels(self):
        rows = measurements()
        self.assertEqual(len(rows), 2952)
        first, second = [r for r in rows if r["mode"] == "round"][:2]
        first["stop"] = "eos"
        second["tokens"][0] += 1
        results = analyze(rows)
        json.dumps(results, allow_nan=False)
        for name, count in (("heldout", 134), ("all", 164), ("unseen", 68)):
            panel = results[name]
            self.assertEqual(panel["tasks"], count)
            self.assertEqual(set(panel["methods"]), set(METHODS))
            self.assertEqual(set(panel["contrasts"]), set(METHODS) - {"round"})
            stat = panel["methods"]["round"]
            self.assertEqual(stat["responses"], count * 2)
            self.assertEqual(stat["switches"], count * 2)
            self.assertEqual(stat["choices"]["python"], count * 2)
            self.assertEqual(stat["switched_response_rate"], 1.)
            self.assertEqual(stat["switch_rate"], count * 2 / (stat["rounds"] - count * 2))
            self.assertEqual(stat["acceptance"], .25)
            self.assertEqual(panel["methods"]["once"]["switches"], 0)
            effect = panel["contrasts"]["fr32"]
            self.assertEqual((effect["wins"], effect["blocks"]), (16, 16))
            self.assertAlmostEqual(effect["delta_pct"], 100)
            for value in effect["ci95_pct"] + effect["by_pass_pct"]:
                self.assertAlmostEqual(value, 100)
        stat = results["all"]["methods"]["round"]
        self.assertEqual((stat["mismatched_ids"], stat["mismatched_stops"], stat["mismatched_pairs"]),
                         (1, 1, 2))
        self.assertEqual(stat["limits_by_pass"], [15, 16])
        self.assertEqual(stat["limit_rate"], 31 / 328)
        self.assertEqual(stat["tps"], (32 * 127 + 296 * 8) / (164 * 3))
        self.assertEqual(results["heldout"]["methods"]["round"]["mismatched_pairs"], 1)

    def test_lfm_and_common_masks(self):
        panel = [dict(p, input_tokens=65) for p in lfm_index()]
        rows = measurements(LFM_METHODS, panel)
        self.assertEqual(len(rows), 2624)
        scores = analyze(rows, LFM_METHODS, panel, extra=True)
        self.assertEqual({name: value["tasks"] for name, value in scores.items()},
                         dict(heldout=147, all=164, unseen=114, common=122, v2=152))
        self.assertEqual(scores["heldout"]["contrasts"]["full"]["blocks"], 16)
        qwen = analyze(measurements(), extra=True)
        self.assertEqual(qwen["common"]["tasks"], 122)
        self.assertNotIn("v2", qwen)

    def test_incomplete_duplicated_or_reordered_requests_are_rejected(self):
        rows, panel = measurements(), index()
        for bad in (rows[:-1], rows + rows[-1:], [rows[1], *rows[1:]], rows[::-1]):
            with self.assertRaises(ValueError):
                check_design(bad, METHODS, panel)
        rows[0]["timings"]["prompt_n"] += 1
        with self.assertRaisesRegex(ValueError, "input"):
            check_design(rows, METHODS, panel)

    def test_invalid_times_stops_cache_and_vocabulary_choices_are_rejected(self):
        row = next(r for r in measurements() if r["mode"] == "once")
        for change in (dict(stop="other"), dict(slot=1), dict(tokens=[]), dict(heads=[]),
                       dict(heads=[3, *row["heads"][1:]]), dict(wall_s=float("nan"))):
            with self.assertRaises(ValueError):
                check_response({**row, **change})
        for change in (dict(cache_n=1), dict(predicted_n=0), dict(predicted_ms=0),
                       dict(draft_n_accepted=999)):
            with self.assertRaises(ValueError):
                check_response({**row, "timings": {**row["timings"], **change}})

    def test_alternate_tokenizer_and_stock_server_without_round_counts(self):
        methods = ("ar", "dspark-3", "full", "round")
        panel = [dict(p, input_tokens=int(p["input_tokens"]) + 1) for p in index()]
        rows = measurements(methods, panel)
        for row in rows:
            if row["mode"] == "dspark-3":
                del row["timings"]["draft_rounds"], row["timings"]["draft_max_actual"]
        stats = analyze(rows, methods, panel)["all"]["methods"]
        self.assertEqual(stats["full"]["choices"]["full"], stats["full"]["rounds"])
        self.assertAlmostEqual(stats["dspark-3"]["acceptance"], 1 / 3)
