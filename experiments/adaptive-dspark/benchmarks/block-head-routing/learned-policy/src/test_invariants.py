"""Small, synthetic tests. No generation or model fitting."""
from collections import Counter
import itertools
import unittest

import numpy as np

from controls import HEADS, MODES, check_trace, cost, measure, native_acceptance, schedule
from events import audit_native, intervals
from policy import expected, optimum, target
from metrics import auc, first_action_and_shuffle, oracle_by_prompt, pair, report, weights, crossing, examples
from metrics import action_sets, path_calibration, path_sensitivity
from types import SimpleNamespace
import json
from features import Confidence, D, segment


class RoutingTests(unittest.TestCase):
    def test_calibration_path_diagnostics(self):
        a = np.array([[4, 2, 0, 3, 1], [1, 2, 0, 0, 2], [1, 0, 0, 1, 1]], dtype="i1")
        y = np.repeat(a[..., None], 2, axis=2)
        cost = np.array([4., 3., 2., 2., 2.])
        block = np.arange(3)
        cycles = [3, 4, 7, 5, 6]
        live = {k: dict(cycles=n, decode_ids=9, tps=9000/(n*c))
                for k, n, c in zip(HEADS, cycles, cost, strict=True)}
        cal = path_calibration(y, cost, live)
        self.assertEqual(cal["lost"], [0, 3, 6, 2, 3])
        self.assertAlmostEqual(cal["extra_cycles_per_lost_id"][1], 1/3)
        for i, h in enumerate(HEADS):
            choice = np.full(len(y), i)
            info = path_sensitivity(cal, y, cost, choice, block, weights(3))
            for kind in ("uniform_by_head", "by_shortfall"):
                self.assertAlmostEqual(info[kind]["ratio"], live[h]["tps"]/live["stock"]["tps"])
        self.assertIsNone(path_sensitivity(cal, y, cost, block*0, block,
                                           weights(3))["break_even_ms_per_lost_id"])

    def test_restricted_choices_keep_the_original_price(self):
        cost = [5., 4., 3., 3., 3.]
        cal = dict(effective_ms=cost, extra_cycles_per_lost_id=[0., .3, .7, .8, .4])
        policy = dict(prices=cost, heads=list(range(5)), **{"lambda": .5})
        mu = np.array([[5., 3., 2., 2., 3.], [3., 3., 4., 5., 1.], [2., 4., 2., 2., 2.]])
        y = np.repeat((mu-1).astype("i1")[..., None], 2, axis=2)
        s = SimpleNamespace(y=y, block=np.arange(3), panel=np.array(["public"]*3))
        sets, path = action_sets(s, "public", mu, np.array([0, 3, 1]), policy, cal)
        self.assertEqual(sets["stock_fr32"]["vs_stock"]["counts"], [1, 2, 0, 0, 0])
        self.assertEqual(sets["pruned"]["vs_stock"]["counts"], [0, 1, 0, 1, 1])
        self.assertEqual(path["lost_ids"], 0)
        json.dumps(sets, allow_nan=False)

    def test_optimum(self):
        mu = np.array([[1., 1., 3.], [1., 4., 5.], [4., 5., 5.]])
        cost = np.array([3., 5., 6.])
        rate, choices = optimum(mu, cost)
        best = max(sum(mu[i, h] for i, h in enumerate(a))/sum(cost[list(a)])
                   for a in itertools.product(range(len(cost)), repeat=len(mu)))
        self.assertAlmostEqual(rate, best)
        self.assertAlmostEqual(rate, mu[np.arange(len(mu)), choices].sum()/cost[choices].sum())

    def test_targets(self):
        # If every event were predictable, each parameterization must reconstruct A.
        outcomes = np.array(list(itertools.product(range(5), repeat=5)), dtype=int)
        y = np.stack((outcomes, outcomes), -1)
        for objective in ("conditional", "delta", "retention"):
            values, mask = target(y, objective)
            p = np.where(mask, values, .5).astype("d").clip(1e-10, 1-1e-10)
            pred = expected(np.log(p/(1-p)), objective)
            np.testing.assert_allclose(pred, 1+outcomes, rtol=0, atol=1e-8)

    def test_mask(self):
        y = np.array([[[3, 3], [1, 3], [0, 0], [4, 4], [2, 2]]])
        _, mask = target(y, "conditional")
        self.assertEqual(mask[0, 4:8].tolist(), [1., 0., 0., 0.])
        _, mask = target(y, "delta")
        self.assertEqual(mask[0, 1], 0.)
        self.assertEqual(mask[0, 5], 1.)

    def test_per_request(self):
        mu = np.array([[1., 1., 3.], [1., 4., 5.], [4., 5., 5.]])
        cost = np.array([3., 5., 6.])
        g = np.array([2, 2, 7])
        act = oracle_by_prompt(mu, cost, g)
        self.assertEqual(act[0], act[1])
        best = max(sum(mu[i, h] for i, h in enumerate((a, a, b)))/(2*cost[a]+cost[b])
                   for a, b in itertools.product(range(len(cost)), repeat=2))
        self.assertAlmostEqual(best, mu[np.arange(len(mu)), act].sum()/cost[act].sum())

    def test_rank(self):
        labels = np.array([True, True, False, False])
        self.assertEqual(auc(labels, np.array([3, 5, 1, 2])), 1.)
        self.assertEqual(auc(labels, np.array([1, 1, 1, 1])), .5)
        self.assertEqual(auc(labels, np.array([0, 0, 1, 1])), 0.)

    def test_pair(self):
        y = np.tile(np.array([[[1, 1], [1, 2], [2, 2], [1, 1], [3, 3]]]), (6, 1, 1))
        cost = np.array([4., 3., 2., 2., 2.])
        a = np.array([0, 0, 0, 2, 2, 2])
        b = np.ones(6, dtype=int)
        g = np.array([0, 0, 0, 3, 4, 4])
        data = pair(y, cost, a, b, g, weights(3))
        self.assertAlmostEqual(data["ratio"], 1.25)
        identical = pair(y, cost, b, b, g, weights(3))
        self.assertEqual(identical["bounds"], [1., 1.])
        self.assertLess(data["bounds"][0], 1.)
        self.assertAlmostEqual(data["overhead_break_even_ms"], .75)
        first, mean = first_action_and_shuffle(g, a, 1+y[:, :, 0], cost)
        self.assertEqual(first.tolist(), a.tolist())
        self.assertAlmostEqual(mean, 15/18)

    def test_report(self):
        n = 12
        h = len(HEADS)
        rng = np.random.default_rng(42)
        y = np.repeat(rng.integers(0, 5, (n*3, h, 1)), 2, axis=2)
        panel = "public"
        prompts = [dict(panel=panel, id=f"sample/{i}", visible=True, fences=i%3, anchors=4) for i in range(n)]
        groups = np.repeat(np.arange(n), 3)
        sample = SimpleNamespace(y=y, prompts=prompts, panel=np.full(len(y), panel),
            block=groups, group=groups, data={"phase": groups%4})
        chosen = rng.integers(h, size=len(y))
        a = {"pilot": chosen, "new": chosen}
        mu = {k: 1.+y[:, :, 0] for k in a}
        fixed_cost = np.array([5., 4., 3., 3., 3.])
        costs = {h_: dict(decode_ms=c, cycles=1) for h_, c in zip(HEADS, fixed_cost)}
        data = dict(winners={panel: "fr32"}, metrics={f"block_{i}": costs for i in range(6)})
        result = report(sample, panel, a, mu, "new", data, {"all": fixed_cost}, 0)
        json.dumps(result, allow_nan=False)
        self.assertAlmostEqual(result["vs_model"]["pilot"]["ratio"], 1.)
        np.testing.assert_allclose(result["joint_ci"], result["models"]["new"]["ci"], atol=1e-14, rtol=0)
        self.assertGreaterEqual(result["oracle"]["ratio"], result["oracle_per_prompt"]["ratio"])

    def test_confidence_ignores_all_draft_ids(self):
        confidence = object.__new__(Confidence)
        confidence.weight = np.ones(D+256, "f")
        confidence.bias = 0.
        confidence.w1 = np.ones((3, 8), dtype=[("scale", "<f2"), ("quant", "i1", (32,))])
        trace = {"prev": np.array([1, 1, 1, 1]), "hidden": np.ones((4, D), "f")}
        offsets = np.array([0])
        score = confidence(trace, offsets, lambda: None)
        np.testing.assert_array_equal(score, [[D+256, D, D]])
        trace["prev"][1:] = 99999
        np.testing.assert_array_equal(confidence(trace, offsets, lambda: None), score)

    def test_transition(self):
        prompts = [dict(id="HumanEval-py/a/ru", panel="mixed", block=1, has_transition=True),
                   dict(id="HumanEval-py/b/es", panel="mixed", block=2, has_transition=False)]
        groups = np.repeat([0, 1], 6)
        phase = np.array([1, 1, 2, 2, 3, 2]*2)
        actions = np.array([0, 0, 3, 3, 0, 1]*2)
        prices = np.array([4., 3., 2., 2., 2.])
        y = np.ones((12, 5, 2), dtype="i1")
        sample = SimpleNamespace(group=groups, prompts=prompts, y=y, panel=np.full(12, "mixed"),
            data=dict(phase=phase, position=np.arange(12), truth=np.zeros((12, 4), "i4"),
                      top=np.zeros((12, 4, 16), "i4")))
        stats = crossing(sample, actions, prices, 1)
        self.assertEqual(stats["matched"], 1)
        self.assertEqual(stats["code_anchors"], 2)
        self.assertEqual(stats["immediately_changed"], 1)
        self.assertAlmostEqual(stats["ratio_vs_keep"], 2.)
        cases = examples(sample, "mixed", actions, y[:, :, 0]+1, prices, 1)
        self.assertIn("saved", cases)
        self.assertIn("mistake", cases)
        self.assertNotIn("longer", cases)
        json.dumps((cases, stats), allow_nan=False)

    def test_schedule(self):
        plan = list(schedule())
        self.assertEqual(len(plan), 36)
        for column in (0, 1):
            self.assertEqual(len({(v[column], v[2]) for v in plan}), len(plan))
        pairs = Counter((a[2], b[2]) for a, b in zip(plan, plan[1:]) if a[0] == b[0])
        self.assertEqual(pairs, Counter(itertools.permutations(MODES, 2)))

    def test_traces(self):
        log = """1 I slot launch_slot_: id  0 | task  0 | processing task, is_child = 0
2 I slot update_slots: id 0 | task 3 | accepted  4/ 4 draft tokens
3 I slot launch_slot_: id  0 | task 80 | processing task, is_child = 0
4 I slot update_slots: id 0 | task 80 | accepted  0/ 4 draft tokens
5 I slot update_slots: id 0 | task 80 | accepted  2/ 3 draft tokens"""
        visits = native_acceptance(log)
        self.assertEqual(visits, [[[4, 4]], [[0, 4], [2, 3]]])
        self.assertTrue(check_trace(dict(timings=dict(draft_cycles=2), accepted=2, proposed=7), visits[1]))
        with self.assertRaises(ValueError):
            native_acceptance(log+" (restore checkpoint)")

    def test_price_and_tps(self):
        def record(i, n, ms):
            return dict(submitted=1, concurrent=1, prompt_ids=[2, 4], id=i, valid_trace=True,
                        timings=dict(predicted_n=n, predicted_ms=ms, draft_cycles=1),
                        seconds=.2, tokens=[1]*n, native_stop="limit")
        records = [record(1, 7, 100), record(2, 3, 10)]
        m = measure(records, {r["id"]: r for r in records})
        self.assertAlmostEqual(m["tps"], 8000/110)
        c = cost({h: dict(m, cycles=i+1) for i, h in enumerate(HEADS)})
        self.assertAlmostEqual(c["gazeta"], 330/12)
        self.assertEqual(c["python"], c["spanish"])

    def test_rescue_and_oov(self):
        # Head 1 recovers the first miss. The W1 input changes at position two.
        top = np.array([[[0, 1, *range(5, 19)], [2, *range(5, 20)],
                         [3, *range(5, 20)], [4, *range(5, 20)]]])
        truth = np.array([[1, 2, 3, 4]])
        masks = np.ones((4, 20), bool)
        masks[1:, 0] = masks[2, 3] = masks[3, 1] = False
        y = intervals(top, truth, masks)
        self.assertEqual(y.tolist(), [[[0, 0], [1, 4], [1, 2], [0, 0]]])

    def test_unobserved_tail(self):
        top = np.tile(np.arange(16), (1, 4, 1))
        truth = np.full((1, 4), 16)
        keep = np.ones((2, 25), bool)
        keep[1, :16] = False
        self.assertEqual(intervals(top, truth, keep).tolist(), [[[0, 0], [0, 4]]])

    def test_markov_bounds_hold_for_arbitrary_rankings(self):
        rng = np.random.default_rng(20261220)
        v = 37
        masks = rng.uniform(size=(7, v)) > .74
        masks[0] = True
        tops, targets, actual = [], [], []
        for _ in range(150):
            rank = np.argsort(rng.normal(size=(4, v, v)), axis=2)
            tokens, winners = [], []
            prev = 1
            for j in range(4):
                ranks = rank[j, prev]
                winners.append(ranks[:16])
                prev = ranks[0]
                tokens.append(ranks[rng.choice([0, 0, 0, 1, 20])])
            counts = []
            for keep in masks:
                prev = 1
                n = 0
                for j, t in enumerate(tokens):
                    ordered = rank[j, prev]
                    proposal = ordered[keep[ordered]][0]
                    if t != proposal:
                        break
                    prev = t
                    n += 1
                counts.append(n)
            tops.append(winners)
            targets.append(tokens)
            actual.append(counts)
        y = intervals(np.asarray(tops), np.asarray(targets), masks)
        self.assertTrue(np.all((y[..., 0] <= actual) & (y[..., 1] >= actual)))

    def test_same_context_audit(self):
        records = [dict(id="r", rendered_ids=[6], tokens=list(range(13)))]
        native = [dict(id="r", mode="python", prompt_ids=[6], tokens=list(range(7))+[99]*6,
                       native_cycles=[[2, 4], [4, 4]], valid_trace=True)]
        arrays = dict(group=[0, 0], position=[0, 3], y=np.full((2, 5, 2), 2))
        audit = audit_native(records, native, arrays)
        self.assertEqual(audit["by_head"]["python"]["checked"], 1)
        self.assertFalse(audit["discrepancies"])

    def test_delimiters(self):
        fence = chr(96)*3
        self.assertEqual(segment(False, [5], [fence]), 0)
        self.assertEqual(segment(False, [124902, 5], ["</think>", fence]), 2)
        self.assertEqual(segment(True, [5, 6, 5], [fence, "return", fence]), 3)
        self.assertEqual(segment(True, [5], ["explanation"]), 1)


if __name__ == "__main__":
    unittest.main()
