"""Sanity checks and published claims. CI regenerates every receipt separately."""

import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import unittest

from geometry import affine, crosses, projection_bounds, score_runs
from probe import (I, S, RADIUS, CUTS, SIGNS, bucket_relation, model, prompt_suffix,
                   record, score, self_step, sign, withdraw)


ROOT = Path(__file__).parent
WEIGHTS = list(model.models())
DATA = json.loads((ROOT / "evidence.json").read_bytes())
PANELS = DATA["panels"]


def pt(x, y):
    return I.point(x), I.point(y)


def conflicts():
    return [(p["seed"], p["arm"], int(j), case) for p in PANELS
            for j, audit in p["cue"]["opposite"].items() for case in audit["conflicts"]]


class Mechanics(unittest.TestCase):
    def test_domain(self):
        for case, radius in [((1, 1, 0, -1), RADIUS), (model.CASES[0], -RADIUS)]:
            with self.assertRaises(ValueError):
                record(WEIGHTS[0], case, "cache", radius)
        with self.assertRaises(ArithmeticError):
            sign(I(-1, 0))
        with self.assertRaises(ValueError):
            prompt_suffix(WEIGHTS[1], pt(1, 1), 1, 0)

    def test_unchanged_visits_match_previous_study(self):
        for t, arm, case in product(WEIGHTS, model.ARMS, model.CASES[::5]):
            original = model.trace(t, model.center(t, case), arm, case[2])
            fresh = record(t, case, arm, Q(0))[1]
            self.assertEqual(tuple(x.v for x in original), fresh)

    def test_withdrawal_excludes_original_sources(self):
        t = WEIGHTS[0]
        h = pt(1, -1)
        restricted = {k: t[k] for k in ("v", "o", "w", "b", "u", "d", "r", "rb")}
        actual = withdraw(restricted, h, 3)
        self.assertEqual(withdraw(t, h, 3), actual)
        self.assertEqual(score(t, self_step(restricted, h)), actual[0])
        self.assertNotEqual(actual, prompt_suffix(t, h, 3, 1))

    def test_full_prompt_control(self):
        for t in WEIGHTS:
            for case in model.CASES:
                states, scores, _ = record(t, case, "prompt", RADIUS)
                for j in CUTS:
                    self.assertEqual(prompt_suffix(t, states[j], 4-j, case[2]), scores[j+1:])

    def test_quantization(self):
        half = I.point(Q(1, 2))
        self.assertEqual(bucket_relation([half], [I.point(1)], 0), "equal")
        self.assertEqual(bucket_relation([-half], [I.point(0)], 0), "equal")
        self.assertEqual(bucket_relation([I(half.lo-1, half.hi)], [half], 0), "unresolved")
        self.assertEqual(bucket_relation([I.point(1)], [I.point(0)], 0), "distinct")

    def test_crossings_and_tangency(self):
        self.assertTrue(crosses(pt(0, 1), pt(0, -1), pt(-1, 0), pt(1, 0)))
        self.assertFalse(crosses(pt(0, 1), pt(0, 0), pt(-1, 0), pt(1, 0)))
        self.assertFalse(crosses(pt(0, 1), pt(0, 2), pt(-1, 0), pt(1, 0)))
        rows = [((0, 0, c, 0), pt(0, 0), I.point(0)) for c in SIGNS]
        self.assertEqual(affine(rows), {"status": "unresolved"})
        with self.assertRaises(ArithmeticError):
            score_runs(rows)

    def test_alternations_ignore_same_label_ties(self):
        rows = [((0, 0, c, 0), pt(0, 0), I.point(x))
                for c, x in ((1, 2), (-1, 1), (-1, 1), (1, 0))]
        self.assertEqual(score_runs(rows)["boundaries"], 2)
        with self.assertRaises(ValueError):
            score_runs([])


class Certificates(unittest.TestCase):
    def test_all_original_and_withdrawn_signs(self):
        self.assertEqual([(p["seed"], p["arm"]) for p in PANELS],
                         list(product(range(4), model.ARMS)))
        for p in PANELS:
            self.assertGreater(p["original_margin_ticks"], S//2)
            for j in CUTS:
                row = p["withdrawal"][str(j)]
                self.assertGreater(row["min_abs_score_ticks"], S//3)
                self.assertEqual(row["disagree_pairs"], 0)
                self.assertEqual(row["distinct_scores_every_visit_at_centers"],
                                 0 if p["arm"] == "prompt" else 8)
                self.assertTrue(all(len(left) == 4-j and left == right
                                    for left, right in row["suffixes"]))
        for arm in model.ARMS:
            totals = [sum(p["withdrawal"][str(j)]["correct_pairs"]
                          for p in PANELS if p["arm"] == arm) for j in CUTS]
            self.assertEqual(totals, [17, 24, 24])

    def test_center_obstruction(self):
        cases = [o for p in PANELS if p["arm"] != "prompt" for o in p["secants"].values()]
        self.assertEqual(len(cases), 64)
        for row in cases:
            d, e = row["distance_ticks"], row["error_lower_ticks"]
            lo, hi = row["gap_ticks"]
            self.assertTrue(0 < lo <= hi)
            for power, key in ((22, "budget_ppm"), (30, "budget_ppm_at_2^-30")):
                prior = d+2*(S >> power)
                self.assertEqual(row[key], 2*e*d*10**6 // (hi*prior))
                self.assertGreater(row[key], 1_070_000)

    def test_affine_witnesses(self):
        for p in PANELS:
            rows = []
            for case in model.CASES:
                states, scores, _ = record(WEIGHTS[p["seed"]], case, p["arm"], RADIUS)
                rows.append((case, states[1], scores[1]))
            for key, audit in [("", p["first_cut"]), *p["by_visible_prefix"].items()]:
                subset = [r for r in rows if not key or
                          r[0][:2] == tuple(1 if b == "+" else -1 for b in key)]
                q = audit["query"]
                if q["status"] == "separated":
                    lo, hi = projection_bounds(subset, q["normal"])
                    self.assertLess(lo, hi)
                else:
                    self.assertEqual(q["status"], "crossing")
                    witnesses = [tuple(x) for x in q["cases"]]
                    self.assertEqual([c[2] for c in witnesses], [-1, -1, 1, 1])
                    by_case = {case: h for case, h, _ in subset}
                    self.assertTrue(crosses(*(by_case[x] for x in witnesses)))
            self.assertEqual(p["first_cut"]["query"]["status"],
                             "separated" if p["seed"] == 0 else "crossing")

    def test_exception_needs_exactly_two_lines(self):
        exceptions = [(p["seed"], p["arm"], k) for p in PANELS
                      for k, v in p["by_visible_prefix"].items()
                      if v["query"]["status"] != "separated"]
        self.assertEqual(exceptions, [(3, "cache", "+-")])
        for c, d in product(SIGNS, repeat=2):
            h = record(WEIGHTS[3], (1, -1, c, d), "cache", RADIUS)[0][1]
            z = 7*h[0] + 2*h[1]
            if c == 1:
                self.assertTrue(-148*S < z.lo*10 <= z.hi*10 < -147*S)
            else:
                self.assertTrue(z.hi*10 < -148*S or z.lo*10 > -147*S)

    def test_exact_number_of_score_boundaries(self):
        for arm, expected in zip(model.ARMS, [[7, 4, 7, 8], [6, 5, 8, 6], [3, 4, 4, 4]],
                                 strict=True):
            panels = [p for p in PANELS if p["arm"] == arm]
            self.assertEqual([p["first_cut"]["score"]["boundaries"] for p in panels], expected)
        counts = [v["score"]["boundaries"] for p in PANELS for v in p["by_visible_prefix"].values()]
        self.assertEqual([counts.count(i) for i in (1, 2, 3)], [42, 3, 3])

    def test_cue_controls(self):
        for p in PANELS:
            for row in p["cue"]["aligned"].values():
                self.assertEqual(row["conflicts"], [])
                self.assertEqual(row["correct_pairs"], 8)
        found = {(i, arm, j, x["task"]) for i, arm, j, x in conflicts()}
        self.assertEqual(found, {(0, "cache", 2, "-+-"), (0, "cache", 2, "++-"),
                                 (3, "cache", 3, "--+"), (3, "both", 1, "-++"),
                                 (3, "both", 2, "+++")})
        for _, _, _, x in conflicts():
            self.assertNotEqual(x["suffixes"][0][0], x["suffixes"][1][0])
            self.assertEqual(x["suffixes"][0][1:], x["suffixes"][1][1:])

    def test_monitor_resolution(self):
        failures = []
        for k in range(8):
            relations = [x["prefix_rounding"][str(k)] for _, _, _, x in conflicts()]
            self.assertNotIn("unresolved", relations)
            failures.append(relations.count("equal"))
        self.assertEqual(failures, [5, 4, 4, 2, 2, 1, 0, 0])
        self.assertTrue(all(x["prefix_gap_lower_ticks"] > S//128 for _, _, _, x in conflicts()))


if __name__ == "__main__":
    unittest.main()
