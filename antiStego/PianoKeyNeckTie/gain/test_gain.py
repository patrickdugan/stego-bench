"""Independent structural and arithmetic controls for the interval certificate."""

import hashlib
import json
import unittest
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

from bounds import (ceiling15, cross_floor, dyadic, inverse, local, proposals,
                    residual, rounded_code, upper)
from certify import comparison
from intervals import D, I, S
from model import center, models, roster, trace, weight, unpack
from replay import replay

ROOT = Path(__file__).parent


class MathChecks(unittest.TestCase):
    def test_exp_tail_and_extreme_softmax(self):
        logits = [I.point(-5000), I.point(5000), I.point(-5000)]
        self.assertEqual(weight(logits, 0), I(0, 1))
        self.assertEqual(weight(logits, 1).hi, S)
        self.assertGreaterEqual(weight(logits, 1).lo, S-2)
        weights = [weight([I.hull(-90, 90)]*3, i) for i in range(3)]
        self.assertTrue(all(x.lo == 0 and x.hi == S for x in weights))

    def test_inverse_and_rank_loss(self):
        self.assertIsNone(inverse([[1, 2], [2, 4]]))
        self.assertEqual(inverse([[0, 1], [3, 0]]), [[0, Q(1,3)], [1, 0]])
        with self.assertRaises(ValueError):
            inverse([[1], [1]])
        data = tuple(D.var(0, i, 4) for i in (0, 1, 2, 2))
        self.assertEqual(proposals(data), [])
        self.assertEqual(local(data, [], 3), 0)

    def test_exact_linear_envelope(self):
        x = tuple(D.var(I.hull(-1, 1), i, 4) for i in range(4))
        # Negative signs test the interval endpoint order in B*J.
        vals = (-x[1], x[0]/4, -2*x[2], x[3], x[0])
        choices = proposals(vals)
        for horizon, width in [(3, Q(1,4)), (4, Q(1))]:
            self.assertEqual(local(vals, choices, horizon), width)
            self.assertEqual(upper(vals, choices, horizon), width)

    def test_residual_contains_all_corners(self):
        j = [D(I.point(0), tuple(I.hull(-j, j+1) for j in range(4))) for _ in range(4)]
        # Compute the worst possible row error independently, one column at a time.
        b = [[-S, 2*S, -3*S, S//2], [0, S//2, 0, S], [S, S, 0, 0], [S]*4]
        value, norm = residual(j, (0, 1, 2, 3), b)
        costs = []
        for i, row in enumerate(b):
            costs.append(sum(max(abs(int(i == col)*S - sum(a*c for a,c in zip(row, v)))
                                 for v in product((-col, col+1), repeat=4))
                             for col in range(4)))
        self.assertEqual(value, S*max(costs))
        self.assertEqual(norm, 13*S//2)

    def test_nearby_boxes_and_prompts(self):
        a = (Q(0),)*4
        b = (Q(1,4),)*4
        v = [D.const(I.hull(0, Q(1,4)), 4)]
        w = [D.const(I.hull(1, 2), 4)]
        self.assertEqual(cross_floor([(0,a,-1,v),(0,b,1,w)], Q(1,4), 0), Q(3,8))
        self.assertEqual(cross_floor([(0,a,1,v),(0,b,1,w)], Q(1,4), 0), 1)
        self.assertEqual(cross_floor([(0,a,-1,v),(0,b,1,v)], Q(1,4), 0), 0)

    def test_direction_of_rounding(self):
        for f in [Q(1,7), Q(77,99), Q(2), Q(1,2**67)]:
            self.assertLessEqual(Q(2)**dyadic(f), f)
            self.assertGreater(Q(2)**(dyadic(f)+1), f)
            self.assertGreaterEqual(Q(ceiling15(f), 10**15), f)
        self.assertIsNone(dyadic(Q(0)))
        with self.assertRaises(ArithmeticError):
            rounded_code([D.const(I.hull(-1, 1), 4)], 2)

    def test_malformed_and_missing_inputs(self):
        with self.assertRaises(ValueError):
            unpack([1], (2,))
        with self.assertRaises(TypeError):
            unpack(True, ())
        t = next(models())
        z = center(t, (1, -1, 1, -1))
        for arm, p in [("invalid", 0), ("prompt", 0), ("both", 0)]:
            with self.assertRaises(ValueError):
                trace(t, z, arm, p)


class RecordedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((ROOT / "certificate.json").read_bytes())
        cls.data = cls.record["results"]

    def test_checkpoint_and_coverage(self):
        self.assertEqual(self.record["models_sha256"],
                         hashlib.sha256((ROOT / "models.json").read_bytes()).hexdigest())
        self.assertEqual([r["seed"] for r in self.data], list(range(4)))
        for t, r in zip(models(), self.data, strict=True):
            for mode in ("cache", "both", "prompt"):
                expected = 16 if mode == "cache" else 32
                self.assertEqual(len({(z,p) for _, z, p in roster(t,mode)}), expected)
                self.assertEqual(r[mode]["box_count"], expected)
                self.assertEqual(r[mode]["aligned_hits_of_16"], 16)
                self.assertTrue(r[mode]["all_sign_pairs_coincide_at_d_flip"])
                self.assertEqual(r[mode]["d_pairs_separated_of_8"]["real"],
                                 0 if mode == "prompt" else 8)
            self.assertEqual(r["prompt"]["prompt_flip_ever_changes_sign_of_16"], 16)
            self.assertEqual(r["both"]["prompt_changed_logits_of_16"], 16)

    def test_full_cache_projection_and_branch_order(self):
        for t in models():
            z = center(t, (1, 1, 1, -1))
            a = trace(t, z, "prompt", -1)
            self.assertEqual(a, trace(t, (*z[:2], Q(11), Q(8)), "prompt", -1))
            cold = trace(t,z,"cache",0)
            self.assertEqual(replay(t,z,Q(0)),
                             (cold[0], cold[1], trace(t,z,"both",-1)[1],
                              trace(t,z,"both",1)[1], cold[2]))

    def test_serial_versus_replay(self):
        for item in self.data:
            self.assertEqual(comparison(item["cache"], item["replay"], 30), item["order_at_2^-30"])
            for arm in ("both", "cache"):
                cert = item[arm]["uniform_error_screen_at_2^-30"]
                ratio = Q(2*cert["min_possible_max_error_units_1e-15"],
                          cert["aligned_gain_upper_units_1e-15"])/Q(cert["diameter_upper"])
                self.assertGreater(ratio, 1)
                self.assertEqual(int(ratio), cert["bound_over_diameter_at_least"])

    def test_all_lower_and_upper_bounds(self):
        for record in self.data:
            for mode in ("cache", "both", "replay"):
                r = record[mode]
                self.assertEqual([x["radius_bits"] for x in r["radii"]], list(range(6,47,4)))
                for x in r["radii"]:
                    floors = []
                    for i, horizon in enumerate(("3", "4")):
                        q = x[horizon]
                        exponent = q["union_pow2"]
                        lo = Q(2)**exponent if exponent is not None else Q(0)
                        floors.append(lo)
                        self.assertLessEqual(lo, Q(r["gain_upper_units_1e-15"][i],10**15))
                        if lo:
                            self.assertEqual(q["boxes_with_positive_floor"], r["box_count"])
                            self.assertEqual(exponent, min(q["within_pow2"], q["between_pow2"]))
                    self.assertLessEqual(floors[0], floors[1])
                self.assertIsNotNone(r["radii"][-1]["4"]["union_pow2"])


if __name__ == "__main__":
    unittest.main()
