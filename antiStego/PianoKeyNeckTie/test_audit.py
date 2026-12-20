"""Independent finite checks and links from the recorded table into Lean."""

import json
import math
import re
import unittest
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import audit as a

HERE = Path(__file__).resolve().parent


class Tests(unittest.TestCase):
    def test_allocation_bound(self):
        self.assertEqual(a.occupancy_sweep(), 4095)
        self.assertEqual(a.pair_limit(100, 99), Q(1, 198))
        self.assertEqual(a.pair_limit(5, 4), Q(1, 8))
        self.assertEqual(a.pair_limit(8, 4), Q(1, 2))
        self.assertEqual(a.pair_limit(4, 4), 0)
        with self.assertRaises(ValueError):
            a.pair_limit(4, 5)

    def test_repeated_independent_draws(self):
        for n in range(1, 8):
            for r in range(1, 5):
                for row in product(range(1, n+1), repeat=r):
                    u = sum(row)
                    pairs = sum(x*y for i, x in enumerate(row) for j, y in enumerate(row) if i != j)
                    self.assertEqual(Q(pairs, u*u), a.disagreement([row]))
                    self.assertLessEqual(2*pairs+u*u, r*u*u)
                    self.assertLessEqual(Q(pairs, u*u), a.pair_limit(r, 1))

    def test_underspecification_count(self):
        # For each task class, four inputs can take any of four correct next states.
        choices = list(product(range(4), repeat=4))
        self.assertEqual(len(choices)**4, 4**16)
        self.assertEqual(sum(len(set(row)) == 1 for row in choices)**4, 4**4)

    def test_surjections_by_inclusion_exclusion(self):
        n_maps = sum(sum((-1)**j * math.comb(k, j) * (k-j)**n for j in range(k+1))
                     for n in range(1, 7) for k in range(1, n+1))
        counts = a.sweep()
        self.assertEqual(counts["surjections"], n_maps)
        self.assertEqual(counts["saturated"], sum(math.factorial(n) for n in range(1, 7)))

    def test_prior_matters(self):
        sizes = [2] + [1]*98
        self.assertEqual(a.max_mass(sizes, [Q(1, 99)]*99), Q(1, 99))
        self.assertEqual(a.max_mass(sizes, [Q(9, 10)] + [Q(1, 980)]*98), Q(9, 10))
        self.assertEqual(a.max_mass([1, 1], [Q(1, 2)]*2), 0)

    def test_monotonicity_all_four_state_updates(self):
        for step in product(range(4), repeat=4):
            for task in product(range(2), repeat=4):
                rows = a.surviving_counts(task, step, 4)
                for before, after in zip(rows, rows[1:]):
                    self.assertTrue(all(y <= x for x, y in zip(before, after, strict=True)))

    def test_saturation_and_persistence_are_distinct(self):
        task = [0, 0, 1, 1]
        self.assertEqual(a.surviving_counts(task, (0, 0, 2, 2), 1), [[2, 2], [1, 1]])
        self.assertEqual(a.surviving_counts(task, (0, 1, 2, 3), 1), [[2, 2], [2, 2]])
        self.assertFalse(a.counts([2, 2])["saturated"])

    def test_pilot_binding(self):
        row = a.pilot(HERE / "pilot.json")
        self.assertEqual(row["rows_checked"], 128)
        self.assertEqual(row["cells_per_initial_task"], [[4]*4] + [[1]*4]*3)
        lean = (HERE / "PianoKeyNeckTie.lean").read_text()
        table = lean.split("def recorded :", 1)[1].split("def label ", 1)[0]
        pairs = re.findall(r"\| (\d+|_) => (\d+)", table)
        self.assertEqual([x for x, _ in pairs], [str(i) for i in range(15)] + ["_"])
        update = [int(y) for _, y in pairs]
        for seed in json.loads((HERE / "pilot.json").read_text())["seeds"]:
            self.assertEqual(update, [p[0] for p in seed["transitions_and_readout"]])

    def test_wrong_input_refused(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.json"
            p.write_text("{}")
            with self.assertRaises(ValueError):
                a.pilot(p)
        for sizes in ([], [0], [-1], [True]):
            with self.assertRaises(ValueError):
                a.counts(sizes)
        with self.assertRaises(ValueError):
            a.max_mass([2, 3], [Q(0), Q(0)])
        with self.assertRaises(ValueError):
            a.surviving_counts([0], [1], 1)

    def test_dense_control_and_sharp_gain(self):
        example = a.dense_examples()
        r, s = example["rotation"], example["reflection"]
        self.assertEqual(r["absolute_weights"], s["absolute_weights"])
        self.assertEqual(r["squared_gains"], ["2", "8"])
        self.assertEqual(s["squared_gains"], ["0", "10"])
        for x, y in product(range(-10, 11), repeat=2):
            norm_sq = (2*x + y)**2 + Q((2*x + 11*y)**2, 25)
            self.assertEqual(norm_sq - 2*(x*x + y*y), Q(6*(3*x + 4*y)**2, 25))

    def test_probability_bound(self):
        self.assertIsNone(a.separation_tail(0, 1, 1, 0))
        self.assertEqual(a.separation_tail(2, 1, 1, Q(1, 10000)), Q(1, 5000))
        self.assertEqual(a.separation_tail(2, 1, 1, 5), 1)
        for args in ((-1, 1, 1, 1), (2, 1, 0, 1)):
            with self.assertRaises(ValueError):
                a.separation_tail(*args)

    def test_replay(self):
        actual = (json.dumps(a.receipt(), sort_keys=True, indent=2) + "\n").encode()
        self.assertEqual((HERE / "receipt.json").read_bytes(), actual)


if __name__ == "__main__":
    unittest.main()
