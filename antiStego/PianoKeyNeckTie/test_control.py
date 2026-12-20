"""Verify the matched training control using an independent cycle check."""

import json
import unittest
from fractions import Fraction
from pathlib import Path

import control


def check_run(table, step, curve):
    def check(condition):
        if not condition:
            raise AssertionError("inconsistent state or output")

    for x in range(16):
        check(table[x][4] == (x % 4 == 3))
        check(step[x] % 4 == [0, 2, 3, 3][x % 4])
        check(step[x] == int("".join(map(str, reversed(table[x][:4]))), 2))
    # Ordered draws with replacement. Stop on equality or repeated ordered pair.
    never = 0
    per_tick = [0] * 5
    for t in range(4):
        for x in range(t, 16, 4):
            for y in range(t, 16, 4):
                i, j = x, y
                seen = set()
                while i != j and (i, j) not in seen:
                    seen.add((i, j))
                    i, j = step[i], step[j]
                never += int(i != j)
                i, j = x, y
                for d in range(9):
                    if d in (0, 1, 2, 4, 8):
                        per_tick[(0, 1, 2, 4, 8).index(d)] += int(i != j)
                    i, j = step[i], step[j]
    check(per_tick + [never] == [2*c for c in curve])


class MatchedControl(unittest.TestCase):
    def test_all_cells_and_recurrent_pairs(self):
        for seed in range(32):
            for zero in (False, True):
                control.paired(seed, zero, check_run)

    def test_aggregate(self):
        obj = json.loads(Path(__file__).with_name("control.json").read_text())
        for condition in ("signed", "zero"):
            panel = obj[condition]
            self.assertEqual([r["seed"] for r in panel["rows"]], list(range(32)))
            for arm in ("task_only", "canonical"):
                self.assertEqual(panel[arm]["task_hits"], 512)
                self.assertEqual(panel[arm]["nonconverged"], 0)
                for i in range(6):
                    unequal = [r[arm]["unequal_pairs"][i] for r in panel["rows"]]
                    self.assertEqual(sum(x > 0 for x in unequal), panel[arm]["with_different_states"][i])
                    self.assertEqual(Fraction(sum(unequal)*2, 64*32),
                                     Fraction(panel[arm]["mean_iid_disagreement"][i]))
        self.assertEqual(obj["signed"]["task_only"]["with_different_states"], [32,30,26,24,24,24])
        self.assertEqual(obj["signed"]["canonical"]["with_different_states"], [32,0,0,0,0,0])
        self.assertEqual(obj["zero"]["task_only"]["with_different_states"], [32,0,0,0,0,0])

    def test_reference(self):
        expected = (json.dumps(control.run(), sort_keys=True, indent=2) + "\n").encode()
        self.assertEqual(Path(__file__).with_name("control.json").read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
