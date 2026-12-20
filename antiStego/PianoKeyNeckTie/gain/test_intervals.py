"""Exact reference checks for the interval core. Run with python -B -S -m unittest."""

import unittest
from fractions import Fraction as Q
from itertools import product
from math import factorial

if __package__:
    from .intervals import D, I, S
else:
    from intervals import D, I, S


def exp_reference(x):
    """Direct rational series with an independent tail bound on |x| <= 40."""
    if x < 0:
        a, b = exp_reference(-x)
        return 1 / b, 1 / a
    assert 0 <= x <= 40
    total = term = Q(1)
    for i in range(1, 201):
        term *= Q(x, i)
        total += term
    # Each successive term from index 201 is at most 40/201 times its predecessor.
    return total, total + term * x / (201 - x)


class IntervalTests(unittest.TestCase):
    def inside(self, interval, *points):
        for x in points:
            self.assertLessEqual(interval.lo, x*S)
            self.assertLessEqual(x*S, interval.hi)

    def test_endpoints_and_rejection(self):
        self.assertEqual(S, 2**72)
        self.assertLess(2*S, 2**19 * factorial(19))
        self.assertEqual(I.point(3), I(3*S, 3*S))
        self.assertEqual(I.hull(-1, 2).mid(), Q(1, 2))
        for x in (Q(1, 3), Q(-1, 3), Q(-1, 2*S), Q(1, 2*S)):
            a = I.point(x)
            self.inside(a, x)
            self.assertEqual(a.hi - a.lo, 1)
        with self.assertRaises(ValueError):
            I.hull(Q(2, 3*S), Q(1, 3*S))
        with self.assertRaises(ValueError):
            I(1, 0)
        with self.assertRaises(TypeError):
            I.point(0.5)
        with self.assertRaises(TypeError):
            I.point(True)
        with self.assertRaises(OverflowError):
            I.point(4097).exp()

    def test_interval_operations(self):
        inputs = [(-5, -3), (Q(-8, 3), Q(4, 5)), (0, 0), (Q(1, 7), Q(2, 3)),
                  (Q(1, S), 7), (-1, 0)]
        for (a, b), (c, d) in product(inputs, repeat=2):
            x, y = I.hull(a, b), I.hull(c, d)
            for u, v in product((Q(a), Q(b)), (Q(c), Q(d))):
                self.inside(x+y, u+v)
                self.inside(x-y, u-v)
                self.inside(x*y, u*v)
                self.inside(x.square(), u*u)
                if c > 0 or d < 0:
                    self.inside(x/y, u/v)
                    self.inside(y.reciprocal(), 1/v)
            if c <= 0 <= d:
                with self.assertRaises(ZeroDivisionError):
                    x / y
                with self.assertRaises(ZeroDivisionError):
                    3 / D.var(y, 0, 1)
        self.assertEqual(I.hull(-2, 1).square(), I.hull(0, 4))

    def test_exp_and_tanh_exact_oracles(self):
        for v in (0, Q(1, 2*S), Q(1, 7), Q(1, 2), Q(1, 2)+Q(1, S),
                  Q(5, 6), 1, 3, Q(41, 8), 12, 20):
            for x in (v, -v):
                lo, hi = exp_reference(x)
                self.inside(I.point(x).exp(), lo, hi)
                a, b = exp_reference(2*x)
                t = I.point(x).tanh()
                self.inside(t, (a-1)/(a+1), (b-1)/(b+1))
                self.assertLess(t.hi - t.lo, 128)
        self.assertEqual(I.point(-1000).exp(), I(0, 1))
        self.assertEqual(I.hull(-10**6, 10**6).tanh(), I(-S, S))

    def test_gradient_operations_and_constants(self):
        x, y = D.var(I.hull(-2, 2), 0, 2), D.var(I.hull(-4, -1), 1, 2)
        z = (x.square() + 2*x*y + 3) / y
        for a, b in product((Q(-2), Q(1, 3), Q(2)), (Q(-4), Q(-3, 2), Q(-1))):
            self.inside(z.v, (a*a+3)/b + 2*a)
            self.inside(z.d[0], 2*a/b + 2)
            self.inside(z.d[1], -(a*a+3)/(b*b))
        for c in (Q(1, 2), I.point(Q(1, 2)), D.const(Q(1, 2), 2)):
            self.inside((c+x).d[0], 1)
            self.inside((c-x).d[0], -1)
            self.inside((c*x).d[0], Q(1, 2))
            self.inside((x/c).d[0], 2)
            self.inside((c/y).d[1], Q(-1, 2), Q(-1, 32))
        with self.assertRaises(ValueError):
            D.var(1, -1, 2)
        with self.assertRaises(ValueError):
            x * D.const(3, 1)

    def test_softmax_and_tanh_derivatives(self):
        x, y = D.var(I.hull(-1, 1), 0, 2), D.var(I.hull(-1, 1), 1, 2)
        z = x.exp() / (x.exp() + y.exp())
        for a, b in product((-1, 0, 1), repeat=2):
            lo, hi = exp_reference(b-a)
            p, q = 1/(1+hi), 1/(1+lo)
            self.inside(z.v, p, q)
            self.inside(z.d[0], p*(1-q), q*(1-p))
            self.inside(z.d[1], -p*(1-q), -q*(1-p))
        v = x.tanh()
        self.inside(v.d[0], 1)
        self.assertGreater(v.d[0].lo, 0)
        self.assertEqual(v.d[1], I.point(0))
        exact = D.var(I.point(0), 0, 1)
        self.assertEqual(exact.tanh(), exact)
        self.assertEqual(exact.exp(), D.var(1, 0, 1))


if __name__ == "__main__":
    unittest.main()
