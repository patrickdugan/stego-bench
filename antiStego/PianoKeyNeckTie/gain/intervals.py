"""Outward-rounded binary intervals and first-order interval derivatives.

I(a, b) denotes [a/S, b/S] for integer ticks a and b. Use I.point or I.hull
for unscaled rational values. All bounds use integer arithmetic.
"""

from dataclasses import dataclass
from fractions import Fraction

_BITS = 72
S = 1 << _BITS


def _ticks(x):
    if type(x) is int:
        return x * S, x * S
    if isinstance(x, Fraction):
        a, b = x.numerator * S, x.denominator
        return a // b, -(-a // b)
    raise TypeError("expected an int or Fraction")


def _exp_ticks(x):
    """Enclose exp(x/S). Positive arguments use scaling and squaring."""
    if x == 0:
        return S, S
    if x <= -_BITS * S:
        return 0, 1  # e > 2
    if x < 0:
        lo, hi = _exp_ticks(-x)
        return S*S // hi, -(-(S*S) // lo)
    if x > 4096 * S:
        raise OverflowError("positive exp argument exceeds the certificate limit")

    # t = x / denom in (0, 1/2]. Horner's recursion for the degree-18
    # Taylor polynomial uses positive factors. Every division rounds out.
    # The omitted positive tail is <= 2 / (2**19 * 19!) < 1 / 2**72.
    r = max(0, (x - 1).bit_length() - (_BITS - 1))
    denom = S << r
    lo = hi = S
    for j in range(18, 0, -1):
        divisor = denom * j
        lo = S + x * lo // divisor
        hi = S - (-x * hi // divisor)
    hi += 1
    for _ in range(r):
        lo = lo * lo // S
        hi = -(-hi * hi // S)
    return lo, hi


def _tanh_ticks(x):
    if x < 0:
        lo, hi = _tanh_ticks(-x)
        return -hi, -lo
    # (1-t)/(1+t) is decreasing in t = exp(-2x).
    lo, hi = _exp_ticks(-2*x)
    return (S-hi)*S // (S+hi), -(-(S-lo)*S // (S+lo))


@dataclass(frozen=True, slots=True)
class I:
    lo: int
    hi: int

    def __post_init__(self):
        if type(self.lo) is not int or type(self.hi) is not int:
            raise TypeError("scaled endpoints must be integers")
        if self.lo > self.hi:
            raise ValueError("reversed interval")

    @staticmethod
    def point(x):
        return I(*_ticks(x))

    @staticmethod
    def hull(a, b):
        if a > b:
            raise ValueError("reversed rational endpoints")
        return I(_ticks(a)[0], _ticks(b)[1])

    def mid(self):
        return Fraction(self.lo + self.hi, 2*S)

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __add__(self, other):
        if isinstance(other, D):
            return NotImplemented
        y = _interval(other)
        return I(self.lo + y.lo, self.hi + y.hi)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, D):
            return NotImplemented
        y = _interval(other)
        return I(self.lo - y.hi, self.hi - y.lo)

    def __rsub__(self, other):
        return _interval(other) - self

    def __mul__(self, other):
        if isinstance(other, D):
            return NotImplemented
        y = _interval(other)
        a, b, c, d = self.lo*y.lo, self.lo*y.hi, self.hi*y.lo, self.hi*y.hi
        return I(min(a,b,c,d) // S, -(-max(a,b,c,d) // S))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, D):
            return NotImplemented
        y = _interval(other)
        if y.lo <= 0 <= y.hi:
            raise ZeroDivisionError("interval contains zero")
        # Every extremum of a ratio over this rectangle is at a corner.
        a, b = self.lo*S, self.hi*S
        c, d = y.lo, y.hi
        return I(min(a//c, a//d, b//c, b//d), -min(-a//c, -a//d, -b//c, -b//d))

    def __rtruediv__(self, other):
        return _interval(other) / self

    def reciprocal(self):
        return _ONE / self

    def square(self):
        lo = 0 if self.lo <= 0 <= self.hi else min(self.lo**2, self.hi**2)
        return I(lo // S, -(-max(self.lo**2, self.hi**2) // S))

    def exp(self):
        return I(_exp_ticks(self.lo)[0], _exp_ticks(self.hi)[1])

    def tanh(self):
        return I(_tanh_ticks(self.lo)[0], _tanh_ticks(self.hi)[1])


def _interval(x):
    return x if isinstance(x, I) else I.point(x)


_ONE = I(S, S)
_ZERO = I(0, 0)


@dataclass(frozen=True, slots=True)
class D:
    """Enclosures of a scalar and its gradient on a common input box."""

    v: I
    d: tuple[I, ...]

    def __post_init__(self):
        if not isinstance(self.v, I) or not isinstance(self.d, tuple) or not all(
            isinstance(x, I) for x in self.d
        ):
            raise TypeError("expected interval value and tuple of interval derivatives")

    @staticmethod
    def const(x, n):
        if type(n) is not int or n < 0:
            raise ValueError("invalid derivative dimension")
        return D(_interval(x), (_ZERO,)*n)

    @staticmethod
    def var(x, i, n):
        if type(n) is not int or type(i) is not int or not 0 <= i < n:
            raise ValueError("invalid derivative index or dimension")
        return D(_interval(x), (_ZERO,)*i + (_ONE,) + (_ZERO,)*(n-i-1))

    def __neg__(self):
        return D(-self.v, tuple(-x for x in self.d))

    def __add__(self, y):
        if isinstance(y, D):
            return D(self.v + y.v, tuple(a + b for a, b in zip(self.d, y.d, strict=True)))
        return D(self.v + y, self.d)

    __radd__ = __add__

    def __sub__(self, y):
        if isinstance(y, D):
            return D(self.v - y.v, tuple(a - b for a, b in zip(self.d, y.d, strict=True)))
        return D(self.v - y, self.d)

    def __rsub__(self, y):
        return -self + y

    def __mul__(self, y):
        if isinstance(y, D):
            return D(self.v * y.v, tuple(a*y.v + self.v*b for a, b in zip(self.d, y.d, strict=True)))
        c = _interval(y)
        return D(self.v * c, tuple(a*c for a in self.d))

    __rmul__ = __mul__

    def __truediv__(self, y):
        if isinstance(y, D):
            val = self.v / y.v
            return D(val, tuple((a - val*b)/y.v for a, b in zip(self.d, y.d, strict=True)))
        c = _interval(y)
        return D(self.v / c, tuple(a/c for a in self.d))

    def __rtruediv__(self, y):
        return D.const(y, len(self.d)) / self

    def reciprocal(self):
        return 1 / self

    def square(self):
        return D(self.v.square(), tuple(2*self.v*a for a in self.d))

    def exp(self):
        val = self.v.exp()
        return D(val, tuple(val*a for a in self.d))

    def tanh(self):
        val = self.v.tanh()
        slope = _ONE - val.square()
        return D(val, tuple(slope*a for a in self.d))
