"""Exhaust all four equiprobable policy worlds and every restricted decision table."""
from collections import Counter, defaultdict
from itertools import product
from math import log2


def witness():
    worlds = list(product(range(2), repeat=2))
    report = {}
    for name, fields in {"RS":(), "RST":(0,), "RSA":(1,), "RSTA":(0,1)}.items():
        groups = defaultdict(Counter)
        for w in worlds:
            groups[tuple(w[i] for i in fields)][int(w[0]!=w[1])] += 1
        best = max(sum(counts[p] for counts,p in zip(groups.values(), table)) / 4
                   for table in product(range(2),repeat=len(groups)))
        entropy = -sum(n/4*log2(n/sum(c.values())) for c in groups.values() for n in c.values())
        report[name] = best, entropy
    assert report == {"RS":(.5,1), "RST":(.5,1), "RSA":(.5,1), "RSTA":(1,0)}
    return report


if __name__ == "__main__":
    print(witness())
