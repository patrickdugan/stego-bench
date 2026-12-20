"""Replay every radius on all frozen cells with standard-library arithmetic."""

import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path

from bounds import HORIZONS, RADIUS_BITS, arm_run
from model import ARMS, models
from replay import replay_run


def comparison(cold, branches, bits):
    """Compare two optimal gains on the same z domain via opposed bounds."""
    def endpoints(r):
        row = next(x for x in r["radii"] if x["radius_bits"] == bits)
        power = row["4"]["union_pow2"]
        cap = Q(r["gain_upper_units_1e-15"][-1], 10**15)
        return Q(2)**power if power is not None else Q(0), cap

    a, b = endpoints(cold)
    x, y = endpoints(branches)
    if a > b or x > y:
        raise ArithmeticError("lower and upper claims conflict")
    if a > y:
        return ["cache", a // y]
    if x > b:
        return ["replay", x // b]
    return ["undetermined", None]


def audit():
    path = Path(__file__).with_name("models.json")
    rows = []
    for seed, t in enumerate(models(path)):
        record = {arm: arm_run(t, arm) for arm in ARMS}
        record["replay"] = replay_run(t)
        record["seed"] = seed
        record["order_at_2^-30"] = comparison(record["cache"], record["replay"], 30)
        rows.append(record)
    return {"models_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "scope": "real arithmetic and dyadic weights on the stated union of boxes",
            "radius_bits": RADIUS_BITS, "horizons": HORIZONS, "results": rows}


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
