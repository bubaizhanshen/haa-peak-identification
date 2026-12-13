"""Independent audit of the two robustness thresholds.
Uses only top sets and, for a singleton winner, second-place sets.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

o = Path(sys.argv[1])
out = o
r = pd.read_csv(out / "replay.csv.gz", dtype={"id": str}).sort_values(
    ["id", "loc_r", "loc"]
)
s = pd.read_parquet(out / "compound_matched.parquet")
s = s[s.system.isin(r.id) & s.SampleEventCode.str.endswith("4")].copy()
s["loc"] = s.FacilityID + "|" + s.site
s = s.sort_values(["system", "loc"])
assert len(s) == 4120
L = s.HAA4_lo.to_numpy().reshape(-1, 4)
H = s.HAA4_hi.to_numpy().reshape(-1, 4)
nd = (s.TBAA_lo.to_numpy().reshape(-1, 4) == 0).all(1)
N = len(L)
Q = np.zeros((N, 4, 4))
for j in range(4):
    use = np.arange(4) != j
    Q[:, j, use] = (r.qAX - r.qH).to_numpy().reshape(-1, 4, 3)[:, j]
assert np.allclose(Q.sum(2), 0)
# Enumerate top and second groups. When a top tie survives every omission,
# all other ranks are immaterial.
slots = np.arange(4)
patterns = []
for sz in range(1, 5):
    for top in itertools.combinations(slots, sz):
        rest = set(slots) - set(top)
        if sz > 1:
            patterns.append((list(top), []))
        else:
            for n in [1, 2, 3]:
                for second in itertools.combinations(sorted(rest), n):
                    patterns.append((list(top), list(second)))


def independent(d):
    U = H - nd[:, None] * (2 - d)
    ans = np.full(N, np.inf)
    for top, second in patterns:
        first = U[:, top].min(1)
        good = first >= L[:, top].max(1) - 1e-9
        other = sorted(set(slots) - set(top) - set(second))
        if other:
            good &= first > L[:, other].max(1) + 1e-9
        if second:
            good &= first > L[:, second].max(1) + 1e-9
            second_cap = U[:, second].min(1)
            good &= second_cap >= L[:, second].max(1) - 1e-9
            if other:
                good &= second_cap > L[:, other].max(1) + 1e-9
        amt = np.zeros(N)
        for ref in slots:
            ids = [k for k in top if k != ref] or second
            amt += Q[:, ref, ids].sum(1) / 4
        ans[good] = np.minimum(ans[good], amt[good])
    # Directly score both rules at each possible corner, and minimize across corners.
    short = np.full(N, np.inf)
    for bits in itertools.product([0.0, 1.0], repeat=4):
        z = np.where(np.array(bits), U, L)
        peak = np.where(np.eye(4, dtype=bool)[None], -np.inf, z[:, None, :]).max(2)
        val = -((peak[:, :, None] - z[:, None, :]) * Q).sum((1, 2)) / 4
        short = np.minimum(short, val)
    return ans, short


v = pd.read_csv(o / "curve.csv")
for d in [0, 0.1, 0.2, 0.236 - 1e-8, 0.236, 0.236 + 1e-8, 0.3, 0.5, 0.88, 2]:
    a, b = independent(d)
    row = v[(v.range - d).abs() < 1e-10].iloc[0]
    assert abs(a.mean() - row.lower) < 1e-10 and abs(b.mean() - row.short_lower) < 1e-10
    print("independent check", d, a.mean(), b.mean())
# First nonpositive hit gain on a 0.001 grid. A transition exactly between
# two consecutive gaps is bracketed to that precision.
mat = np.stack([independent(d)[0] for d in np.arange(0, 0.601, 0.001)])
assert np.all(np.diff(mat, axis=0) <= 1e-8)
a = independent(0)[1]
b = independent(2)[1]
rng = np.random.default_rng(865)
w = rng.multinomial(N, np.full(N, 1 / N), size=2000) / N
curve = w @ mat.T
assert (curve[:, -1] < 0).all() and (curve[:, 0] > 0).all()
hit = np.argmax(curve <= 1e-12, axis=1) / 1000
miss = 2 * (w @ a) / (w @ (a - b))
assert np.isclose(np.argmax(mat.mean(1) <= 1e-12) / 1000, v.transition.iloc[0])
assert np.isclose(2 * a.mean() / (a - b).mean(), 0.87981109068)
print(
    "2,000 paired percentile ranges",
    np.quantile([hit, miss, miss - hit], [0.025, 0.975], axis=1),
    "fraction ordered",
    np.mean(miss > hit),
)
pd.DataFrame(dict(hit=hit, shortfall=miss, difference=miss - hit)).to_csv(
    o / "threshold_bootstrap.csv", index=False
)
print("PASS")
