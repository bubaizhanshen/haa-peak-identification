"""Check unique peak assignments and shared interval endpoints."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from score import Groups, ci, collapse

v = Path(sys.argv[1])
data = pd.read_parquet(v / "predictions.parquet")
rows = []
fx = []
for tag, m in [("core", data.core), ("extra3", ~data.core & data.N.ge(3))]:
    p = data[m].reset_index(drop=True)
    for y in ["y", "three"]:
        a = Groups(p, p[y].values)
        tree = p[y + "_treeAX"].values
        d = p[y + "_devAX"].values
        z = np.empty(len(d))
        z[np.lexsort((tree, d, a.g))] = tree[np.lexsort((tree, a.g))]
        assert np.allclose(np.sort(tree), np.sort(z))
        lower = a.y
        upper = a.y + p[y + "dl"].values
        possible = upper >= a.peak - 1e-9
        cert = (a.avg(possible) * a.n < 1.5)[a.s]
        key = a.keys[cert].reset_index(drop=True)
        table = {}
        for rule, q in [
            ("H", p[y + "_treeH"].values),
            ("A", p[y + "_treeA"].values),
            ("X", p[y + "_treeX"].values),
            ("AX", tree),
            ("reorder", z),
            ("HAA5total", p["MCAA DCAA TCAA MBAA DBAA".split()].sum(1).values),
        ]:
            prob = a.prob(q)
            hit = a.avg(prob * possible * a.n)[a.s][cert]
            w = collapse(key, dict(hit=hit))
            table[rule] = w.hit
            rows.append(
                [tag, y, rule, len(cert), sum(cert), len(w), w.hit.mean(), hit.mean()]
            )
        for l, r in [
            ("H", "A"),
            ("H", "X"),
            ("A", "AX"),
            ("AX", "reorder"),
            ("HAA5total", "reorder"),
        ]:
            fx.append([tag, y, l, r, *ci(table[r] - table[l])])
pd.DataFrame(
    rows,
    columns="sample endpoint model trials certain systems hit_system hit_trial".split(),
).to_csv(v / "distinct.csv", index=False)
pd.DataFrame(fx, columns="sample endpoint base method gain lo hi".split()).to_csv(
    v / "distinct_gains.csv", index=False
)
# Verify shared-outcome formula on every core system against all 16 endpoint configurations.
p = data[data.core].reset_index(drop=True)
assert (
    p.id.nunique() == 1030
    and len(p) == 12360
    and p.groupby("id").g.nunique().eq(4).all()
)
a = Groups(p, p.y.values)
target = p.groupby(["id", "loc"]).ngroup().values
first = np.unique(target, return_index=True)[1]
T = p.y.values[first].reshape(-1, 4)
D = p.ydl.values[first].reshape(-1, 4)
gain = []
for bits in itertools.product([0.0, 1.0], repeat=4):
    truth = (T + D * bits).ravel()[target]
    high = a.max(truth)
    reg = []
    for nm in ["H", "AX"]:
        reg.append(
            ((high - truth) * a.prob(p["y_tree" + nm].values))
            .reshape(-1, 4, 3)
            .sum(2)
            .mean(1)
        )
    gain.append(reg[0] - reg[1])
lo = np.min(gain, 0)
hi = np.max(gain, 0)
r = (
    pd.read_csv(v / "bounds.csv")
    .query(
        'sample=="core" and endpoint=="y" and base=="treeH" and method=="treeAX" and metric=="regret"'
    )
    .iloc[0]
)
assert np.allclose([lo.mean(), hi.mean()], [r.lower, r.upper])
print(
    "All 16480 corner configurations agree with the aggregate bounds.",
    lo.mean(),
    hi.mean(),
)
