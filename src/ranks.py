"""Compare ordering rules and bound shortfall reductions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from score import Groups, ci, collapse

v = Path(sys.argv[1])
data = pd.read_parquet(v / "predictions.parquet")
summary = []
deltas = []
limits = []
geo = []
test = []


def run(p, tag, y):
    p = p.reset_index(drop=True)
    a = Groups(p, p[y].values)
    g = a.g
    k = a.keys
    tree = p[y + "_treeAX"].values
    rank = p[y + "_devAX"].values

    def shuffle(t, s):
        z = np.empty(len(g))
        z[np.lexsort((t, s, g))] = t[np.lexsort((t, g))]
        assert np.allclose(a.avg(z), a.avg(t))
        return z

    t = shuffle(tree, rank)
    xx = p["MCAA DCAA TCAA MBAA DBAA".split()].sum(1).values
    score = dict(
        treeAX=tree,
        splitAX=p[y + "_splitAX"].values,
        reorder=t,
        total_order=shuffle(tree, xx),
        combo=(tree + t) * 0.5,
    )
    truth = p[y].values
    val = {m: a.metrics(z) for m, z in score.items()}
    # Expected error under all within-query permutations, evaluated exactly.
    rnd = np.zeros(len(g))
    start = a.s[g]
    for i in range(a.n.max()):
        rnd += np.where(
            a.n > i, abs(truth - tree[start + np.minimum(i, a.n - 1)]) / a.n, 0.0
        )
    val["permuted"] = dict(
        mae=a.avg(rnd)[a.s],
        level=val["treeAX"]["level"],
        regret=(a.peak - a.level)[a.s],
    )
    w = {m: collapse(k, q) for m, q in val.items()}
    for m, z in w.items():
        summary.append(dict(sample=tag, endpoint=y, method=m, n=len(z), **z.mean()))
    for base, method in [
        ("permuted", "treeAX"),
        ("treeAX", "reorder"),
        ("total_order", "reorder"),
        ("treeAX", "combo"),
        ("splitAX", "reorder"),
    ]:
        for metric in ["mae", "regret"]:
            x = w[base][metric] - w[method][metric]
            deltas.append([tag, y, base, method, metric, *ci(x)])
    if tag == "core" and y == "y":
        p["reorder"] = t
        p[["id", "day", "loc", "loc_r", "reorder"]].to_csv(
            v / "order.csv.gz", index=False
        )
    if y != "y":
        return
    grouped = p.groupby(["id", "day", "loc"]).ngroup().values
    idx = np.unique(grouped, return_index=True)[1]
    rec = p.iloc[idx].reset_index(drop=True)
    c = rec.groupby(["id", "day"]).ngroup().values
    dl = rec.ydl.values - rec.threedl.values
    assert np.allclose(dl, 2 * (dl > 1))
    allnd = np.minimum.reduceat(dl, np.r_[0, 1 + np.flatnonzero(np.diff(c))])[c] > 1.99
    for base, method in [
        ("treeH", "treeAX"),
        ("treeA", "treeAX"),
        ("treeA", "treeX"),
        ("treeX", "treeAX"),
        ("treeAX", "reorder"),
    ]:

        def q(nm):
            return a.prob(t if nm == "reorder" else p[y + "_" + nm].values)

        W = np.bincount(grouped, weights=q(method) - q(base))
        assert np.allclose(np.bincount(c, weights=W), 0)
        negative = np.minimum(W, 0)
        agg = collapse(
            rec,
            dict(
                report=W * rec.y.values,
                intercept=W * rec.y.values
                + negative * (rec.threedl.values + np.where(allnd, 0.0, dl)),
                slope=negative * allnd,
                allnd=allnd.astype(float),
            ),
        )
        u = agg.intercept.mean()
        m = agg.slope.mean()
        for h in [0, 0.25, 0.5, 1, 1.5, 2]:
            limits.append(
                [
                    tag,
                    base,
                    method,
                    len(agg),
                    agg.allnd.mean(),
                    agg.report.mean(),
                    -u / m if m else np.nan,
                    h,
                    *ci(agg.intercept + h * agg.slope),
                ]
            )
        regions = agg.index.str[:2]
        st = agg.report.groupby(regions).agg(["sum", "size"])
        loo = (agg.report.sum() - st["sum"]) / (len(agg) - st["size"])
        geo.append([tag, base, method, len(st), loo.min(), loo.max()])


for y in ["y", "three"]:
    for tag, ok in [("core", data.core), ("extra3", ~data.core & (data.N >= 3))]:
        run(data[ok].copy(), tag, y)
pd.DataFrame(summary).to_csv(v / "ordering.csv", index=False)
pd.DataFrame(
    deltas, columns="sample endpoint base method metric gain lo hi".split()
).to_csv(v / "ordering_effect.csv", index=False)
pd.DataFrame(
    limits,
    columns="sample base method systems all_nd report zero_crossing spread lower ci025 ci975".split(),
).to_csv(v / "spread.csv", index=False)
pd.DataFrame(geo, columns="sample base method states min max".split()).to_csv(
    v / "omit.csv", index=False
)
