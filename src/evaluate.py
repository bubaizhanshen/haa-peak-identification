"""Assemble held-out predictions and estimate errors by system."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from score import Groups, ci, collapse, rules

v = Path(sys.argv[1])
p = pd.read_parquet(v / "predH.parquet")
for mode in ["A", "X", "AX"]:
    d = pd.read_parquet(v / ("pred" + mode + ".parquet"))
    assert p[["id", "day", "loc", "loc_r", "g"]].equals(
        d[["id", "day", "loc", "loc_r", "g"]]
    )
    p = pd.concat([p, d[d.columns.difference(p.columns)]], axis=1)
p.to_parquet(v / "predictions.parquet", index=False)
out = []
effects = []
diagnostics = []
folds = []
rob = []
case = []


def main(p, tag, y):
    Y = p[y].values
    a = Groups(p, Y)
    k = a.keys
    r = rules(p, y) if y == "y" else {}
    for mode in ["H", "A", "X", "AX"]:
        for method in ["tree", "linear", "split"]:
            r[method + mode] = p[y + "_" + method + mode].values
    # Keep the two predicted components on their original scales when swapping.
    for l, t in [
        ("A", "X"),
        ("X", "A"),
        ("H", "H"),
        ("A", "A"),
        ("X", "X"),
        ("AX", "AX"),
    ]:
        r["mix" + l + "_" + t] = p[y + "_mu" + l].values + p[y + "_dev" + t].values
    r["HAA5sum"] = p["MCAA DCAA TCAA MBAA DBAA".split()].sum(1).values
    results = {name: a.metrics(z) for name, z in r.items()}
    paired = [
        (method + q, method + t)
        for method in ["tree", "linear", "split"]
        for q, t in [
            ("H", "A"),
            ("H", "X"),
            ("X", "AX"),
            ("A", "AX"),
            ("H", "AX"),
            ("A", "X"),
        ]
    ]
    paired += [
        ("treeAX", "splitAX"),
        ("treeA", "splitA"),
        ("mixH_H", "mixA_X"),
        ("mixH_H", "mixX_A"),
        ("mixX_A", "mixA_X"),
        ("HAA5sum", "treeAX"),
    ]
    if y == "y":
        paired += [
            ("history", "anchor"),
            ("history", "treeA"),
            ("anchor", "treeAX"),
            ("anchor", "treeA"),
        ]
    # Ratios and raw HAA5 are controls. The raw total provides only a spatial ranking.
    keys = p[["id", "day", "loc"]].copy()
    g = keys.groupby(["id", "day", "loc"]).ngroup().values
    assert np.array_equal(np.bincount(g)[g], a.n)
    idx = np.argsort(g, kind="stable")
    first = idx[np.r_[True, np.diff(g[idx]) != 0]]
    L = Y[first]
    D = p[y + "dl"].values[first]
    assert np.allclose(L[g], Y) and np.all(np.isfinite(D)) and np.all(D >= -1e-8)
    D = np.maximum(D, 0)
    assert np.allclose(D[g], p[y + "dl"])
    rec = keys.iloc[first].reset_index(drop=True)

    def collapse_target(val):
        return collapse(rec, val)

    for nm, z in results.items():
        if nm == "HAA5sum":
            z = {i: h for i, h in z.items() if i in ["hit", "regret", "span"]}
        sys0 = collapse(k, z)
        out.append(
            dict(
                sample=tag,
                endpoint=y,
                rule=nm,
                n=len(sys0),
                events=len(k.drop_duplicates(["id", "day"])),
                targets=len(rec),
                **sys0.mean(),
            )
        )
    for c, e in paired:
        val = {
            nm: results[c][nm] - results[e][nm]
            for nm in ["mae", "level", "space", "regret", "level2", "space2", "mse"]
            if c != "HAA5sum" or nm == "regret"
        }
        s = collapse(k, val)
        for nm in val:
            diff = s[nm].to_numpy()
            effects.append(
                [
                    tag,
                    y,
                    c,
                    e,
                    nm,
                    len(s),
                    *ci(diff),
                    sum(diff > 1e-9),
                    sum(diff < -1e-9),
                ]
            )
        if y == "y" and tag == "core":
            for f, t in s.groupby(p.groupby("id").fold.first()):
                folds.append(dict(fold=f, base=c, method=e, n=len(t), **t.mean()))
        # A single hidden concentration for all alternatives in which the same target was masked.
        W = np.bincount(g, weights=a.prob(r[e]) - a.prob(r[c]))
        raw = W * L
        vals = dict(
            regret=raw,
            regret_lo=raw + np.minimum(W, 0) * D,
            regret_hi=raw + np.maximum(W, 0) * D,
        )
        if tag == "core" and c != "HAA5sum":
            B = r[c][idx].reshape(-1, 3)
            E = r[e][idx].reshape(-1, 3)
            Z = np.column_stack((L, L + D, B, E)).clip(L[:, None], (L + D)[:, None])
            loss = (
                abs(Z[:, :, None] - B[:, None, :]) - abs(Z[:, :, None] - E[:, None, :])
            ).mean(2)
            vals.update(mae=loss[:, 0], mae_lo=loss.min(1), mae_hi=loss.max(1))
        U = collapse_target(vals)
        for nm in ["regret", "mae"]:
            if nm not in vals:
                continue
            assert np.allclose(U[nm], s[nm])
            lo = U[nm + "_lo"]
            hi = U[nm + "_hi"]
            rob.append(
                [
                    tag,
                    y,
                    c,
                    e,
                    nm,
                    len(U),
                    U[nm].mean(),
                    *ci(lo),
                    hi.mean(),
                    sum(lo > 1e-9),
                    sum(hi < -1e-9),
                ]
            )
    if tag == "core" and y == "y":
        for mode in ["H", "A", "X", "AX"]:
            z = results["tree" + mode]
            p["q" + mode] = a.prob(r["tree" + mode])
            for col in ["level", "mae", "hit", "regret"]:
                p[col + mode] = z[col][a.g]
        p.to_csv(v / "replay.csv.gz", index=False)
        for nm in [
            "history",
            "anchor",
            "treeH",
            "treeA",
            "treeX",
            "treeAX",
            "splitAX",
            "HAA5sum",
        ]:
            z = results[nm]
            h = pd.DataFrame(z)
            h["id"] = k.id
            high = h[h.span > 1e-8]
            diagnostics.append(
                [
                    nm,
                    len(high),
                    high.id.nunique(),
                    high.hit.mean(),
                    high.regret.mean(),
                    np.quantile(abs(r[nm] - Y), 0.95) if nm != "HAA5sum" else np.nan,
                    np.quantile(abs(r[nm] - Y), 0.99) if nm != "HAA5sum" else np.nan,
                ]
            )
        # Predesignate one anchor from earlier Y alone. Evaluation paired on remaining sites.
        h = p[["yb", "yc", "yd"]].values
        b = p[["yb_r", "yc_r", "yd_r"]].values
        dist = a.avg(abs(h - b).mean(1))[a.s]
        z = k.assign(dist=dist)
        take = z.dist <= z.groupby("id").dist.transform("min") + 1e-9
        for nm, val in results.items():
            if nm == "HAA5sum":
                continue
            w = collapse(
                k[take].reset_index(drop=True), {j: t[take] for j, t in val.items()}
            )
            out.append(
                dict(
                    sample="medoid",
                    endpoint=y,
                    rule=nm,
                    n=len(w),
                    events=len(w),
                    targets=np.nan,
                    **w.mean(),
                )
            )


for y in ["y", "three"]:
    for tag, q in [
        ("core", p.core),
        ("extra", ~p.core),
        ("extra3", ~p.core & (p.N >= 3)),
    ]:
        main(p[q].copy().reset_index(drop=True), tag, y)
pd.DataFrame(out).to_csv(v / "scores.csv", index=False)
pd.DataFrame(
    effects,
    columns="sample endpoint base method metric n gain lo hi better worse".split(),
).to_csv(v / "effects.csv", index=False)
pd.DataFrame(
    rob,
    columns="sample endpoint base method metric n gain lower l025 l975 upper certain opposite".split(),
).to_csv(v / "bounds.csv", index=False)
pd.DataFrame(folds).to_csv(v / "folds.csv", index=False)
pd.DataFrame(
    diagnostics, columns="rule nonflat_cases systems hit regret p95 p99".split()
).to_csv(v / "tails.csv", index=False)
