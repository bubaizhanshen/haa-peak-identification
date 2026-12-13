"""Compare peak locations across sites and dates. Resample whole systems."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
meta = pd.read_csv(out / "meta.csv", dtype={"id": str})
r = pd.read_parquet(out / "compound_matched.parquet")
r = (
    r[r.system.isin(meta.id[meta.strict])]
    .assign(loc=lambda z: z.FacilityID + "|" + z.site)
    .sort_values(["system", "loc", "SampleEventCode"])
)
assert len(r) == 16480 and (r.groupby(["system", "loc"]).size() == 4).all()


def Z(x):
    return np.array(x).reshape(1030, 4, 4)


Y = Z(r.HAA4_lo)
X = Z(r.HAA5)
B = Z(r.DBAA_lo + r.MBAA_lo)
C = X - B
assert np.allclose(X, Z(r.MCAA_lo + r.MBAA_lo + r.TCAA_lo + r.DCAA_lo + r.DBAA_lo))


def ci(z):
    rng = np.random.default_rng(166)
    t = z[rng.integers(0, len(z), (2000, len(z)))].mean(1)
    return [z.mean(), *np.quantile(t, [0.025, 0.975])]


res = []
sysrows = []
for end, y in [
    ("four", Y),
    ("three", Y - Z(r.TBAA_lo)),
    ("mid", (Y + Z(r.HAA4_hi)) / 2),
]:
    for name, x in [("HAA5", X), ("Br2", B), ("Cl3", C)]:
        per = {}
        for direction, axis in [("sites", 1), ("visits", 2)]:
            top = x >= x.max(axis, keepdims=True) - 1e-9
            weight = top / top.sum(axis, keepdims=True)
            peak = y.max(axis, keepdims=True)
            gap = peak - y
            hit = (weight * (gap < 1e-9)).sum(axis).mean(1)
            shortfall = (weight * gap).sum(axis).mean(1)
            rnd = gap.mean((1, 2))

            def pairs(a):
                i, j = np.triu_indices(4, 1)
                return (np.take(a, i, axis) - np.take(a, j, axis)).reshape(1030, -1)

            dx, dy = pairs(x), pairs(y)
            same = np.sign(np.round(dx, 8)) * np.sign(np.round(dy, 8))
            agree = (0.5 + 0.5 * same).mean(1)
            for m, z in dict(
                hit=hit,
                miss=shortfall,
                uniform=rnd,
                agreement=agree,
                meanAbsY=abs(dy).mean(1),
                randomhit=(gap < 1e-9).mean((1, 2)),
            ).items():
                res.append([end, name, direction, m, *ci(z)])
                per[m, direction] = z
            if name == "HAA5" and end == "four":
                sysrows.append(
                    pd.DataFrame(
                        dict(
                            system=r.system.unique(),
                            axis=direction,
                            hit=hit,
                            miss=shortfall,
                            agreement=agree,
                            mad=abs(dy).mean(1),
                        )
                    )
                )
        for m in ["hit", "miss", "agreement", "meanAbsY"]:
            res.append(
                [
                    end,
                    name,
                    "site_minus_visit",
                    m,
                    *ci(per[m, "sites"] - per[m, "visits"]),
                ]
            )
pd.DataFrame(res, columns="endpoint indicator axis measure mean lo hi".split()).to_csv(
    out / "contrasts.csv", index=False
)
pd.concat(sysrows).to_csv(out / "systems.csv", index=False)
# A direct HAA5-only ranking benchmark on exactly the masked triplets.
p = pd.read_csv(out / "replay.csv.gz", dtype={"id": str})
q = p.merge(pd.read_csv(out / "order.csv.gz", dtype={"id": str}), validate="one_to_one")
z = lambda a: np.asarray(a).reshape(1030, 4, 3)
t = z(q.y)
M = t.max(2, keepdims=True)
values = {}
effects = []
for method, x in [
    ("total", q["MCAA MBAA DCAA TCAA DBAA".split()].sum(1)),
    ("hist", q.y_treeH),
    ("ref", q.y_treeA),
    ("profile", q.y_treeX),
    ("both", q.y_treeAX),
    ("rank", q.reorder),
]:
    h = z(x)
    win = h >= h.max(2, keepdims=True) - 1e-9
    w = win / win.sum(2, keepdims=True)
    for k, a in [("hit", ((M - t) < 1e-9)), ("miss", M - t)]:
        v = (a * w).sum(2).mean(1)
        values[method, k] = v
        effects.append([k, method, "level", *ci(v)])
for s, l in [
    ("ref", "hist"),
    ("profile", "ref"),
    ("both", "ref"),
    ("rank", "both"),
    ("rank", "total"),
    ("total", "ref"),
    ("both", "total"),
]:
    for k in ["hit", "miss"]:
        effects.append([k, s, l, *ci(values[s, k] - values[l, k])])
pd.DataFrame(effects, columns="measure rule comparator mean lo hi".split()).to_csv(
    out / "paired.csv", index=False
)
aud = []
for direction, ax in [("sites", 1), ("visits", 2)]:

    def mat(x):
        return np.moveaxis(x, ax, -1).reshape(-1, 4).round(8)

    yy = mat(Y)
    indicators = {"HAA5": mat(X), "Cl3": mat(C), "Br2": mat(B)}

    def top(x):
        return x == x.max(1, keepdims=True)

    ok = np.logical_and.reduce([top(u).sum(1) == 1 for u in [yy, *indicators.values()]])
    for name, x in indicators.items():
        h = top(x)
        z = (top(yy) * h).sum(1) / h.sum(1)
        aud.append([direction, name, len(x), sum(h.sum(1) > 1), sum(ok), z[ok].mean()])
pd.DataFrame(
    aud, columns="axis indicator sets tied all_unique hit_unique".split()
).to_csv(out / "ties.csv", index=False)
