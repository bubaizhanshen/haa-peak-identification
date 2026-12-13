"""Factorial experiment. Features never depend on a masked current Y."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

v = Path(sys.argv[1])
k = int(sys.argv[2])
mode = ["H", "A", "X", "AX"][k]
u = pd.read_parquet(v / "US.parquet")
meta = pd.read_csv(v / "meta.csv", dtype={"id": str, "st": str}).set_index("id")
folds = pd.Series(-1, index=meta.index)
ids = meta.index[meta.strict]
for j, (tr, te) in enumerate(GroupKFold(5).split(ids, groups=meta.loc[ids, "st"])):
    folds.loc[meta.st.isin(meta.loc[ids[te], "st"])] = j
assert (folds[ids] >= 0).all()
raw = pd.read_parquet(v / "compound_matched.parquet")
raw["loc"] = raw.FacilityID + "|" + raw.site
raw["dl3"] = sum(raw[c + "_hi"] - raw[c + "_lo"] for c in ["BCAA", "BDCAA", "DBCAA"])
extra = pd.read_parquet(v / "US_extra.parquet")
core = pd.read_parquet(v / "core.parquet")
c = pd.concat([core, extra]).reset_index(drop=True)
xs = "MCAA DCAA TCAA MBAA DBAA".split()
d = u[u.t.eq(4)].merge(
    raw[raw.SampleEventCode.eq("SE4")][["system", "loc", "dl3"]],
    left_on=["id", "loc"],
    right_on=["system", "loc"],
    validate="one_to_one",
)
c = (
    c.drop(columns="threedl")
    .merge(d[["id", "loc", "day", "dl3"] + xs], validate="one_to_one")
    .rename(columns={"dl3": "threedl"})
)
assert len(c) == len(core) + len(extra)
for i in [1, 2, 3]:
    c = c.merge(
        u[u.t == i][["id", "loc", "x"]].rename(columns={"x": "x" + str(i)}),
        validate="one_to_one",
    )
assert len(c) == len(core) + len(extra)
c["core"] = c.id.isin(ids)
c["fold"] = c.id.map(folds)
c = c[c.fold >= 0].copy()
p = c.merge(c, on=["id", "day", "N", "core", "fold"], suffixes=["", "_r"])
p = (
    p[p["loc"] != p.loc_r]
    .sort_values(["id", "day", "loc_r", "loc"])
    .reset_index(drop=True)
)
assert len(p) == sum(c.N - 1)
print("features", mode, len(p), len(c), c.N.max(), flush=True)
p["g"] = p.groupby(["id", "day", "loc_r"]).ngroup()
g = p.g.values
s = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
n = p.N.values - 1


def avg(z):
    return np.add.reduceat(np.asarray(z), s)[g] / n


def make(y):
    f = {}
    local = {}

    def add(q, t, r):
        m = avg(t)
        f[q + "avg"] = m
        f[q + "ref"] = r
        f[q + "diff"] = m - r
        f[q + "mad"] = avg(abs(t - m))
        local[q] = t
        local[q + "dev"] = t - m
        local[q + "delta"] = t - r

    for col in [y + j for j in "bcd"] + ["x1", "x2", "x3"]:
        add(col, p[col].values, p[col + "_r"].values)

    def hist(z):
        return p[[y + j + z for j in "bcd"]].mean(1).values

    add("history", hist(""), hist("_r"))
    day = p.day.values * (2 * np.pi / 365.25)
    f.update(sin=np.sin(day), cos=np.cos(day))
    if "A" in mode:
        f["A"] = p[y + "_r"].values
        f["Achange"] = f["A"] - hist("_r")
        f["Ashift"] = f["A"] - p[y + "d_r"].values
    if "X" in mode:
        for x in xs:
            add(x, p[x].values, p[x + "_r"].values)
        add("HAA5", p[xs].sum(1).values, p[[x + "_r" for x in xs]].sum(1).values)
    return np.stack(list(f.values()), 1), np.stack(list(local.values()), 1)


out = p[
    "id loc loc_r day N core fold g y ydl three threedl yb yc yd y_r yb_r yc_r yd_r".split()
    + xs
].copy()
for y in ["y", "three"]:
    base, local = make(y)
    x = np.column_stack((base, local))
    Y = p[y].values
    ym = avg(Y)
    pred = {nm: np.zeros(len(p)) for nm in ["linear", "tree", "level", "contrast"]}

    def model():
        return HGB(
            loss="absolute_error",
            max_iter=80,
            learning_rate=0.075,
            max_leaf_nodes=10,
            min_samples_leaf=35,
            early_stopping=False,
            random_state=61,
        )

    for j in range(5):
        tr = (p.core.values) & (p.fold.values != j)
        te = p.fold.values == j
        assert set(p.id[tr]).isdisjoint(p.id[te])
        for nm, est, X, Z, idx, ii in [
            (
                "linear",
                make_pipeline(StandardScaler(), Ridge(alpha=12)),
                x,
                Y,
                np.where(tr)[0],
                np.where(te)[0],
            ),
            ("tree", model(), x, Y, np.where(tr)[0], np.where(te)[0]),
            ("level", model(), base, ym, s[tr[s]], s[te[s]]),
            ("contrast", model(), x, Y - ym, np.where(tr)[0], np.where(te)[0]),
        ]:
            pred[nm][ii] = est.fit(X[idx], Z[idx]).predict(X[ii])
    level = pred["level"][s][g]
    shape = pred["contrast"] - avg(pred["contrast"])
    assert np.allclose(avg(shape), 0)
    for nm, z in dict(
        linear=pred["linear"], tree=pred["tree"], split=level + shape
    ).items():
        out[y + "_" + nm + mode] = z.clip(0)
    out[y + "_mu" + mode] = level
    out[y + "_dev" + mode] = shape
out.to_parquet(v / ("pred" + mode + ".parquet"), index=False)
