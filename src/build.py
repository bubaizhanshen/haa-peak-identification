"""Construct site histories and flag the synchronized four-visit panel."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

v = Path(sys.argv[1])
ids = ["id", "unit", "loc", "t", "day"]
acids = ["MCAA", "DCAA", "TCAA", "MBAA", "DBAA"]
extra = ["BCAA", "BDCAA", "DBCAA", "TBAA"]


def format_panel(a):
    x = a.copy()
    assert x[ids].notna().all().all()
    assert not x.duplicated(ids[:4]).any()
    for c in acids:
        x[c] = x[c + "_lo"]
    x["x"] = x[acids].sum(1)
    for col, nm in [("lo", "y"), ("hi", "u")]:
        x[nm] = x[[s + "_" + col for s in extra]].sum(1, min_count=4)
    x["z"] = x[[s + "_hi" for s in acids]].sum(1, min_count=5)
    x["three"] = x.y - x.TBAA_lo
    x["m"] = (x.y + x.u) / 2
    assert x[acids + ["y", "u", "z"]].ge(0).all().all() and (x.u >= x.y).all()
    return (
        x[
            ids
            + ["x", "y", "u", "z", "m", "three"]
            + acids
            + ["brtype", "st", "method", "ok"]
        ]
        .sort_values(ids[:4])
        .reset_index(drop=True)
    )


a = pd.read_parquet(v / "compound_matched.parquet")
a["id"] = a["unit"] = a.system
a["loc"] = a.FacilityID + "|" + a.site
a["t"] = a.SampleEventCode.str[-1].astype(int)
a["day"] = (
    pd.to_datetime(a.CollectionDate, format="%m/%d/%Y") - pd.Timestamp("1990-01-01")
).dt.days
a["st"] = a.State
a["method"] = a.MethodID
a["brtype"] = a.disinfectant.fillna("unknown")
a["ok"] = a.same_group_totals
a = format_panel(a)
a.to_parquet(v / "US.parquet", index=False)
g = a.groupby("id")
meta = g.agg(
    rows=("loc", "size"),
    nsite=("loc", "nunique"),
    nround=("t", "nunique"),
    ok=("ok", "min"),
    st=("st", "first"),
    methods=("method", "nunique"),
    disc=("brtype", "nunique"),
    dis=("brtype", "first"),
)
meta.loc[meta.disc.gt(1), "dis"] = "mixed"
ev = a.groupby(["id", "t"]).day
d = ev.min().unstack()
meta["sync"] = (ev.max() - ev.min()).groupby(level=0).max()
meta["even"] = d.diff(axis=1).iloc[:, 1:].apply(lambda s: s.between(60, 120)).all(1)
meta["span"] = d[4] - d[1]
meta["strict"] = (
    meta.ok
    & meta.rows.eq(16)
    & meta.nsite.eq(4)
    & meta.nround.eq(4)
    & meta.methods.eq(1)
    & meta.sync.eq(0)
    & meta.even
    & meta.span.between(240, 365)
)
assert meta.strict.sum() == 1030
meta.to_csv(v / "meta.csv")

cols = ["id", "loc", "day"]


def export(x, tag, names):
    x = x.sort_values(["id", "day", "loc"])
    assert not x.duplicated(cols).any()
    x["N"] = x.groupby(["id", "day"])["loc"].transform("size")
    print(
        tag,
        x.id.nunique(),
        len(x),
        len(x[["id", "day"]].drop_duplicates()),
        x.N.max(),
        sum(x.N - 1),
        flush=True,
    )
    x[
        cols + ["N"] + [s + u for s in names for u in ["a", "b", "c", "d", "", "dl"]]
    ].to_parquet(v / (tag + ".parquet"), index=False)


def compact(frame, tag, lag, delta):
    a = frame[frame.ok].copy()
    a = a.sort_values(cols)
    g = a.groupby(["id", "loc"])
    for y in ["y", "three"]:
        a[y + "dl"] = a.u - a.y if y == "y" else np.nan
        a[y + "a"] = np.nan
        for j, e in enumerate("dcb", 1):
            a[y + e] = g[y].shift(j)
    ok = g.day.diff().between(lag, delta)
    steps = ok.copy()
    for j in [1, 2]:
        ok = ok & steps.groupby([a.id, a["loc"]]).shift(j, fill_value=False)
    a = a[ok]
    if tag == "US":
        a = a[a.t.eq(4)]
        a = a[~a.id.isin(meta.id[meta.strict])]
    a = a[a.groupby(["id", "day"])["loc"].transform("size") >= 2]
    export(a, tag + "_extra", ["y", "three"])


meta = pd.read_csv(v / "meta.csv", dtype={"id": str})
us = pd.read_parquet(v / "US.parquet")
compact(us, "US", 60, 120)
aa = us[us.id.isin(meta.id[meta.strict])].sort_values(["id", "loc", "day"])
for y in ["y", "three"]:
    aa[y + "a"] = np.nan
    for j, e in enumerate("dcb", 1):
        aa[y + e] = aa.groupby(["id", "loc"])[y].shift(j)
raw = pd.read_parquet(v / "compound_matched.parquet")
raw["loc"] = raw.FacilityID + "|" + raw.site
rr = raw[raw.system.isin(aa.id)].sort_values(["system", "loc", "SampleEventCode"])
assert (aa["loc"].values == rr["loc"].values).all() and np.allclose(aa.y, rr.HAA4_lo)
aa["ydl"] = aa.u - aa.y
aa["threedl"] = (aa.ydl - (rr.TBAA_hi - rr.TBAA_lo).values).clip(lower=0)
export(aa[aa.t == 4], "core", ["y", "three"])
