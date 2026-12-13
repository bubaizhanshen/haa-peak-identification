"""Empirical peak shortfall distributions for sites and dates."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

p = Path(sys.argv[1])
m = pd.read_csv(p / "meta.csv", dtype={"id": str})
r = pd.read_parquet(p / "compound_matched.parquet")
r = (
    r[r.system.isin(m.id[m.strict])]
    .assign(loc=lambda z: z.FacilityID + "|" + z.site)
    .sort_values(["system", "loc", "SampleEventCode"])
)
x, y = [r[k].to_numpy().reshape(1030, 4, 4) for k in ("HAA5", "HAA4_lo")]
ref = (
    pd.read_csv(p / "contrasts.csv")
    .query("indicator=='HAA5' and endpoint=='four'")
    .set_index(["axis", "measure"])
)
curves = []
for axis, label in [(1, "sites"), (2, "visits")]:
    top = x >= x.max(axis, keepdims=True) - 1.0e-9
    g = np.round(y.max(axis, keepdims=True) - y, 9)
    for method, w in [
        ("HAA5", top / top.sum(axis, keepdims=True)),
        ("Random", np.full_like(y, 0.25)),
    ]:
        val = (
            pd.DataFrame({"x": g.ravel(), "mass": w.ravel() / 4120})
            .groupby("x")
            .mass.sum()
        )
        val = val[val > 0]
        assert np.isclose(val.sum(), 1)
        assert np.isclose(
            val.loc[0],
            ref.loc[label, "hit" if method == "HAA5" else "randomhit"]["mean"],
        )
        assert np.isclose(
            np.dot(val.index, val),
            ref.loc[label, "miss" if method == "HAA5" else "uniform"]["mean"],
        )
        grid = np.unique(np.r_[val.index, 1.0, 2.0, 4.0, 6.0])
        a = val.reindex(grid, fill_value=0)
        series = a.iloc[::-1].cumsum().iloc[::-1] - a
        curves.extend((label, method, x, y) for x, y in series.items())
        print(
            label,
            method,
            "P(shortfall > x) at 0, 1, 2, 4, 6 µg/L",
            series.loc[[0.0, 1.0, 2.0, 4.0, 6.0]].to_numpy(),
        )
pd.DataFrame(curves, columns=["axis", "rule", "gap", "prob"]).to_csv(
    p / "shortfall.csv", index=False
)
