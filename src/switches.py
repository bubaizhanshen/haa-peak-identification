"""Paired changes in the probability of selecting the reported maximum."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

s = Path(sys.argv[1])
src = s / "replay.csv.gz"
r = pd.read_csv(src, compression="gzip", dtype={"id": str})
assert len(r) == 12360 and r.id.nunique() == 1030 and r.core.all()
assert (r.groupby(["id", "loc_r"]).size() == 3).all()
assert (r.groupby(["id", "loc_r"]).loc.nunique() == 3).all()
r = r.sort_values(["id", "loc_r", "loc"])
z = lambda v: v.to_numpy().reshape(-1, 3)
y = z(r.y)
best = (y.max(1)[:, None] - y) < 1e-9
out = []
base = (
    pd.read_csv(s / "paired.csv")
    .query("measure=='hit' and comparator=='level'")
    .set_index("rule")
)
for k, rule in [("H", "hist"), ("A", "ref"), ("X", "profile"), ("AX", "both")]:
    x = z(r["y_tree" + k])
    top = x >= x.max(1)[:, None] - 1e-9
    h = (top * best).sum(1) / top.sum(1)
    assert np.isclose(h.mean(), base.loc[rule, "mean"])
    u = top.sum(1) == 1
    mae = abs(x - y).mean(1)
    if k == "H":
        old = h
        old_unique = u
        old_mae = mae
        continue
    for setting, mask in [
        ("all", np.ones(len(h), bool)),
        ("unique", (best.sum(1) == 1) & u & old_unique),
    ]:
        delta = (h - old)[mask]
        out.append(
            [
                rule,
                setting,
                mask.sum(),
                (delta > 0).sum(),
                (delta == 0).sum(),
                (delta < 0).sum(),
                ((mae[mask] < old_mae[mask]) & (delta < 0)).sum(),
                100 * np.clip(delta, 0, 1).mean(),
                100 * np.clip(-delta, 0, 1).mean(),
                100 * delta.mean(),
            ]
        )
df = pd.DataFrame(
    out,
    columns="model sample n improved unchanged worsened lower_mae_worse gain_pp loss_pp net_pp".split(),
)
assert (df.improved + df.unchanged + df.worsened == df.n).all()
assert np.allclose(df.gain_pp - df.loss_pp, df.net_pp)
df.to_csv(s / "switches.csv", index=False)
print(df.to_string(index=False))
