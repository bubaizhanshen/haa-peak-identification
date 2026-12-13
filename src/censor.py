"""Bound the change in peak identification over feasible site rankings."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
eps = 1e-9
raw = pd.read_parquet(out / "compound_matched.parquet")
meta = pd.read_csv(out / "meta.csv", dtype={"id": str})
strict = set(meta.loc[meta.strict, "id"])
raw["loc"] = raw.FacilityID + "|" + raw.site
raw["date"] = pd.to_datetime(raw.CollectionDate, format="%m/%d/%Y")
species = ["BCAA", "BDCAA", "DBCAA", "TBAA"]


def choices(x):
    v = x >= x.max(-1, keepdims=True) - eps
    return v / v.sum(-1, keepdims=True)


def winners(l, h):
    # A site can be a maximum if its upper endpoint reaches the largest lower endpoint.
    return h >= l.max(-1, keepdims=True) - eps


def interval(c, l, h):
    return (np.minimum(c * l, c * h).sum(-1), np.maximum(c * l, c * h).sum(-1))


def paired(x):
    # A fixed N-vector of independent system summaries. Resample whole systems.
    x = np.asarray(x)
    rng = np.random.default_rng(240913)
    v = np.concatenate(
        [x[rng.integers(len(x), size=(100, len(x)))].mean(1) for _ in range(20)]
    )
    return list(np.quantile(v, [0.025, 0.975]))


# Weighted limiting case for the original fixed predictions over all four rotations.
pr = pd.read_csv(out / "replay.csv.gz", dtype={"id": str})
pr["dc"] = (pr.qAX - pr.qH) / 4
last = raw[raw.system.isin(strict) & raw.SampleEventCode.str.endswith("4")].copy()
last = last.merge(
    pr.groupby(["id", "loc"]).dc.sum().reset_index(),
    left_on=["system", "loc"],
    right_on=["id", "loc"],
    validate="1:1",
)
assert len(last) == 4120 and last.groupby("system").size().eq(4).all()
last.sort_values(["system", "loc"], inplace=True)


def arr(k):
    return last[k].to_numpy().reshape(-1, 4)


c = arr("dc")
assert np.allclose(c.sum(1), 0)
flag = (arr("TBAA_lo") <= 0).all(1)
assert flag.sum() == 969
assert np.allclose(arr("TBAA_hi")[flag], 2)
lo = arr("HAA4_lo")
hi = arr("HAA4_hi")
low, high = interval(c, lo, hi)
weight = np.maximum(-c, 0).sum(1) * flag
zero = low + 2 * weight
assert np.isclose(zero.mean() / weight.mean(), 0.8798110906803447)
assert np.isclose(low.mean(), -0.46824077669902914)
pd.DataFrame(
    dict(
        system=last.system.to_numpy()[::4],
        all_nd=flag,
        weight=weight,
        at_zero=zero,
        at_two=low,
    )
).to_csv(out / "weights.csv", index=False)
print(
    "weights",
    weight.mean(),
    np.count_nonzero(weight),
    np.unique(weight, return_counts=True),
)
a = np.sort(weight[flag])[::-1]
rows = []
for base in [0, 0.3, 0.5, 0.75, 0.88, 1.0, 2.0]:
    path = (
        zero.mean() - weight.mean() * base - (2 - base) * np.r_[0, a.cumsum()] / len(c)
    )
    assert np.isclose(path[-1], low.mean())
    for j, v in enumerate(path):
        rows.append([base, j, v])
    print(
        "range", base, "lower", path[0], "first nonpositive", np.where(path <= 0)[0][0]
    )
pd.DataFrame(rows, columns=["base", "exceptions", "lower"]).to_csv(
    out / "excursions.csv", index=False
)
keep = np.array([[j for j in range(4) if j != i] for i in range(4)])
# Joint identification of hit-rate contrasts. Predictions are fixed at archive values.
pr = pr.merge(pd.read_csv(out / "order.csv.gz", dtype={"id": str}), validate="1:1")
pr.sort_values(["id", "loc_r", "loc"], inplace=True)
loc = last["loc"].to_numpy().reshape(-1, 4)
assert np.array_equal(pr["loc"].to_numpy().reshape(-1, 4, 3), loc[:, keep])
assert np.array_equal(pr["loc_r"].to_numpy().reshape(-1, 4, 3)[:, :, 0], loc)
assert np.allclose(pr.y.to_numpy().reshape(-1, 4, 3), lo[:, keep])
P = {
    name: choices(pr[field].to_numpy().reshape(-1, 4, 3))
    for name, field in [
        ("history", "y_treeH"),
        ("reference", "y_treeA"),
        ("profiles", "y_treeX"),
        ("joint", "y_treeAX"),
        ("reorder", "reorder"),
    ]
}
P["sum"] = choices(
    pr["MCAA MBAA DCAA TCAA DBAA".split()].sum(1).to_numpy().reshape(-1, 4, 3)
)
pairs = [
    ("reference", "history"),
    ("joint", "history"),
    ("joint", "reference"),
    ("profiles", "reference"),
    ("reorder", "joint"),
    ("reorder", "sum"),
]
for new, base in pairs:
    P[new + "-" + base] = P[new] - P[base]
patterns = np.array(
    [
        p
        for p in itertools.product(range(4), repeat=4)
        if set(p) == set(range(max(p) + 1))
    ]
)
assert len(patterns) == 75


def feasible(l, h):
    # Intersect intervals in each tied block. Its upper limit must exceed all
    # lower limits of preceding blocks. A second check builds explicit witnesses.
    feasible = []
    for pattern in patterns:
        prev = np.full(len(l), -np.inf)
        ok = np.ones(len(l), dtype=bool)
        zz = np.zeros_like(l)
        for k in range(pattern.max() + 1):
            group = pattern == k
            left = l[:, group].max(1)
            right = h[:, group].min(1)
            ok &= (right >= left - eps) & (right > prev + eps)
            prev = np.maximum(prev, left)
            zz[:, group] = prev[:, None]
        # Construct an actual assignment from high to low using successive midpoints.
        top = np.full(len(l), np.inf)
        alt = np.ones(len(l), dtype=bool)
        for k in reversed(range(pattern.max() + 1)):
            group = pattern == k
            a = zz[:, group][:, 0]
            b = h[:, group].min(1)
            chosen = np.minimum(b, (a + top) / 2)
            alt &= (chosen >= a - eps) & (chosen < top - eps)
            top = chosen
        assert np.array_equal(alt, ok)
        feasible.append(ok)
    return np.stack(feasible, axis=1)


def hit_bounds(l, h):
    feas = feasible(l, h)
    assert feas.any(1).all()
    hit = patterns[:, keep] == patterns[:, keep].max(2, keepdims=True)
    for k, v in P.items():
        value = v.reshape(len(l), 12) @ hit.reshape(75, 12).T / 4
        yield (
            k,
            np.where(feas, value, np.inf).min(1),
            np.where(feas, value, -np.inf).max(1),
        )


bounds = {k: (a, b) for k, a, b in hit_bounds(lo, hi)}


def hit(y, p):
    t = y[:, keep]
    return (p * winners(t, t)).sum(2).mean(1)


def short(y, p):
    t = y[:, keep]
    return ((t.max(2, keepdims=True) - t) * p).sum(2).mean(1)


def resolved(y):
    t = y[:, keep]
    return (winners(t, t).sum(2) == 1).mean()


sub = []
for name, frac in [("zero", 0), ("half", 0.5), ("sqrt", 1 / np.sqrt(2)), ("upper", 1)]:
    y = lo + frac * (hi - lo)
    for k, p in P.items():
        h = hit(y, p)
        l, u = bounds[k]
        assert ((l - eps <= h) & (h <= u + eps)).all()
        sub.append(
            [name, k, h.mean(), l.mean(), u.mean(), short(y, p).mean(), resolved(y)]
        )
pd.DataFrame(
    sub,
    columns=[
        "substitute",
        "rule",
        "hit",
        "lower",
        "upper",
        "shortfall",
        "point_unique",
    ],
).to_csv(out / "hit_bounds.csv", index=False)
print("Unrestricted joint hit bounds")
for k, (l, u) in bounds.items():
    print(k, l.mean(), hit(lo, P[k]).mean(), u.mean())
# Recalculate assuming the undetected TBAA levels on a date are identical.
# Common offsets do not affect rank. Other intervals retain their full widths.
small = hi - flag[:, None] * 2
flat = []
for k, a, b in hit_bounds(lo, small):
    l, u = bounds[k]
    assert np.all(a >= l - eps) and np.all(b <= u + eps)
    flat.append([k, a.mean(), b.mean()])
pd.DataFrame(flat, columns=["rule", "lower", "upper"]).to_csv(
    out / "shared.csv", index=False
)
# Artificial masking with frozen primary predictions. No target imputation or retraining.
checks = []
for nm, sp, levels, fx in [
    ("four", species, [2, 3, 4, 5, 6, 8], "y"),
    ("three", species[:3], [0.3, 0.5, 1, 2, 3, 4], "three"),
]:
    x = arr(sp[-1] + "_lo")
    Y = sum(arr(ss + "_lo") for ss in sp)
    valid = np.logical_and.reduce([(arr(ss + "_lo") > 0).all(1) for ss in sp])
    preds = [
        choices(pr[fx + "_tree" + q].to_numpy().reshape(-1, 4, 3)) for q in ("H", "AX")
    ]
    pc = preds[1] - preds[0]
    cc = np.zeros_like(Y)
    for j, idx in enumerate(keep):
        cc[:, idx] += pc[:, j] / 4
    measured = hit(Y, pc)
    actual = (cc * Y).sum(1)
    assert np.allclose(actual, -short(Y, pc))
    pat = Y[:, None, :, None] - Y[:, None, None, :]
    signs = np.where(abs(pat) < eps, 0, np.sign(pat))
    rankdiff = np.sign(patterns[:, :, None] - patterns[:, None, :])
    match = (signs == rankdiff[None, :, :, :]).all((2, 3))
    assert (match.sum(1) == 1).all()
    for level in levels:
        L = Y - np.where(x < level, x, 0)
        H = L + (x < level) * level
        feas = feasible(L, H)
        assert (feas & match).any(1).all()
        possible = patterns[:, keep] == patterns[:, keep].max(2, keepdims=True)
        val = pc.reshape(-1, 12) @ possible.reshape(75, -1).T / 4
        ll = np.where(feas, val, np.inf).min(1)
        uu = np.where(feas, val, -np.inf).max(1)
        assert (measured >= ll - eps).all() and (measured <= uu + eps).all()
        l, u = interval(cc, L, H)
        assert (actual >= l - eps).all() and (actual <= u + eps).all()
        checks.append(
            [
                nm,
                level,
                valid.sum(),
                (x[valid] < level).mean(),
                *[
                    v[valid].mean()
                    for v in [
                        measured,
                        hit(L, pc),
                        ll,
                        uu,
                        actual,
                        (cc * L).sum(1),
                        l,
                        u,
                    ]
                ],
            ]
        )
pd.DataFrame(
    checks,
    columns="endpoint limit systems fraction hit_gain zero_hit_gain hit_low hit_high short_gain zero_short_gain short_low short_high".split(),
).to_csv(out / "frozen.csv", index=False)
# Distributional stress tests: each masked TBAA has the same marginal U[0,2].
# Change only the extent of within-date sharing. Nondetects outside these four
# TBAA values stay at half their limits. Arbitrary scenarios, not field estimates.
sim = []
for share in [0, 0.25, 0.5, 0.75, 1]:
    rng = np.random.default_rng(1402)
    vals = []
    for j in range(100):
        y = np.broadcast_to((lo + hi) / 2, (10,) + lo.shape).copy()
        indep = rng.uniform(0, 2, (10, flag.sum(), 4))
        common = rng.uniform(0, 2, (10, flag.sum(), 1))
        shared = rng.random((10, flag.sum(), 1)) < share
        y[:, flag] += np.where(shared, common, indep) - 1
        for t in y:
            gain = hit(t, P["joint-history"])
            a, b = bounds["joint-history"]
            assert ((a <= gain + eps) & (gain <= b + eps)).all()
            vals.append([gain.mean(), (c * t).sum(1).mean()])
    vals = np.array(vals)
    for i, met in enumerate(["hit_gain", "short_gain"]):
        sim.append(
            [
                share,
                met,
                1000,
                vals[:, i].mean(),
                *np.quantile(vals[:, i], [0.025, 0.975]),
            ]
        )
pd.DataFrame(sim, columns=["share", "metric", "draws", "mean", "p025", "p975"]).to_csv(
    out / "scenarios.csv", index=False
)


# Translation invariance permits a common TBAA interval [0,d] on an all-ND date.
# For each ordered partition, a tied block must fit; all earlier block lower
# endpoints must be strictly below this block's minimum upper endpoint.
def key_gap(pattern):
    prev = np.full(len(lo), -np.inf)
    te = prev.copy()
    st = prev.copy()
    for k in range(pattern.max() + 1):
        group = pattern == k
        left = lo[:, group].max(1)
        right = small[:, group].min(1)
        te = np.maximum(te, left - right)
        st = np.maximum(st, prev - right)
        prev = np.maximum(prev, left)
    return te, st


needs = np.stack([key_gap(pt) for pt in patterns])
a, b = needs[:, 0].T, needs[:, 1].T
ptop = patterns[:, keep] == patterns[:, keep].max(2, keepdims=True)
values = P["joint-history"].reshape(-1, 12) @ ptop.reshape(75, -1).T / 4


def at(d, check=False):
    sl = d * flag[:, None]
    access = (a <= sl + eps) & (b < sl - eps)
    if check:
        assert np.array_equal(access, feasible(lo, small + sl))
    return np.where(access, values, np.inf).min(1), np.where(
        access, values, -np.inf
    ).max(1)


cuts = np.unique(np.clip(np.round(np.maximum(a, b)[flag].ravel(), 9), 0, 2))
i = 0
j = len(cuts) - 1
while j > i:
    k = (j + i) // 2
    if at(cuts[k] + 1e-8)[0].mean() > 0:
        i = k + 1
    else:
        j = k
cross = cuts[i]
assert 0 < cross < 2
assert at(cross - 1e-8)[0].mean() > 0 and at(cross + 1e-8)[0].mean() <= 0
vals = []
for d in sorted(
    set(np.linspace(0, 2, 201).round(7)) | {cross, cross - 1e-8, cross + 1e-8}
):
    l, u = at(d, d in [0, 0.1, 0.3, 0.5, 0.88, 2, cross])
    vals.append(
        [d, l.mean(), u.mean(), *(paired(l)), zero.mean() - d * weight.mean(), cross]
    )
v = pd.DataFrame(
    vals, columns="range lower upper p025 p975 short_lower transition".split()
)
v.to_csv(out / "curve.csv", index=False)
print("Hit and shortfall bounds at common ranges")
print(
    v[
        (abs(v.range - cross) < 1e-6) | v.range.isin([0, 0.1, 0.2, 0.3, 0.5, 0.88, 2])
    ].to_string(index=False)
)
print("All criteria checked. PASS")
