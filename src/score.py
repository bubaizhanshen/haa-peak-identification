"""Group predictions by system, visit and reference site."""

import numpy as np
import pandas as pd


class Groups:
    def __init__(self, d, Y):
        self.d = d
        self.y = Y
        self.n = n = d.N.to_numpy() - 1
        self.s = np.r_[0, 1 + np.flatnonzero(np.diff(d.g.values))]
        assert np.array_equal(np.diff(np.r_[self.s, len(n)]), n[self.s])
        self.g = np.repeat(np.arange(len(self.s)), n[self.s])
        self.level = self.avg(Y)
        self.peak = self.max(Y)
        self.keys = d.iloc[self.s][["id", "day", "N", "loc_r"]].reset_index(drop=True)

    def avg(self, x):
        return np.add.reduceat(np.asarray(x), self.s)[self.g] / self.n

    def max(self, x):
        return np.maximum.reduceat(x, self.s)[self.g]

    def prob(self, p):
        h = (p >= self.max(p) - 1e-9).astype(float)
        return h / (self.n * self.avg(h))

    def metrics(self, p):
        T = self.y
        err = T - p
        q = self.prob(p)
        a = self.avg(err)
        q = q * self.n

        def mn(x):
            return self.avg(x)[self.s]

        def first(x):
            return x[self.s]

        detail = dict(
            mae=mn(abs(err)),
            bias=first(a),
            level=first(abs(a)),
            space=mn(abs(err - a)),
            mse=mn(err**2),
            level2=first(a**2),
            space2=mn((err - a) ** 2),
            hit=mn(q * (T >= self.peak - 1e-9)),
            regret=mn(q * (self.peak - T)),
            span=first(self.peak + self.max(-T)),
        )
        assert np.allclose(detail["mse"], detail["level2"] + detail["space2"])
        return detail


def collapse(keys, values):
    tab = pd.DataFrame(values)
    assert len(tab) == len(keys)
    return tab.groupby([keys.id, keys.day]).mean().groupby(level=0).mean()


def ci(d, seed=631):
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    b = np.concatenate(
        [d[rng.integers(len(d), size=(100, len(d)))].mean(1) for _ in range(20)]
    )
    return [d.mean(), *np.quantile(b, [0.025, 0.975])]


def rules(p, Y):
    past = lambda suffix: p[[Y + q + suffix for q in "bcd"]].mean(1).values
    h = past("")
    a = p[Y + "_r"].values
    b = past("_r")
    return dict(
        last=p[Y + "d"].values,
        history=h,
        anchor=a,
        shift=(a + h - b).clip(0),
        ratio=np.divide(a * h, b, out=h.copy(), where=b > 0),
        half=(a + h) / 2,
    )
