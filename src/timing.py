"""Replay four-site decisions using only earlier HAA5 or same-day HAA5."""
import numpy as np, pandas as pd
from pathlib import Path
import sys
src = Path(sys.argv[1])
m = pd.read_csv(src / 'meta.csv', dtype={'id': str})
d = pd.read_parquet(src / 'compound_matched.parquet')
d = d[d.system.isin(m.id[m.strict])].copy()
d['dt'] = pd.to_datetime(d.CollectionDate, format='%m/%d/%Y')
d = d.sort_values(['system', 'dt', 'FacilityID', 'site'])
assert len(d) == 16480 and d.groupby(['system', 'dt']).size().eq(4).all()
assert d.groupby(['system', 'FacilityID', 'site']).dt.nunique().eq(4).all()

def arr(k):
    return d[k].to_numpy().reshape(1030, 4, 4)
x = arr('HAA5')
assert (np.diff(arr('dt')[:, :, 0], axis=1) > np.timedelta64(0, 'D')).all()
boot = np.random.default_rng(216).multinomial(1030, np.full(1030, 1 / 1030), size=2000) / 1030
rows = []
for sub, y in [('zero', arr('HAA4_lo')), ('midpoint', (arr('HAA4_lo') + arr('HAA4_hi')) / 2)]:

    def score(x, y):
        w = x >= x.max(-1, keepdims=True) - 1e-09
        gap = y.max(-1, keepdims=True) - y
        return np.stack([(w * k).sum(-1) / w.sum(-1) for k in (100 * (gap < 1e-09), gap, 100 * (gap > 1 + 1e-09))], axis=-1)
    if sub == 'zero':
        check = score(x, y).mean((0, 1))
        assert np.allclose(check.round(1), [62.7, 0.4, 9.1])
    sel = {'prior_mean': np.cumsum(x, axis=1)[:, :3] / np.arange(1, 4)[None, :, None], 'previous': x[:, :3], 'same_day': x[:, 1:], 'random': np.zeros_like(x[:, 1:])}
    a = {k: score(v, y[:, 1:]) for k, v in sel.items()}
    for k in ['same_day', 'random', 'previous']:
        a[k + '-prior_mean'] = a[k] - a['prior_mean']
    for k, v in a.items():
        for j in [0, 1, 2, 3]:
            t = v[:, j] if j < 3 else v.mean(1)
            rows.append([sub, k, j + 2 if j < 3 else '2-4', *np.vstack([t.mean(0), np.quantile(boot @ t, [0.025, 0.975], axis=0)]).T.flatten()])
    if sub == 'zero':
        delta = a['same_day-prior_mean'][:, -1, 0]
        assert ((delta > 0).sum(), (delta < 0).sum()) == (364, 111)
        print('Final visit, systems with higher and lower selection probabilities:', (delta > 0).sum(), (delta < 0).sum())
pd.DataFrame(rows, columns=['substitution', 'rule', 'visit'] + [c + s for c in ['hit_pct', 'gap', 'gt1_pct'] for s in ['', '_lo', '_hi']]).to_csv(src / 'timing.csv', index=False, float_format='%.7f')
