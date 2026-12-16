"""UCMR 4 replay on stable panels. Retain the last visit of each system."""
import numpy as np, pandas as pd
from pathlib import Path
import sys
src = Path(sys.argv[1])
m = pd.read_csv(src / 'meta.csv', dtype={'id': str})
d = pd.read_parquet(src / 'compound_matched.parquet')
d['date'] = pd.to_datetime(d.CollectionDate, format='%m/%d/%Y')
d['loc'] = list(zip(d.FacilityID, d.site))

def eligible(f):
    g = f.groupby('system')
    ok = (g.date.nunique() >= 2) & (g['loc'].nunique() >= 2) & (g.size() == g.date.nunique() * g['loc'].nunique())
    ok &= g.MethodID.nunique().eq(1) & g.same_group_totals.all()
    ids = set(ok.index[ok]) - set(f.loc[f.duplicated(['system', 'loc', 'date']), 'system'])
    return f[f.system.isin(ids)].copy()

def replay(f):
    f = f.sort_values(['system', 'loc', 'date'])
    last = f.date == f.groupby('system').date.transform('max')
    end = f[last].join(f[~last].groupby(['system', 'loc'])[['HAA5', 'HAA4_lo']].mean().rename(columns={'HAA5': 'prior', 'HAA4_lo': 'prior4'}), on=['system', 'loc']).copy()
    assert end.prior.notna().all()
    end['random'] = 1.0

    def group(x):
        return x.groupby(end.system)
    end['mid'] = (end.HAA4_lo + end.HAA4_hi) / 2
    w = {}
    for k in ['prior', 'prior4', 'HAA5', 'random']:
        pick = (end[k] >= group(end[k]).transform('max') - 1e-09).astype(float)
        w[k] = pick / group(pick).transform('sum')
    s = end.groupby('system').size().to_frame('sites')
    s['visits'] = f.groupby('system').date.nunique()
    s['days'] = f.groupby('system').date.agg('max').sub(f.groupby('system').date.min()).dt.days
    for q in ['HAA4_lo', 'mid']:
        gap = group(end[q]).transform('max') - end[q]
        for k, v in w.items():
            s[q + '_' + k + '_pct'] = group(v * (gap < 1e-09) * 100).sum()
            s[q + '_' + k + '_gap'] = group(v * gap).sum()
        for t in ['pct', 'gap']:
            s[q + '_difference_' + t] = s[q + '_HAA5_' + t] - s[q + '_prior_' + t]
    # The maximum cancels between the two shortfalls. Combine selection
    # probabilities before assigning endpoints to censored measurements.
    c = w['HAA5'] - w['prior']
    for key, x in [('lower', c >= 0), ('upper', c < 0)]:
        s[key] = group(c * end.HAA4_lo.where(x, end.HAA4_hi)).sum()
    assert ((-s.HAA4_lo_difference_gap >= s.lower - 1e-08) & (-s.HAA4_lo_difference_gap <= s.upper + 1e-08)).all()
    return s
core = set(m.loc[m.strict, 'id'])
us = replay(eligible(d))
base = us.loc[us.index.isin(core)]
assert len(base) == 1030 and round(base.HAA4_lo_difference_pct.mean(), 1) == 24.2
extra = us.loc[~us.index.isin(core)]
rows = []

def report(name, v):
    if not len(v):
        return
    p = v.drop(columns=['visits', 'sites', 'days'])
    ci = np.random.default_rng(713).multinomial(len(v), np.full(len(v), 1 / len(v)), size=2000) @ p.to_numpy() / len(v)
    for k, avg, (l, h) in zip(p.columns, p.mean(), np.quantile(ci, [0.025, 0.975], axis=0).T):
        rows.append([name, len(v), v.sites.min(), v.sites.max(), v.visits.min(), v.visits.max(), k, avg, l, h])
report('core', base)
report('additional', extra)
for n in [2, 3, 4, 5, 8]:
    report('sites_' + str(n), extra[extra.sites.eq(n)])
report('sites_5plus', extra[extra.sites.ge(5)])
report('four_visits', extra[extra.visits.eq(4)])
report('short_span_excluded', extra[extra.days >= 180])
pd.DataFrame(rows, columns=['panel', 'systems', 'min_sites', 'max_sites', 'min_visits', 'max_visits', 'metric', 'mean', 'lo', 'hi']).to_csv(src / 'validation.csv', index=False, float_format='%.7f')
