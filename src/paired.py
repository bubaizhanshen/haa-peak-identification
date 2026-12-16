"""Paired retest comparisons. Preserve native intervals at the follow-up limit."""
from retest import raw, quartet, solve, possible, eps, src, np, pd

def replay():
    a = quartet(raw.assign(ok=raw.same_group_totals), [])
    def mat(k):
        return a[k].to_numpy().reshape(-1, 4)
    L, H, x, X = map(mat, ['HAA4_lo','HAA4_hi','TBAA_lo','TBAA_hi'])
    assert np.all(mat('TBAA_mrl') == 2)
    hidden = x < 4 - eps
    assert (X[hidden] <= 4).all()
    l = np.where(hidden, L-x, L)
    h = np.where(hidden, H-X+4, H)
    p = mat('HAA5')
    assert np.isfinite(p).all()
    r = solve(l,h,L,H,hidden,p)
    blind = solve(l,h,L,H,hidden)
    assert blind.proxy.isna().all()
    assert blind.drop(columns='proxy').equals(r.drop(columns='proxy'))
    r['blind'] = blind.upper
    r['system'],r['date'] = mat('system')[:,0],mat('date')[:,0]
    r['nd'] = (H>L+eps).sum(1)
    r['TBAA_nd'] = (x==0).sum(1)
    r['median_lower'] = np.median(L,axis=1)
    r['median_upper'] = np.median(H,axis=1)
    r['saved'] = r.proxy-r.upper
    eligible = possible(l,h)&hidden&(~r.initial.to_numpy()[:,None])
    def top(z):
        scores = np.where(eligible,z,-np.inf)
        return scores >= scores.max(1)[:,None]-eps
    r['same_leaders'] = (top(p)==top(h)).all(1)
    ranked = np.sort(np.where(eligible,h,-np.inf),axis=1)
    multi = r.batch>=2
    r.loc[multi,'gap'] = ranked[multi,-1]-ranked[multi,-2]
    r.loc[multi,'spread'] = ranked[multi,-1]-ranked[multi,4-r.batch[multi].to_numpy()]
    r['width'] = np.max(h-l,axis=1)
    r['lower_order'] = solve(l,h,L,H,hidden,l).proxy
    assert (r.loc[r.nd==0,'lower_order']==r.loc[r.nd==0,'upper']).all()
    return r

def paired(a,tag):
    g = a.groupby('system')[['upper','proxy','saved']].sum()
    rng = np.random.default_rng(730)
    n = len(g)
    weights = np.full(n,1/n)
    b = np.vstack([rng.multinomial(n,weights,100)@g.to_numpy() for _ in range(20)])
    def limits(z):
        return np.percentile(z,[2.5,97.5])
    return [tag,len(a),n,a.initial.sum(),a.final.sum(),a.batch.sum(),a.upper.sum(),a.proxy.sum(),
            a.blind.sum(),a.pair.sum(),a.rounds.sum(),(a.batch>0).sum(),
            (a.saved>eps).sum(),(a.saved<-eps).sum(),(g.saved>eps).sum(),(g.saved<-eps).sum(),
            g.saved.mean(),*limits(b[:,2]/n),a.saved.sum()/a.proxy.sum(),*limits(b[:,2]/b[:,1]),
            a.loc[~a.final,'upper'].sum(),a.random.sum(),a.reverse.sum(),a.lower_order.sum()]

if __name__=='__main__':
    r = replay()
    q = r[r.nd==0]
    assert len(q)==186 and q.upper.sum()==277 and q.proxy.sum()==285
    r.to_csv(src/'paired_dates.csv', index=False)
    g = r.groupby([r.nd.gt(0).rename('censored'),'system'])
    s = g[['batch','upper','proxy','saved']].sum()
    s['dates'] = g.size()
    s.to_csv(src/'paired_systems.csv')
    rows=[paired(a,t) for t,a in [('complete',q),('native_nd',r[r.nd>0]),('all_four_nd',r[r.nd==4]),('four_TBAA_nd',r[r.TBAA_nd==4]),('partial_nd',r[(r.nd>0)&(r.nd<4)])]]
    pd.DataFrame(rows,columns='panel dates systems before after batch upper proxy blind pair rounds batch_rounds win loss syswin sysloss persystem persystem_lo persystem_hi fraction lo hi unresolved_tests random reverse lower_order'.split()).to_csv(src/'retest_paired.csv',index=False)
    # Minimize tests + r * rounds, with independent schedules for each date.
    costs = pd.DataFrame({'ratio':[0,.25,36/110,.5,153/161,1,2,117/51,3]})
    for key,t,k in [('single',q.upper,q.upper),('pairs',q.pair,q.rounds),('batch',q.batch,q.batch>0)]:
        costs[key] = t.sum()+k.sum()*costs.ratio
    costs.to_csv(src/'round_costs.csv',index=False)
