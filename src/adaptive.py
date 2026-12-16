"""Predict assay and round differences from the coarse screen only."""
from retest import raw, quartet, solve, possible, eps, src, np, pd
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.model_selection import GroupKFold

def screen(low, high, masked, nd, prior, limit):
    # This function receives no restored value, recovery flag or system ID.
    feasible = possible(low, high)
    available = feasible & masked & (feasible.sum(1)>1)[:,None]
    eligible = available.sum(1)
    order = np.sort(high, axis=1)
    second = np.where(np.eye(4,dtype=bool)[low.argmax(1)],-np.inf,high).max(1)
    return pd.DataFrame(dict(candidates=feasible.sum(1), eligible=eligible,
        mean_width=(high-low).mean(1), max_width=(high-low).max(1),
        upper_gap=order[:,-1]-order[:,-2], rival_overlap=second-low.max(1),
        nd_components=nd.sum(1), median_lower=np.median(low,axis=1),
        leading_lower=low.max(1), prior_detect=prior, reduction=1-2/limit))

def dataset(limit):
    a=quartet(raw.assign(ok=raw.same_group_totals),[])
    def mat(k):
        return a[k].to_numpy().reshape(-1,4)
    system=mat('system')[:,0]
    dates=mat('date')[:,0]
    assert np.all(mat('TBAA_mrl')==2)
    x=mat('TBAA_lo')
    hidden=x<limit-eps
    assert (mat('TBAA_hi')[hidden]<=limit+eps).all()
    # Serialise the same coarsened observation for all TBAA values below limit.
    acids=['BCAA','BDCAA','DBCAA']
    l=sum(mat(k+'_lo') for k in acids)+np.where(hidden,0,x)
    h=sum(mat(k+'_hi') for k in acids)+np.where(hidden,limit,x)
    nd=sum((mat(k+'_lo')==0).astype(int) for k in acids)+hidden
    detected=pd.Series((~hidden).mean(1))
    prior=detected.groupby(system).transform(lambda s:s.shift().expanding().mean()).fillna(-1)
    X=screen(l,h,hidden,nd,prior,limit)
    # Other acids measured on the screen, excluding TBAA.
    for acid in acids:
        X[acid]=np.median(mat(acid+'_lo'),axis=1)
    r=solve(l,h,mat('HAA4_lo'),mat('HAA4_hi'),hidden)
    assert np.array_equal(X.eligible,r.batch)
    ids=pd.DataFrame(dict(system=system,date=dates,limit=limit))
    return X,r[['batch','upper','pair','rounds']],ids

def evaluate(levels,tag):
    X,Y,I=[pd.concat(z,ignore_index=True) for z in zip(*(dataset(v) for v in levels))]
    n=len(X)
    group=I.system
    # Differences relative to all-candidate testing. Zero for <=1 eligible.
    b=Y.batch.to_numpy()
    start=(b>0).astype(int)
    tests=np.column_stack([b,Y.pair,Y.upper])
    rounds=np.column_stack([start,Y.rounds,Y.upper])
    diff=np.column_stack([b-Y.pair,b-Y.upper,Y.rounds-start,Y.upper-start])
    use=b>=2
    assert (diff[~use]==0).all()
    features=dict(count=['eligible'],screen=[c for c in X if c!='prior_detect'],tree=list(X))
    # Savings relative to completing all eligible tests on that schedule.
    max_extra=np.column_stack([np.maximum(np.ceil(b/2)-1,0),b-start])
    target=np.column_stack([diff[:,:2],max_extra[:,0]-diff[:,2]])
    assert (target>=0).all() and np.allclose(max_extra[:,1]-diff[:,3],target[:,1])
    features['early']=list(X)
    features['no_history']=features['screen']
    features['early_count']=['eligible']
    features['geometry']=[c for c in X if c not in ('BCAA','DBCAA','BDCAA')]
    # The second pair can contain just one sample after pruning.
    assert (target[:,0]+eps>=target[:,2]).all()
    def fit(ix,cols,early=False):
        return DecisionTreeRegressor(max_depth=3,min_samples_leaf=50,random_state=730).fit(X.loc[ix,cols],(target if early else diff)[ix])
    folds=np.full(n,-1)
    predictions={k:np.zeros_like(diff) for k in features}
    if tag=='later':
        year=I.date.dt.year
        take=year.groupby(group).transform('min')>=2020
        splits=[(np.flatnonzero(year<2020),np.flatnonzero(take))]
    else:
        take=np.ones(n,bool)
        splits=GroupKFold(5).split(X,groups=group)
    for f,(tr,te) in enumerate(splits):
        assert not set(group[tr]).intersection(group[te])
        folds[te]=f
        tr=tr[use[tr]]
        te=te[use[te]]
        for k,cols in features.items():
            early=k in ['early','no_history','early_count','geometry']
            est=fit(tr,cols,early).predict(X.loc[te,cols])
            if early:
                # Pairs test both sites when only two remain at the outset.
                est[b[te]==2,0]=0
                est[b[te]==2,2]=0
                est[:,:2]=np.minimum(est[:,:2],b[te,None]-[2,1])
                est[:,2]=np.minimum(est[:,2],max_extra[te,0])
                est[:,2]=np.clip(est[:,2],est[:,0]-np.maximum(0,b[te]-3),np.minimum(1,est[:,0]))
                est[:,1]=np.maximum(est[:,1],est[:,0])
                est=np.column_stack([est[:,:2],max_extra[te]-est[:,[2,1]]])
            predictions[k][te]=est
    if tag=='later':
        group=group[take].reset_index(drop=True)
        n=len(group)
        tests,rounds,use,folds=[v[take] for v in (tests,rounds,use,folds)]
        predictions={k:v[take] for k,v in predictions.items()}
        I,X,Y=[v[take].reset_index(drop=True) for v in (I,X,Y)]
    assert (folds>=0).all() and pd.Series(folds).groupby(group).nunique().max()==1
    print(tag,n,group.nunique(),use.sum(),group[use].nunique(),(b>0).sum())
    if tag=='primary':
        model=fit(use,features['early'],True)
        (src/'schedule_tree.txt').write_text(export_text(model,feature_names=list(X),decimals=6))
        print(export_text(model,feature_names=list(X),decimals=3))
    predictions['direct']=predictions['tree']; predictions['tree']=predictions['early']
    out=pd.concat([I,X,Y.drop(columns='batch')],axis=1)
    out['fold']=folds
    for j,k in enumerate(['pair_saved','single_saved','pair_extra','single_extra']):
        out[k]=predictions['tree'][:,j]
    rows=[]; group_ids=pd.factorize(group)[0]; bootstrap=[]
    for ratio in [0,.005,.01,.02,.05,.1,.25,.5,1,2,3]:
        cost=tests+ratio*rounds
        pick={}
        for k,v in predictions.items():
            pick[k]=np.column_stack([np.zeros(n),v[:,:2]-ratio*v[:,2:]]).argmax(1)
        def at(mat,idx):return mat[np.arange(n),idx]
        if ratio==0:
            pick['tree'][use]=2
        adaptive=at(cost,pick['tree'])
        out['action_'+str(ratio)]=pick['tree']
        best=cost.sum(0).argmin()
        total=cost.sum(0)[best]
        if tag!='pooled':
            bootstrap.append(np.column_stack([np.bincount(group_ids,weights=v) for v in [*cost.T,adaptive,at(cost,pick['early_count'])]]))
        stats=np.bincount(pick['tree'][use],minlength=3)
        rows.append([tag,ratio,n,group.nunique(),use.sum(),*(cost.sum(0)),at(cost,pick['early_count']).sum(),
            at(cost,pick['no_history']).sum(),adaptive.sum(),cost.min(1).sum(),*stats,
            at(tests,pick['tree']).sum(),at(rounds,pick['tree']).sum(),1-adaptive.sum()/total,
            (adaptive<cost[:,best]-eps).sum(),(adaptive>cost[:,best]+eps).sum(),at(cost,pick['direct']).sum(),at(cost,pick['geometry']).sum()])
    if bootstrap:
        vals=np.hstack(bootstrap)
        m=len(vals)
        gen=np.random.default_rng(730)
        z=np.vstack([gen.multinomial(m,np.full(m,1/m),100)@vals for _ in range(20)]).reshape(2000,len(rows),5)
        for i,row in enumerate(rows):
            for ref in [z[:,i,:3].min(1),z[:,i,4]]:
                row.extend(np.quantile(1-z[:,i,3]/ref,[.025,.975]))
    else:
        for row in rows: row.extend([np.nan]*4)
    if tag!='pooled':
        out.to_csv(src/('schedule_oof.csv' if tag=='primary' else 'schedule_later.csv'),index=False)
    return rows

if __name__=='__main__':
    rows=evaluate([4],'primary')+evaluate([2.5,3,4,6,8],'pooled')+evaluate([4],'later')
    cols='panel ratio dates systems choices batch pairs singles count screen adaptive hindsight n_batch n_pairs n_singles tests rounds saving wins losses direct geometry lo hi count_lo count_hi'
    tab=pd.DataFrame(rows,columns=cols.split())
    tab.to_csv(src/'schedule_cost.csv',index=False)
    print(tab.iloc[:11,[1,5,6,7,8,9,10,11,12,13,14,17]].round(4).to_string(index=False))
