"""Check direct bounds by winner-set enumeration and compare separate vs joint optimization."""
from pathlib import Path
import io,itertools
import numpy as np,pandas as pd
import sys
src=Path(sys.argv[1])
def read(k):
 return (src/Path(k).name).read_bytes()
eps=1e-9
meta=pd.read_csv(io.BytesIO(read('results/meta.csv')),dtype={'id':str})
raw=pd.read_parquet(io.BytesIO(read('inputs/origin/reporting_limits/results/compound_matched.parquet')))
d=raw[raw.system.isin(meta.id[meta.strict])].sort_values(['system','CollectionDate','FacilityID','site'])
l,h,x=[d[key].to_numpy().reshape(-1,4) for key in ('HAA4_lo','HAA4_hi','HAA5')]
# Test every nonempty candidate set of co-winners against the four intervals.
sets=np.array(list(itertools.product([False,True],repeat=4))[1:])
top=np.where(sets,h[:,None,:],np.inf).min(2)
valid=(top>=l.max(1)[:,None]-eps)&np.all(sets|(l[:,None,:]<top[:,:,None]-eps),axis=2)
for k,row in enumerate(pd.read_csv(src/'strategies.csv').query("rule=='HAA5'").itertuples(),1):
 choices=sets[sets.sum(1)==k]
 score=x@choices.T
 probs=(score>=score.max(1)[:,None]-eps).astype(float)
 probs/=probs.sum(1)[:,None]
 misses=probs@((choices.astype(int)@sets.T)==0)
 assert np.isclose(np.where(valid,misses,2).min(1).mean()*100,row.min_miss)
 assert np.isclose(np.where(valid,misses,-1).max(1).mean()*100,row.max_miss)
print('All 15 possible winner sets independently verified for four selection sizes.')
r=pd.read_csv(io.BytesIO(read('results/replay.csv.gz')),compression='gzip',dtype={'id':str}).sort_values(['id','loc_r','loc'])
assert len(r)==12360
sites=r.drop_duplicates(['id','loc']).sort_values(['id','loc'])
low=sites.y.to_numpy().reshape(-1,4);high=low+sites.ydl.to_numpy().reshape(-1,4)
idx=np.where(~np.eye(4,dtype=bool))[1].reshape(4,3)
assert np.array_equal(sites['loc'].to_numpy().reshape(-1,4)[:,idx],r['loc'].to_numpy().reshape(-1,4,3))
assert np.array_equal(sites['loc'].to_numpy().reshape(-1,4),r.loc_r.to_numpy().reshape(-1,4,3)[:,:,0])
def prob(x):
 p=x>=x.max(2,keepdims=True)-eps
 return p/p.sum(2,keepdims=True)
joint,history=[prob(r['y_'+s].to_numpy().reshape(-1,4,3)) for s in ['treeAX','treeH']]
scores=[]
for order in itertools.product(range(4),repeat=4):
 if set(order)!=set(range(max(order)+1)):continue
 rank=np.array(order)
 lo=np.stack([low[:,rank==j].max(1) for j in sorted(set(order))],axis=1)
 hi=np.stack([high[:,rank==j].min(1) for j in sorted(set(order))],axis=1)
 ok=(lo<=hi+eps).all(1)&(np.maximum.accumulate(lo,axis=1)[:,:-1]<hi[:,1:]-eps).all(1)
 winner=rank[idx]==rank[idx].max(1,keepdims=True)
 a=np.stack([(v*winner).sum(2) for v in [joint,history,joint-history]],axis=-1)
 a[~ok]=np.nan
 scores.append(a)
assert len(scores)==75
s=np.array(scores)
rows=[]
for name,fn in [('lower',np.nanmin),('upper',np.nanmax)]:
 sep=fn(s,axis=0).mean(1);coupled=fn(s.mean(2),axis=0)
 assert np.isfinite(coupled).all()
 for i,metric in enumerate(['joint','history','gain']):
  rows.append([metric,name,100*sep[:,i].mean(),100*coupled[:,i].mean(),(abs(coupled[:,i]-sep[:,i])>eps).sum()])
pd.DataFrame(rows,columns=['metric','bound','separate','coupled','systems_tightened']).to_csv(src/'coupling.csv',index=False)
