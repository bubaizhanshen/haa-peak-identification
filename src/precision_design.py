"""Conditional limit design on the actual UCMR 4 monitoring panel."""
from retest import *
import itertools
d=raw[raw.system.isin(strict)].sort_values(['system','date','loc'])
acids=['BCAA','BDCAA','DBCAA','TBAA']
L=d.HAA4_lo.to_numpy().reshape(-1,4)
W=np.stack([(d[c+'_hi']-d[c+'_lo']).to_numpy().reshape(-1,4) for c in acids],axis=2)
U=L+W.sum(2)
assert np.allclose(U,d.HAA4_hi.values.reshape(-1,4))
base=possible(L,U)
assert (base.sum(1)==1).sum()==530
out=[]
# If a more sensitive measurement again returns a nondetect, drop the upper
# endpoint on that component only. No values below the old limits are imputed.
for k in range(1,5):
 for idx in itertools.combinations(range(4),k):
  B=W[:,:,idx]
  for cap in [2,1,.5,.3,.2,.1,.05,0]:
   reduction=(B-cap).clip(min=0)
   V=U-reduction.sum(-1)
   after=possible(L,V).sum(1)==1
   now=after&(base.sum(1)>1)
   assert (possible(L,V)<=base).all()
   # Minimum count when all results remain ND: only competitors need assays,
   # largest reductions first. The winner at the highest lower endpoint cannot change.
   req=(base&now[:,None]&(L<L.max(1)[:,None]-eps))
   chosen=np.zeros_like(W,dtype=bool);u=U.copy()
   for col in np.argsort(-(W-cap).clip(min=0)*np.isin(np.arange(4),idx),axis=2,kind='stable').transpose(2,0,1):
    use=req&(u>=L.max(1)[:,None]-eps)
    i,j=np.where(use);p=col[i,j]
    chosen[i,j,p]=True
    u[i,j]-=W[i,j,p]-cap
   assert (possible(L,u).sum(1)==1).sum()==after.sum()
   out.append(['+'.join(acids[j] for j in idx),cap,after.sum(),now.sum(),req.sum(),chosen.sum(),*chosen.sum((0,1))])
pd.DataFrame(out,columns=['acids','cap','resolved','added','sites','determinations',*acids]).to_csv(src/'continued_nd.csv',index=False)
# Decision changes under the shared-ranking restriction.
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
a,b=[fn(s[:,:,:,2],axis=0).mean(1) for fn in (np.nanmin,np.nanmax)]
c,d1=[fn(s[:,:,:,2].mean(2),axis=0) for fn in (np.nanmin,np.nanmax)]
assert np.all(c>=a-eps) and np.all(d1<=b+eps)
pd.DataFrame([[(b-a).mean()*100,(d1-c).mean()*100,(1-(d1-c).mean()/(b-a).mean())*100,(b-a>d1-c+eps).sum(),((c>eps)&(a<=eps)).sum(),((d1< -eps)&(b>=-eps)).sum()]],columns=['before','after','relative_pct','narrower','new_positive','new_negative']).to_csv(src/'decision_gain.csv',index=False)
