"""Replay archived assays. A lower-limit assay may itself return an interval."""
from pathlib import Path
import io,zipfile,itertools
import numpy as np,pandas as pd
import sys
src=Path(sys.argv[1])
def read(k):return (src/Path(k).name).read_bytes()
def pq(k):return pd.read_parquet(io.BytesIO(read('inputs/'+k+'.parquet')))
eps=1e-9
raw=pq('origin/reporting_limits/results/compound_matched')
m=pd.read_csv(io.BytesIO(read('results/meta.csv')),dtype={'id':str})
strict=set(m.id[m.strict])
raw['loc']=raw.FacilityID+'|'+raw.site
raw['date']=pd.to_datetime(raw.CollectionDate,format='%m/%d/%Y')
def quartet(frame,cols):
 d=frame.copy();keys=['system','date']
 d['eligible']=d[cols].gt(0).all(axis=1)&d.ok
 assert d[cols].notna().all().all()
 g=d.groupby(keys)
 d=d[(g['loc'].transform('size')==4)&(g['loc'].transform('nunique')==4)&g.eligible.transform('all')]
 return d.sort_values(keys+['loc'])
def panel(t,cols):
 a=quartet(t,cols)
 return (a.system.values[::4],a[cols[:-1]].sum(1).values.reshape(-1,4),a[cols[-1]].values.reshape(-1,4))
def possible(l,h):return h>=l.max(-1,keepdims=True)-eps
def solve(l,h,L,H,mask,priority=None):
 # Each state is a subset already remeasured. Evaluate all possible orders.
 n,k=l.shape
 assert np.all(l<=L+eps) and np.all(H<=h+eps) and np.all(L<=H+eps)
 target=possible(L,H)
 resolved=target.sum(1)==1
 pairs={};rounds={}
 states={};oracle=np.full(n,k);init=possible(l,h)
 for idx in reversed(range(1<<k)):
  used=np.array([(idx>>i)&1 for i in range(k)],bool)
  lo=np.where(used,L,l);hi=np.where(used,H,h)
  cand=possible(lo,hi)
  assert (cand|~target).all()
  oracle=np.minimum(oracle,np.where(cand.sum(1)==1,used.sum(),k))
  avail=cand&mask&~used&(cand.sum(1)>1)[:,None]
  stop=~avail.any(1)
  assert (cand[stop]==target[stop]).all()
  # Two-at-a-time descending schedule. Within equal scores, average all legal pairs.
  cnt=avail.sum(1);den=np.zeros(n);cost=np.zeros(n);stages=np.zeros(n)
  for j,q in itertools.combinations([a for a in range(k) if not used[a]],2):
   others=avail.copy();others[:,[j,q]]=False
   legal=avail[:,j]&avail[:,q]&(np.minimum(hi[:,j],hi[:,q])+eps>=np.where(others,hi,-np.inf).max(1))
   nxt=idx|(1<<j)|(1<<q)
   den+=legal;cost+=legal*(2+pairs[nxt]);stages+=legal*(1+rounds[nxt])
  assert np.array_equal(den>0,cnt>=2)
  pairs[idx]=np.where(cnt<2,cnt,cost/np.maximum(1,den))
  rounds[idx]=np.where(cnt<2,cnt,stages/np.maximum(1,den))
  vals=[]
  for j in range(k):
   vals.append(states[idx|(1<<j)] if not used[j] else np.zeros((n,4)))
  vals=1+np.stack(vals,axis=1)
  mat=[]
  for z,score in enumerate([hi,np.zeros_like(hi),-hi,priority if priority is not None else hi]):
   best=np.where(avail,score,-np.inf).max(1)
   take=avail&(score>=best[:,None]-eps)
   mat.append((vals[:,:,z]*take).sum(1)/np.maximum(1,take.sum(1)))
  states[idx]=np.stack(mat,axis=1)
 batch=(init&mask).sum(1)*(init.sum(1)>1)
 order=states[0]
 assert (order<=batch[:,None]+eps).all() and (order[resolved]>=oracle[resolved,None]-eps).all()
 # Verify the hindsight minimum independently. Every competing site whose
 # original upper bound reaches the winning final lower bound must change.
 w=L.argmax(1);row=np.arange(n)
 others=np.arange(k)!=w[:,None]
 req=(h>=L.max(1)[:,None]-eps)&others
 winner_needed=l[row,w]<=np.where(others,np.where(req,H,h),-np.inf).max(1)+eps
 opt=req.sum(1)+winner_needed
 assert (opt[resolved]==oracle[resolved]).all()
 assert (order[resolved,0]<=oracle[resolved]+1+eps).all()
 return pd.DataFrame(dict(pair=pairs[0],rounds=rounds[0],initial=init.sum(1)==1,final=resolved,hidden=mask.sum(1),batch=batch,upper=order[:,0],random=order[:,1],reverse=order[:,2],proxy=order[:,3] if priority is not None else np.nan,oracle=np.where(resolved,oracle,np.nan)))
summary=[];profiles=[];design=[];folds={};grouped=[]
def retain(tag,level,ids,initial,final):
 g=pd.DataFrame(dict(id=ids,before=initial.astype(int),after=final.astype(int))).groupby('id').sum()
 folds.setdefault(tag,[]).append((level,g))
def validate(tag):
 fold=folds[tag]
 ids=fold[0][1].index
 rates=np.array([x.before.reindex(ids).values for _,x in fold])
 den=fold[0][1].after.reindex(ids).values
 for target in [.8,.9,.95,1.]:
  valid=rates.sum(1)[:,None]-rates>=(den.sum()-den)*target-1e-10
  assert valid.any(0).all() and (rates[1:]<=rates[:-1]).all()
  use=len(fold)-1-valid[::-1].argmax(0)
  obtained=rates[use,np.arange(len(ids))].sum()
  grouped.append([tag,target,len(ids),den.sum(),obtained,obtained/den.sum(),fold[min(use)][0],fold[max(use)][0]])

def evaluate(tag,level,a):
 a=a.reset_index(drop=True)
 n=len(a);init=int(a.initial.sum());fin=int(a.final.sum())
 ag=a.groupby('id')[['hidden','batch','upper','random','reverse','proxy']].sum()
 boot=np.random.default_rng(730).multinomial(len(ag),np.full(len(ag),1/len(ag)),2000)
 b=boot@ag.fillna(0).values
 def ci(v):return np.nanquantile(v,[.025,.975])
 def factor(x,y):return np.divide(x,y,out=np.full(len(y),np.nan),where=y>0)
 q=a[a.final];p=a[~a.initial]
 assert (a.final|~a.initial).all()
 v={'panel':tag,'limit':level,'systems':len(ag),'dates':n,'before':init,'after':fin,'recovered':fin-init,'unresolved':n-fin}
 for j in ag:v[j]=a[j].sum(min_count=1)
 for j in ['hidden','batch','random','reverse','proxy']:
  if np.isfinite(v[j]) and v[j]>0:
   v[j+'_saving']=1-v['upper']/v[j]
   v[j+'_lo'],v[j+'_hi']=ci(1-factor(b[:,2],b[:,list(ag).index(j)]))
 v.update(pair=a.pair.sum(),rounds=a.rounds.sum(),batch_rounds=(a.batch>0).sum(),oracle=q.oracle.sum(),upper_resolved=q.upper.sum(),initial_hidden=p.hidden.sum(),unresolved_tests=a.loc[~a.final,'upper'].sum(),equal_system=a.groupby('id').upper.mean().mean())
 summary.append(v)
def us(tag,data,levels,focus,proxy=None):
 ids,o,x=data;v=o+x
 # Invert the full tested grid. Each target refers to the native, uniquely
 # resolved dates in this archive, never to sites outside this sample.
 for level in levels:
  mask=x<level
  l=np.where(mask,o,v);h=np.where(mask,o+level,v)
  before=possible(l,h);after=possible(v,v)
  assert (before|~after).all()
  retain(tag,level,ids,before.sum(1)==1,after.sum(1)==1)
  profiles.append([tag,level,len(x),mask.sum(),int((before.sum(1)==1).sum()),int((after.sum(1)==1).sum())])
  if level not in focus:continue
  a=solve(l,h,v,v,mask,proxy);a['id']=ids
  evaluate(tag,level,a)
  if tag=='HAA4':evaluate('HAA4_outside',level,a[~a.id.isin(strict)])
def run():
 cols=['BCAA_lo','BDCAA_lo','DBCAA_lo','TBAA_lo']
 d=raw.assign(ok=raw.same_group_totals)
 for k,levels,focus in [(4,[2,2.01,2.025,2.05,2.1,2.15,2.2,2.25,2.3,2.4,2.5,2.75,3,3.5,4,5,6,8,10],[2.5,3,4,6,8]),(3,[.3,.4,.5,.6,.75,1,1.25,1.5,2,3,4],[.5,1,2,4])]:
  a=quartet(d,cols[:k]);assert len(a)==4*(186 if k==4 else 3430)
  us('HAA'+str(k),panel(d,cols[:k]),levels,focus,a.HAA5.values.reshape(-1,4))
 for tag in sorted(set(z[0] for z in profiles)):
  validate(tag)
  g=[r for r in profiles if r[0]==tag]
  assert all(a[4]>=b[4] for a,b in zip(g,g[1:]))
  for frac in [.8,.9,.95,1.]:
   ok=[r for r in g if r[4]>=frac*r[5]]
   if ok:
    v=ok[-1];design.append([tag,frac,v[1],v[4],v[5]])
 pd.DataFrame(grouped,columns=["panel","target","systems","original","recovered","rate","min_limit","max_limit"]).to_csv(src/"heldout_limits.csv",index=False)
 pd.DataFrame(design,columns=['panel','fraction','largest_grid_limit','retained','original']).to_csv(src/'requirements.csv',index=False)
 pd.DataFrame(summary).to_csv(src/'retest.csv',index=False,float_format='%.8f')
 pd.DataFrame(profiles,columns=['panel','limit','dates','hidden','before','after']).to_csv(src/'precision.csv',index=False)
if __name__=='__main__':run()
