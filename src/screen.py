"""Direct four-site screening, with uniform selection at the HAA5 cutoff."""
from pathlib import Path
import pandas as pd,numpy as np,io,itertools
import sys
src=Path(sys.argv[1])
def read(k):
 return (src/Path(k).name).read_bytes()
m=pd.read_csv(io.BytesIO(read('results/meta.csv')),dtype={'id':str})
d=pd.read_parquet(io.BytesIO(read('inputs/origin/reporting_limits/results/compound_matched.parquet')))
core=m.id[m.strict]
f=d[d.system.isin(core)].sort_values(['system','CollectionDate','FacilityID','site'])
assert len(f)==16480 and f.groupby(['system','CollectionDate']).size().eq(4).all()
def arr(k):return f[k].to_numpy().reshape(-1,4)
x=arr('HAA5');y=arr('HAA4_lo');h=arr('HAA4_hi')
eps=1e-9
rng=np.random.default_rng(882)
boot=rng.multinomial(1030,np.full(1030,1/1030),size=2000)/1030
def stat(v):
 v=v.reshape(-1,4).mean(1)
 return [v.mean(),*np.quantile(boot@v,[.025,.975])]
strategies=[];thresholds=[]
peak=y.max(1);possible=h>=peak[:,None]-eps
resolved=possible.sum(1)==1
assert resolved.sum()==530
for k in range(1,5):
 inds=np.array(list(itertools.combinations(range(4),k)))
 keep=np.eye(4,dtype=bool)[inds].any(1)
 xa=x[:,inds].min(2)
 legal=xa>=np.sort(x,axis=1)[:,-k,None]-eps
 # All and only optimal subsets must include every site above the cutoff.
 legal &= (x[:,inds].sum(2)>=np.sort(x,axis=1)[:,-k:].sum(1)[:,None]-eps)
 w=legal/legal.sum(1,keepdims=True)
 if k==1:weights=w
 gap=peak[:,None]-y[:,inds].max(2)
 best_hit=(w*possible[:,inds].any(2)).sum(1)
 # A singleton maximizer is attainable if its upper endpoint exceeds
 # all other lower endpoints. Otherwise tied forced winners are unavoidable.
 singleton=np.stack([h[:,j]>np.delete(y,j,axis=1).max(1)+eps for j in range(4)],1)
 inc=w@keep
 forced=(w*(y[:,inds].max(2)>=peak[:,None]-eps)).sum(1)
 worst_hit=np.minimum(forced,np.where(singleton,inc,2).min(1))
 assert np.all(worst_hit<=forced+eps) and np.all(best_hit>=forced-eps)
 for rule,pr in [('HAA5',w),('random',np.full_like(w,1/len(inds)))]:
  hit=(pr*(gap<eps)).sum(1)*100
  loss=(pr*gap).sum(1)
  strategies.append([k,rule,*stat(hit),*stat(loss),hit[resolved].mean(),loss[resolved].mean(),*( [100*(1-best_hit.mean()),100*(1-worst_hit.mean())] if rule=='HAA5' else [np.nan]*2)])
  for metric,levels in [('absolute',[.5,1,2,5]),('relative',[.1,.2,.5])]:
   mask=peak>eps if metric=='relative' else np.ones(len(y),bool)
   for level in levels:
    exceed=gap>(level*peak[:,None] if metric=='relative' else level)+eps
    thresholds.append([k,rule,metric,level,mask.sum(),100*(pr*exceed).sum(1)[mask].mean()])
def save(rows,cols,name):
 pd.DataFrame(rows,columns=cols.split()).to_csv(src/(name+'.csv'),index=False,float_format='%.8f')
save(strategies,'k rule hit lo hi gap gaplo gaphi resolved_hit resolved_gap min_miss max_miss','strategies')
save(thresholds,'k rule metric level n exceed','thresholds')
def center(t):return t-t.mean(-1,keepdims=True)
X=x.reshape(-1,4,4);Y=y.reshape(-1,4,4)
cors=[]
for label,l,r in [('pooled',X,Y),('systems',X.mean((1,2)),Y.mean((1,2))),('sites',center(X),center(Y)),('visits',center(X.swapaxes(1,2)),center(Y.swapaxes(1,2)))]:
 def avg(v):return v.reshape(1030,-1).mean(1)
 L,R,LL,RR,LR=(boot@avg(v) for v in [l,r,l*l,r*r,l*r])
 cc=(LR-L*R)/np.sqrt((LL-L**2)*(RR-R**2))
 cors.append([label,np.corrcoef(l.ravel(),r.ravel())[0,1],*np.quantile(cc,[.025,.975])])
save(cors,'scale r lo hi','scale_corr')
t=d.copy()
def cat(x):
 v=x.fillna('Missing').unique()
 return v[0] if len(v)==1 else 'Mixed'
t['det']=100*t.TBAA_lo.gt(0)
g=t.groupby('system')
features=g[['HAA5','HAA4_lo','det']].mean()
for key in ['Size','FacilityWaterType','Region','disinfectant']:
 features[key]=g[key].agg(cat)
features['panel']=np.where(features.index.isin(core),'Included','Excluded')
rep=[]
for key in ['Size','FacilityWaterType','Region','disinfectant']:
 for catname,q in features.groupby(key):
  rep.append([key,catname,*[(q.panel==p).sum() for p in ['Included','Excluded']]])
for key in ['HAA5','HAA4_lo','det']:
 for q in [.25,.5,.75]:
  rep.append([key,str(q),*[features[features.panel==p][key].quantile(q) for p in ['Included','Excluded']]])
save(rep,'factor level included excluded','representation')
df=f.iloc[::4].reset_index(drop=True).copy()
df['hit']=100*(weights*(y>=peak[:,None]-eps)).sum(1)
df['loss']=peak-(weights*y).sum(1)
df['resolved']=resolved*100
df['gradient']=np.ptp(y,axis=1)
df['fraction']=np.divide(y.sum(1),(x+y).sum(1),out=np.full(len(y),np.nan),where=(x+y).sum(1)>0)
df['season']=np.array(['DJF','MAM','JJA','SON'])[(df.month//3)%4]
df['tbaa']=pd.cut(df.system.map(features.det),[-1,0,49.999,100],labels=['None','Below 50%','At least 50%'])
df['water']=df.system.map(features.FacilityWaterType)
df['dis']=df.system.map(features.disinfectant)
df['mean4']=df.system.map(features.HAA4_lo)
strata=[]
for field in ['Br_lo','TOC_lo','season','water','dis','mean4','fraction','gradient','tbaa']:
 vals=df[field]
 if field in ['Br_lo','TOC_lo','mean4','fraction','gradient']:
  if field in ['Br_lo','TOC_lo']:
   assert all(f.groupby(['system','CollectionDate'])[field].nunique(dropna=False)<=1)
  labels=pd.qcut(vals,4,labels=False,duplicates='drop')
 else:labels=vals
 for label,q in df.groupby(labels,observed=True,dropna=False):
  strata.append([field,label,q.system.nunique(),len(q),q[field].min() if field not in ['season','water','dis','tbaa'] else '',q[field].max() if field not in ['season','water','dis','tbaa'] else '',q.hit.mean(),q.loss.mean(),q.resolved.mean()])
save(strata,'factor level systems dates low high hit gap resolved','strata')
# Paired whole-system resampling for contrasts between strata.
contrasts=[]
for field,top,bottom in [('Br_lo',3,0),('TOC_lo',3,0),('gradient',3,0),('mean4',3,0),('season','JJA','DJF'),('dis','CL2','CLM')]:
 tags=pd.qcut(df[field],4,labels=False) if top==3 else df[field]
 for metric in ['hit','loss','fraction','resolved']:
  def estimate(label):
   ok=((tags==label)&df[metric].notna()).to_numpy()
   sums=(np.where(ok,df[metric],0)).reshape(-1,4).sum(1)
   counts=ok.reshape(-1,4).sum(1)
   return np.r_[sums.sum()/counts.sum(),(boot@sums)/(boot@counts)]
  diff=estimate(top)-estimate(bottom)
  contrasts.append([field,top,bottom,metric,diff[0],*np.quantile(diff[1:],[.025,.975])])
save(contrasts,'field top bottom metric difference lo hi','stratum_contrasts')
# Extension: score all same-day four-site visits outside the balanced panel.
q=t[~t.system.isin(core)&t.same_group_totals].copy()
q['loc']=list(zip(q.FacilityID,q.site))
g=q.groupby(['system','CollectionDate'])
q=q[(g['loc'].transform('nunique')==4)&(g['loc'].transform('size')==4)&(g.MethodID.transform('nunique')==1)].copy()
g=q.groupby(['system','CollectionDate'])
q['sel']=q.HAA5>=g.HAA5.transform('max')-eps
q['gap']=g.HAA4_lo.transform('max')-q.HAA4_lo
q['hit']=100*(q.gap<eps)
q=q[q.sel].groupby(['system','CollectionDate'])[['hit','gap']].mean().reset_index()
q['source']=q.system.map(features.FacilityWaterType)
rows=[]
for tag,group in [('all',q),*q.groupby('source')]:
 score=group.groupby('system')[['hit','gap']].mean()
 rows.append([tag,len(score),len(group),*score.mean()])
save(rows,'source systems dates hit gap','four_extra')
