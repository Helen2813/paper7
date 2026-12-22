"""Post hoc numerical checks for the 24-hour comparison. Run with Python and no arguments."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,platform
if not __debug__: raise RuntimeError("Please enable assertions")
P=Path(__file__).resolve().parents[1]
src=next((P/'data').glob('GSE246591*.gz'))
assert hashlib.sha256(src.read_bytes()).hexdigest()=='1d340b52b0eac564f73fe892ab28560748a122a7d3d51e21aa3c13e8a667cb08'
O=P/'results'/'v04'
O.mkdir(exist_ok=True,parents=True)
raw=pd.read_csv(src,index_col=0,sep='\t')
t=[0,3,6,9,12,18,24,36,48,96]
def center(x):
 return x-x.mean(axis=1,keepdims=True)
def sq(x):
 return (x*x).sum(1)
def lower(x,y,ids):
 # Reverse regression with missing coordinates left unconstrained.
 xx=center(x[:,ids]); yy=center(y[:,ids])
 yy[np.ptp(y[:,ids],axis=1)==0]=0
 beta=np.divide((xx*yy).sum(1),sq(yy),out=np.zeros(len(x)),where=sq(yy)>0)
 return np.sqrt(sq(xx-beta[:,None]*yy)/sq(center(x)))
def joint(x):
 # First nine fixed. Last queried value g_10 is between f_9 and f_10.
 # Center and rescale f first. Solve both strict quadratic inequalities exactly up to floating point.
 x=(x-x[0])/np.ptp(x)
 y=x[[0]*7+[4,6,8]]
 y-=y.mean()
 dy=np.eye(10)[-1] * (x[-1]-x[-2]);dy-=dy.mean()
 f=x-x.mean()
 def res(g):return g-f*(g@f)/(f@f)
 p,q=res(y),res(dy)
 def poly(p,q):return np.array([q@q,2*p@q,p@p])
 e=poly(p,q); v=poly(y,dy)
 points=[0.,1.]
 for pol in [e-[0,0,.025],e-.04*v,[dy@f,y@f],[dy@f,y@f-f@f]]:
  points.extend([r.real for r in np.roots(pol) if abs(r.imag)<1e-10 and 0<r.real<1])
 a=np.unique(points)
 both=False;pos=False;neg=False;atten=False
 for u in np.r_[a,(a[1:]+a[:-1])/2]:
  h=y+u*dy
  if h@h<1e-20:continue
  rss=res(h)@res(h)
  if rss<.025-1e-13 and rss<.04*(h@h)-1e-13:
   both=True
   if 0<f@h<f@f:atten=True
   if f@h>0:pos=True
   else:neg=True
 return both,pos,neg,atten
out=[]
for c in ('S169','S170','S506','S508'):
 a=raw[[c+'_'+str(i) for i in t]].to_numpy(float)
 cp=1e6*a/a.sum(0)
 f=np.log2(1+cp)
 keep=np.ptp(f,axis=1)>=.5
 x=f[keep]
 g=x[:,[0]*7+[4,6,8]]; h=x[:,[0]*7+[4,6,9]]
 a0=center(x); z=center(g); w=center(h)-z
 u=z-a0*((a0*z).sum(1)/sq(a0))[:,None]
 v=w-a0*((a0*w).sum(1)/sq(a0))[:,None]
 opt=np.clip(np.divide(-(u*v).sum(1),sq(v),out=np.zeros(len(x)),where=sq(v)>0),0,1)
 def d(r):return np.sqrt(sq(r)/10)/np.ptp(x,axis=1)
 tab=pd.DataFrame(dict(culture=c,source_row=np.where(keep)[0]+1,feature=raw.index[keep],CPM=((cp[keep]>=1).sum(1)>=3),minD=d(u+opt[:,None]*v),midD=d(u+.5*v),maxD=np.maximum(d(u),d(u+v)),flat=(np.ptp(x[:,[0,4,6,8,9]],axis=1)==0),L=lower(x,g,slice(0,9)),only_measured=lower(x,g,slice(6,9)),early=lower(x,g,slice(0,7)),peakCPM=cp[keep].max(1)))
 tab['span']=np.ptp(x,1)
 tab['midS']=np.divide(np.sqrt(sq(u+.5*v)),np.sqrt(sq(z+.5*w)),out=np.full(len(x),np.nan),where=np.ptp((g+h)/2,1)>0)
 for key in ['joint','positive','negative','atten']: tab[key]=False
 for i in np.flatnonzero((tab.minD<.05)&~tab.flat):
  tab.loc[i,['joint','positive','negative','atten']]=joint(x[i])
 # Independent dense grid check on the survivors of the necessary condition.
 for i in np.flatnonzero((tab.minD<.05)&~tab.flat&(tab.L<.2)):
  B=x[i]
  y=np.tile(g[i],(4097,1));y[:,-1]=np.linspace(g[i,-1],h[i,-1],4097)
  coef=np.linalg.lstsq(np.column_stack([np.ones(10),B]),y.T,rcond=None)[0]
  err=np.linalg.norm(y-(coef[0,:,None]+coef[1,:,None]*B),axis=1)
  ok=(err<.05*np.sqrt(10)*np.ptp(B))&(err<.2*np.linalg.norm(center(y),axis=1))&(np.ptp(y,1)>1e-10)
  assert ok.any()==tab.loc[i,'joint'],(c,i)
  assert (ok&(coef[1]>0)&(coef[1]<1)).any()==tab.loc[i,'atten'],(c,i)
 out.append(tab)
r=pd.concat(out,ignore_index=True)
check=pd.read_csv(P/'results/v03/record_bounds.csv.gz').query('tau==24').merge(r,on=['source_row','culture'],validate='one_to_one')
assert len(r)==len(check)==56988
for k,j in [('minD','min'),('midD','linear'),('maxD','max')]:
 assert np.max(abs(check[k]-check['signed_'+j]))<1e-10
assert not ((r.L>=.2)&r.joint).any()
s=[]
for name,mask in [('full',r.span>0),('CPM',r.CPM),('low',~r.CPM)]+[(c,r.culture==c) for c in r.culture.unique()]:
 b=r[mask]
 for d0 in [.025,.05,.1]:
  z=b[(b.minD<d0)&~b.flat]
  for st in [.1,.2,.3,.4,.5]:
   s.append(dict(panel=name,d=d0,shape=st,n=len(b),always=sum(b.maxD<d0),linear=sum(b.midD<d0),possible=sum(b.minD<d0),nonflat_possible=len(z),blocked=sum(z.L>=st),blocked_pct=100*(z.L>=st).mean(),early_only=sum(z.early>=st),measured_only=sum(z.only_measured>=st),all_blocked=sum((b.L>=st)&~b.flat),all_nonflat=sum(~b.flat)))
df=pd.DataFrame(s)
df.to_csv(O/'sensitivity.csv',index=False)
print(df.query('panel=="full" and d==.05 or shape==.2 and (panel=="full" or d==.05)').round(2).to_string(index=False))
print(r.groupby('CPM')[['joint','positive','negative','atten']].sum())
print(r[['joint','positive','negative','atten']].sum())
r.query('minD<.05').to_csv(O/'possible.csv',index=False)
z=r[r.feature.isin(['ENSG00000172179','ENSG00000146678'])]
print(z.round(4).to_string(index=False))
z.to_csv(O/'examples.csv',index=False)
assert len(z)==8 and (z.L>=.20).all()
assert (z.loc[z.minD<.05,'culture'].to_list()==['S170','S508'])
assert r.joint.sum()==91 and (r.joint==r.atten).all() and (r.joint&r.CPM).sum()==30
assert len(r.loc[r.joint,'source_row'].unique())==82
counts=[]
for c,x in list(r.groupby('culture'))+[('All',r),('CPM',r[r.CPM])]:
 y=x[(x.minD<.05)&~x.flat]
 counts.append(dict(group=c,eligible=len(x),any_D=(x.minD<.05).sum(),variable=len(y),excluded=(y.L>=.2).sum(),early=(y.early>=.2).sum(),measured=(y.only_measured>=.2).sum(),remaining=(y.L<.2).sum(),both=y.joint.sum(),both_atten=y.atten.sum(),both_CPM=(y.CPM&y.joint).sum(),distinct_source_rows=y[y.joint].source_row.nunique()))
by=pd.DataFrame(counts)
by.to_csv(O/'joint_summary.csv',index=False)
print(by.to_string(index=False))
assert by.iloc[-2][['eligible','any_D','variable','excluded','early','measured','remaining','both','both_CPM']].to_list()==[56988,2315,2314,2177,2030,583,137,91,30]
assert by.iloc[-1].excluded==1644
p=pd.read_csv(P/'results/v03_checks/GSE243039_permutations.csv').query('lag==48 and gate==.5 and stat=="preference"')
obs=p.loc[p.treated_as_control=='N02 N04 N06 N07','delta'].item()
assert len(p)==70 and (p.delta>=obs-1e-12).sum()==7 and (abs(p.delta)>=abs(obs)-1e-12).sum()==16
r.to_csv(O/'all_24h.csv.gz',index=False)
(O/'checks.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,n_records=len(r),paired_grid_points=4097,root_check_mismatches=0,donor_upper=7,donor_absolute=16,n_allocations=70,max_error=max(float(np.max(abs(check[k]-check['signed_'+j]))) for k,j in [('minD','min'),('midD','linear'),('maxD','max')])),indent=2))
print(O)
