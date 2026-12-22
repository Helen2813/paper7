"""Exact per-profile extrema over bracketed completions, conditional on a flat history.
Usage: python scripts/p7_v03_bounds.py. No network or fitting across rows.
"""
from pathlib import Path
from hashlib import sha256
from itertools import product
import platform,json
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
import scipy
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'v03'
T=np.array([0,3,6,9,12,18,24,36,48,96])
SHA='1d340b52b0eac564f73fe892ab28560748a122a7d3d51e21aa3c13e8a667cb08'
def data():
    p=next((ROOT/'data').glob('GSE246591*txt.gz'))
    if sha256(p.read_bytes()).hexdigest()!=SHA: raise ValueError('Wrong input')
    counts=pd.read_csv(p,sep='\t',index_col=0)
    assert counts.shape==(60676,40) and not counts.columns.duplicated().any()
    for c in ['S169','S170','S506','S508']:
        raw=counts[[f'{c}_{t}' for t in T]].to_numpy(float)
        yield c,np.log2(1+raw/raw.sum(axis=0)*1e6)
def completion(F,t,lag):
    u=np.maximum(t-lag,0)
    j=np.searchsorted(t,u)
    k=np.where(t[j]==u,j,j-1)
    idx=np.flatnonzero(k!=j)
    assert len(set(j[idx]))==len(idx), 'several queries in one interval'
    L=F[:,k]; H=F[:,j]
    w=(u-t[k])/np.maximum(1,t[j]-t[k])
    return np.minimum(L,H),np.maximum(L,H),L+(H-L)*w,idx
def fits(x,y,constrained):
    # Row scaling to unit observed range makes both fits dimensionless.
    xc=x-x.mean(1,keepdims=True)
    yc=y-y.mean(1,keepdims=True)
    ss=(xc*xc).sum(1)
    beta=np.divide((xc*yc).sum(1),ss,where=ss>1e-26,out=np.zeros(len(ss)))
    if constrained: beta=beta.clip(0,1)
    intercept=y.mean(1)-beta*x.mean(1)
    return np.sum((yc-beta[:,None]*xc)**2,1),beta,intercept
def extrema(X,L,U,idx):
    n,m=X.shape
    best=np.full((2,n),np.inf)
    worst=np.zeros_like(best)
    for pattern in product((0,1,2),repeat=len(idx)):
        # 0/1 for pinned endpoints, 2 for an interior variable.
        sel=np.asarray(pattern)
        free=idx[sel==2]; high=idx[sel==1]
        fixed=np.ones(m,bool); fixed[free]=False
        Y=L.copy()
        Y[:,high]=U[:,high]
        xf=X[:,fixed]; yf=Y[:,fixed]
        for k in (0,1):
            val,b,a=fits(xf,yf,k)
            if len(free):
                fill=a[:,None]+b[:,None]*X[:,free]
                ok=((fill>=L[:,free]-1e-12)&(fill<=U[:,free]+1e-12)).all(1)
                val=np.where(ok,val,np.inf)
            else: worst[k]=np.maximum(worst[k],val)
            best[k]=np.minimum(best[k],val)
    return np.sqrt(best/m),np.sqrt(worst/m)
def independent_check(x,l,u,j,mn,mx):
    # Direct bounded least squares, then independent scalar refits at corners.
    free=j[u[j]>l[j]]
    base=l.copy(); base[free]=0
    M=np.column_stack((np.ones(len(x)),x,-np.eye(len(x))[:,free]))
    errs=[]
    for k in [0,1]:
        lb=np.r_[-np.inf,0 if k else -np.inf,l[free]]
        ub=np.r_[np.inf,1 if k else np.inf,u[free]]
        fit=lsq_linear(M,base,bounds=(lb,ub),method='bvls',tol=1e-13)
        assert fit.success
        d0=np.linalg.norm(fit.fun)/np.sqrt(len(x))
        v=[]
        for corner in product([0,1],repeat=len(free)):
            z=l.copy();z[free]=np.where(corner,u[free],l[free])
            b=np.linalg.lstsq(M[:,:2],z,rcond=None)[0][1]
            if k:b=np.clip(b,0,1)
            v.append(np.std(z-b*x))
        errs.extend([abs(d0-mn[k]),abs(max(v)-mx[k])])
    return max(errs)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows=[]; info=[]; checks=[]; masks=[]; records=[]
    rng=np.random.default_rng(764028)
    archived=pd.read_csv(ROOT/'evidence/panels_console.csv')
    for c,F in data():
        # Knot deletion: held out y never enters eligibility, denominator or bracket.
        for i in range(1,len(T)-1):
            mask=np.ptp(np.delete(F,i,axis=1),axis=1)>=.5
            lo=np.minimum(F[:,i-1],F[:,i+1])
            hi=np.maximum(F[:,i-1],F[:,i+1])
            miss=np.maximum.reduce([lo-F[:,i],F[:,i]-hi,np.zeros(len(F))])
            masks.append(dict(culture=c,masked_hour=T[i],start=T[i-1],end=T[i+1],eligible=int(mask.sum()),
                        outside=int((mask&(miss>1e-10)).sum()),outside_by_over_0p1=int((mask&(miss>.1)).sum())))
        mask=np.ptp(F,1)>=.5
        x=F[mask]
        tss=(x.max(1)-x.min(1))
        x=(x-x.min(1)[:,None])/tss[:,None]
        n,m=x.shape
        for lag in (3,6,12,24):
            L,U,Y,j=completion(x,T,lag)
            pinned=np.ones(m,bool); pinned[j]=False
            aligned=pinned&(T>=lag)
            lower,upper=extrema(x,L,U,j)
            assert np.all(lower[1]>=lower[0]-1e-10) and np.all(upper[1]>=upper[0]-1e-10)
            chk=rng.choice(n,size=12,replace=False)
            chk=np.unique(np.r_[chk,np.argsort(lower[0])[:3],np.argsort(abs(lower[0]-.05))[:3],np.argsort(abs(upper[0]-.05))[:3]])
            for ix in chk: checks.append(independent_check(x[ix],L[ix],U[ix],j,lower[:,ix],upper[:,ix]))
            rec=dict(culture=c,source_row=np.flatnonzero(mask)+1,tau=lag)
            for a,constraint in enumerate(['signed','bounded']):
                lin=np.sqrt(fits(x,Y,a)[0]/m)
                clamped=np.sqrt(fits(x[:,pinned],Y[:,pinned],a)[0]/m)
                # With unrestricted history and zero measured matches there are
                # no terms in the residual sum. Avoid fitting empty arrays.
                only=(np.sqrt(fits(x[:,aligned],Y[:,aligned],a)[0]/m)
                      if aligned.any() else np.zeros(n))
                if not a and c!='THESC':
                    old=archived.query('culture==@c and tau==@lag and panel=="A"').iloc[0]
                    assert n==old.n and abs(np.median(lin)-old.D)<5.001e-5 and (lin<.05).sum()==old.lowD
                lo,hi=lower[a],upper[a]
                assert np.all(np.isfinite(hi)) and np.all(only<=clamped+1e-9) and np.all(clamped<=lo+1e-9)
                assert np.all(lo<=lin+1e-9) and np.all(lin<=hi+1e-9)
                for s,v in zip(['free_history','clamped','min','linear','max'],[only,clamped,lo,lin,hi]):rec[constraint+'_'+s]=v
                for cut in [.025,.05,.1]:
                    assert min(np.min(abs(lo-cut)),np.min(abs(hi-cut)))>1e-10
                    rows.append(dict(culture=c,tau=lag,amplitude=constraint,cutoff=cut,n=n,measured_pairs=int(aligned.sum()),interior_queries=len(j),
                       possible_free_history=int((only<cut).sum()),possible_clamped=int((clamped<cut).sum()),
                       always_low=int((hi<cut).sum()),linear_low=int((lin<cut).sum()),possible_low=int((lo<cut).sum()),
                       sensitive=int(((lo<cut)&(hi>=cut)).sum()),never_low=int((lo>=cut).sum()),
                       median_lower=np.median(lo),median_upper=np.median(hi),median_width=np.median(hi-lo)))
            records.append(pd.DataFrame(rec))
            print(c,lag,n,'DONE',flush=True)
    assert max(checks)<1e-8
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'bounds_by_culture.csv',index=False)
    agg=out.groupby(['amplitude','tau','cutoff'])[['n','possible_free_history','possible_clamped','always_low','linear_low','possible_low','sensitive','never_low']].sum().reset_index()
    print(agg.query('cutoff==.05').to_string(index=False))
    agg.to_csv(OUT/'bounds_pooled.csv',index=False)
    pd.DataFrame(masks).to_csv(OUT/'masked_knots.csv',index=False)
    pd.concat(records).to_csv(OUT/'record_bounds.csv.gz',index=False,float_format='%.14g',compression={'method':'gzip','compresslevel':2,'mtime':0})
    report=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,seed=764028,source_sha256=SHA,second_solver_profiles=len(checks),max_abs_difference=float(max(checks)),V02_baseline_matched=None if c=='THESC' else True)
    (OUT/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':
    if not __debug__: raise RuntimeError("Run with checks enabled")
    main()
