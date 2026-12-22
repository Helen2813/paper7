"""Independent closed-form 24 h check, and a necessary condition for small S."""
import numpy as np
import pandas as pd
from p7_v03_bounds import data,OUT
def residual(x,y):
    x=x-x.mean(1,keepdims=True)
    y=y-y.mean(1,keepdims=True)
    ss=np.sum(x*x,1)
    coef=np.divide(np.sum(x*y,1),ss,out=np.zeros(len(y)),where=ss>0)
    return y-x*coef[:,None]
def main():
    r=pd.read_csv(OUT/'record_bounds.csv.gz').query('tau==24')
    out=[];dataout=[]
    for c,x in data():
        m=np.ptp(x,1)>=.5
        x=x[m]
        a=r.query('culture==@c')
        assert np.array_equal(np.flatnonzero(m)+1,a.source_row)
        x=(x-x.min(1)[:,None])/np.ptp(x,1)[:,None]
        g0=x[:,[0]*7+[4,6,8]]
        g1=x[:,[0]*7+[4,6,9]]
        u=residual(x,g0)
        w=residual(x,g1)-u
        ss=(w*w).sum(1)
        t=np.divide(-(w*u).sum(1),ss,out=np.zeros(len(ss)),where=ss>0).clip(0,1)
        rms=lambda v:np.sqrt(np.mean(v*v,axis=1))
        mn=rms(u+t[:,None]*w)
        mx=np.maximum(rms(u),rms(u+w))
        mid=rms(u+.5*w)
        err=np.max(np.abs(np.stack([mn,mid,mx],1)-a[['signed_min','signed_linear','signed_max']].values))
        assert err<1e-12
        # Regress f on pinned g with the last value entirely unrestricted in the fitted f.
        # Exact equality of constant pinned values is tested before centering.
        h=g0[:,:9].copy()
        flat=np.ptp(h,axis=1)==0
        h[flat]=0
        lb=np.sqrt(np.sum(residual(h,x[:,:9])**2,1)/np.sum((x-x.mean(1,keepdims=True))**2,1))
        prefix=np.sqrt(np.sum((x[:,:7]-x[:,:7].mean(1,keepdims=True))**2,1)/np.sum((x-x.mean(1,keepdims=True))**2,1))
        assert np.all(lb>=prefix-1e-10)
        alwaysflat=flat&(np.ptp(g0,1)==0)&(np.ptp(g1,1)==0)
        for g in [g0,g1,(g0+g1)/2]:
            j=np.ptp(g,1)>0
            s=rms(residual(g[j],x[j]))/x[j].std(1)
            assert (s>=lb[j]-1e-10).all()
        dataout.append(pd.DataFrame(dict(culture=c,source_row=a.source_row,lower_bound_S=lb)))
        for key,b in [('all',mn>=0),('always',mx<.05),('linear',mid<.05),('some',mn<.05),('switch',(mn<.05)&(mx>=.05))]:
            out.append(dict(culture=c,category=key,n=b.sum(),prefix_blocked=(b&(prefix>=.2)).sum(),pinned_blocked=(b&(lb>=.2)).sum(),alwaysflat=(b&alwaysflat).sum(),blocked_nonflat=(b&~alwaysflat&(lb>=.2)).sum(),max_err=err))
    d=pd.DataFrame(out)
    print(d.groupby('category').sum(numeric_only=True))
    d.to_csv(OUT/'pinned_shape_check.csv',index=False)
    pd.concat(dataout).to_csv(OUT/'pinned_shape_records.csv.gz',index=False)
if __name__=='__main__':main()
