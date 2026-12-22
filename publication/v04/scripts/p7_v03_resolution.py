"""Conditional minimum shift on the FIRST 48 h only, fixed references and known hypothetical noise."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2,ncx2
from p7_v03_controls import O,source
def main():
    p=source('GSE243039_normalized_all_counts.csv.gz','d3a4d90320341b5a2373df7ec445ebc458d7f99e8d8a38d4e7538c5dfda1ffd2')
    df=pd.read_csv(p,index_col=0)
    ds=sorted(pd.read_csv(O/'GSE243039_map.csv').donor.unique())
    f=np.log2(1+df[[d+'_'+str(i) for d in ds for i in [0,2,4,6,8]]].to_numpy(float)).reshape(-1,8,5)
    keep=np.ptp(f,axis=2).min(1)>=.5
    assert keep.sum()==9313
    x=f[keep].reshape(-1,5)
    z=x-x.mean(1,keepdims=True)
    def normres(y):
        y=y-y.mean(1,keepdims=True)
        e=y-z*((z*y).sum(1)/(z*z).sum(1))[:,None]
        return np.sqrt((e*e).mean(1))/np.ptp(x,axis=1)
    q=x[:,[0,0,1,2,3]]
    d=normres(q)
    for t in [1,3,6,12,24,36]:
        assert np.max(abs(normres(x+(q-x)*t/48)-t/48*d))<1e-12
    cutoff=chi2.ppf(.95,3)
    lam=brentq(lambda l:ncx2.sf(cutoff,3,l)-.8,0,100)
    tab=pd.DataFrame(dict(row_1based=np.repeat(np.flatnonzero(keep)+1,8),feature=np.repeat(df.index[keep],8),donor=np.tile(ds,keep.sum()),D48=d))
    out=[]
    for s in [.05,.15,.30]:
        r=np.divide(48*s*np.sqrt(lam/5),d,out=np.full_like(d,np.inf),where=d>0)
        tab['hours_sd_'+str(s)]=np.where(r<=48,r,np.nan)
        for name,mask in [('all',np.ones(len(d),bool))]+[(a,(tab.donor==a).values) for a in ds]:
            out.append(dict(series=name,nu=s,n=mask.sum(),lambda80=lam,**{'by_'+str(t):int((r[mask]<=t).sum()) for t in [3,6,12,24,36,48]}))
    tab.to_csv(O/'GSE243039_first_gap.csv.gz',index=False)
    out=pd.DataFrame(out)
    out.to_csv(O/'GSE243039_first_gap_summary.csv',index=False)
    print(out.query("series=='all'"))
if __name__=='__main__':main()
