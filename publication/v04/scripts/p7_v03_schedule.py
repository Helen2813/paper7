"""Common interpolation functions with a speed bound. Fixed paired deletion analysis."""
from itertools import combinations
import numpy as np
import pandas as pd
import p7_v03_bounds as b
from p7_v03_second_series import second
from pathlib import Path
T=b.T.copy()
O=b.OUT
def gridcounts(tau,t,F,mask,study,deleted):
    selected=F[mask]
    F=(selected-selected.min(1,keepdims=True))/np.ptp(selected,axis=1)[:,None]
    q=np.maximum(t-tau,0)
    right=t.searchsorted(q)
    left=np.where(t[right]==q,right,right-1)
    relative=(q-t[left])/np.maximum(1,t[right]-t[left])
    items=[]
    for k in (1,1.25,1.5,1.75,2):
        for way in (['early'] if k==1 else ['early','late']):
            weight=np.minimum(1,k*relative) if way=='early' else np.maximum(0,1-k*(1-relative))
            y=F[:,left]+weight*(F[:,right]-F[:,left])
            D=np.sqrt(b.fits(F,y,False)[0]/len(t))
            if way=='early' and tau<=np.diff(t).min()*(1-1/k):
                assert np.max(abs(y-F))<1e-12
            items.append(dict(source=study,deleted=deleted,smallest_gap=int(np.min(np.diff(t))),lag=tau,k=k,rule=way,n=len(D),
                           low_D=int((D<.05).sum()),pct=100*(D<.05).mean(),median_D=np.median(D),identical=int((np.max(abs(F-y),axis=1)<1e-12).sum())))
    return items
def run():
    out=[]; original=[]
    combos=list(combinations(range(1,len(T)-1),2))
    for c,F in b.data():
        base=np.ptp(F,axis=1)>=.5
        common=base.copy()
        for drop in combos:
            common &= np.ptp(np.delete(F,drop,axis=1),axis=1)>=.5
        for lag in (3,6,12,24):
            original+=gridcounts(lag,T,F,base,c,'none')
        out+=gridcounts(3,T,F,common,c,'none')
        for drop in combos:
            out+=gridcounts(3,np.delete(T,drop),np.delete(F,drop,axis=1),common,c,'+'.join(map(str,T[list(drop)])))
    b.T=np.array([0,6,18,24,36,48,72,144])
    b.SHA='45f061ab9086928fe05c25780b9463f2453f9b30260aff15bbc623e6cfad7b47'
    b.OUT=b.ROOT/'results'/'v03_THESC'
    c,F=next(second())
    for lag in (3,6,12,24):
        original+=gridcounts(lag,b.T,F,np.ptp(F,axis=1)>=.5,c,'none')
    for label,rows in [('deletions',out),('shared_rules',original)]:
        df=pd.DataFrame(rows)
        df.to_csv(O/(label+'_by_series.csv'),index=False)
        df['dataset']=np.where(df.source=='THESC','GSE200200','GSE246591')
        agg=df.groupby(['dataset','deleted','smallest_gap','lag','k','rule'])[['n','low_D','identical']].sum().reset_index()
        agg['pct']=100*agg.low_D/agg.n
        agg.to_csv(O/(label+'_pooled.csv'),index=False)
        print(agg.query('lag==3 and (deleted=="none" or (k==2 and rule=="early"))').round(3).to_string(index=False))
        if label=='deletions':
            ref=agg.query("k==2 and rule=='early' and deleted!='none' and deleted!='3+9'")
            assert len(ref)==27 and ref.smallest_gap.max()==3
if __name__=='__main__':run()
