"""Run the same four-shift analysis on the T-HESC duplicate means."""
import numpy as np
import pandas as pd
from hashlib import sha256
import p7_v03_bounds as analysis
def second():
    p=analysis.ROOT/'data'/'GSE200200_THESC_RawCounts.txt.gz'
    assert sha256(p.read_bytes()).hexdigest()==analysis.SHA
    df=pd.read_csv(p,sep='\t',index_col=0)
    names=[f"Set5_{t}_Rep{i}" for t in [0,6,18,24,36,48,72,'6days'] for i in (1,2)]
    assert list(df.columns)==names+['V2'] and len(df)==63236
    a=df[names].to_numpy(float)
    assert np.isfinite(a).all() and (a>=0).all() and (np.rint(a)==a).all()
    assert np.unique(a.T,axis=0).shape[0]==16 and (a.sum(0)>1000).all()
    pd.DataFrame(dict(sample=names,accession=['GSM'+str(k) for k in range(6021915,6021931)],time_h=np.repeat(analysis.T,2),library_counts=a.sum(0))).to_csv(analysis.OUT/'manifest.csv',index=False)
    yield 'THESC',np.log2(1+a/a.sum(0)*1e6).reshape(len(a),8,2).mean(axis=2)
if __name__=='__main__':
    analysis.T=np.array([0,6,18,24,36,48,72,144])
    analysis.SHA='45f061ab9086928fe05c25780b9463f2453f9b30260aff15bbc623e6cfad7b47'
    analysis.OUT=analysis.ROOT/'results'/'v03_THESC'
    analysis.data=second
    analysis.main()
