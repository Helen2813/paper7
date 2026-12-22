"""Second numerical implementation of the main comparison. No cached fits used."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
p=next((root/'data').glob('GSE246591*txt.gz'))
if sha256(p.read_bytes()).hexdigest()!='1d340b52b0eac564f73fe892ab28560748a122a7d3d51e21aa3c13e8a667cb08':
    raise ValueError('source mismatch')
df=pd.read_csv(p,sep='\t',index_col=0)
T=np.array([0,3,6,9,12,18,24,36,48,96])
tab=[]
for c in ['S169','S170','S506','S508']:
    x=df[[f'{c}_{t}' for t in T]]
    y=np.log2(1+1e6*(x/x.sum())).to_numpy()
    n=down=up=terminal=fail=0
    for f in y[np.ptp(y,axis=1)>=.5]:
        dx=np.ptp(f)
        if np.all(f[:-1]==f[0]):terminal+=1
        scores=[]
        X=np.column_stack((np.ones(10),f))
        for lag in [12,24]:
            z=np.interp(T-lag,T,f)
            if np.linalg.norm(z-z.mean())<=1e-8: break
            fit=np.linalg.lstsq(X,z,rcond=None)[0]
            err=np.linalg.norm(z-X@fit)
            D=err/(np.sqrt(10)*dx)
            S=err/np.linalg.norm(z-z.mean())
            scores.append((D,S))
            if lag==24 and D<.05 and np.linalg.norm(f[:7]-f[:7].mean())>=.2*np.linalg.norm(f-f.mean()):fail+=1
        if len(scores)==2:
            n+=1
            a,b=scores[0]
            u,v=scores[1]
            down+=int(a-u>1e-10 and v-b>1e-10)
            up+=int(u-a>1e-10 and b-v>1e-10)
    tab.append([c,n,down,up,terminal,fail])
print(tab)
if np.sum([line[1:] for line in tab],axis=0).tolist()!=[56987,19643,700,6,722]:
    raise ValueError('Independent implementation disagrees')
pd.DataFrame(tab,columns=['culture','valid','D_down_S_up','D_up_S_down','terminal_only','bound_excludes_S_below_02_in_low_D']).to_csv(root/'results/V02_second_implementation.csv',index=False)
