"""No-argument check. Aggregates are archived summaries, never raw count estimates."""
from pathlib import Path
from fractions import Fraction as Q
from math import ceil
import sys, platform, json
from bisect import bisect_right
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
ev=root/'evidence'
out=root/'results'
grid=[0,3,6,9,12,18,24,36,48,96]
taus=[3,6,12,24]
def verify(b):
    if not b: raise ValueError('Audit inconsistency')
def operator(t,lag):
    m=len(t)
    L=np.full((m,m),Q(0),dtype=object)
    for i,time in enumerate(t):
        u=max(t[0],time-lag)
        j=bisect_right(t,u)-1
        w=Q(u-t[j],t[j+1]-t[j])
        L[i,j]=1-w
        L[i,j+1]=w
    return L
def exact(t,lag):
    L=operator(t,lag)
    B=L[1:,1:]
    ratios=sorted(set(Q(b-a-lag,b-a) for a,b in zip(t,t[1:]) if b-a>lag))
    verify(np.all(L.sum(1)==1) and not np.any(np.triu(B,1)))
    verify(sorted(set(B.diagonal())-{Q(0)})==ratios)
    for c in ratios:
        # Backmost occurrence of c, then forward substitution even for repeated gaps.
        j=max(k for k,z in enumerate(B.diagonal()) if z==c)
        f=np.full(len(t)-1,Q(0),dtype=object)
        f[j]=Q(1)
        for k in range(j+1,len(f)):
            f[k]=(B[k,:k]@f[:k])/(c-B[k,k])
        verify(np.all(B@f==c*f))
    return ratios

def main():
    design=[]
    rng=np.random.default_rng(764027)
    for lag in taus:
        r=exact(grid,lag)
        ext=[grid[0]]
        for a,b in zip(grid,grid[1:]):
            n=ceil((b-a)/lag)
            ext.extend(a+Q((b-a)*k,n) for k in range(1,n+1))
        verify(not exact(ext,lag))
        if lag==24: verify(ext==grid[:-1]+[72,96] and r==[Q(1,2)])
        design.append(dict(lag=lag,ratios=' '.join(map(str,r)),extra=len(ext)-len(grid),
                      added_hours=' '.join(map(str,sorted(set(ext)-set(grid))))))
        # Independent interpolation, affine witness and numerical inequality checks
        f=np.r_[np.zeros(9),1.]
        verify(np.allclose(np.interp(np.array(grid)-lag,grid,f),(1-lag/48)*f))
        F=rng.normal(size=(1000,10))
        G=F@operator(grid,lag).astype(float).T
        verify(np.allclose(G,np.array([np.interp(np.array(grid)-lag,grid,x) for x in F])))
        C=F-F.mean(1,keepdims=True)
        H=G-G.mean(1,keepdims=True)
        first=F[:,np.array(grid)<=lag]
        share=np.sum((first-first.mean(1,keepdims=True))**2,1)/np.sum(C*C,1)
        r2=np.sum(C*H,1)**2/np.sum(C*C,1)/np.sum(H*H,1)
        verify(np.all(1-r2>=share-1e-12))
    a=pd.read_csv(ev/'panels_console.csv')
    counts=['n','lowD','lowR_in_lowD','lowS_in_lowD','flat']
    verify(len(a)==32 and not a.duplicated(['culture','tau','panel']).any())
    base=pd.read_csv(ev/'dual_component_16_shift_aggregate_user_console.csv')
    nz=pd.read_csv(ev/'dual_component_nearzero_strata_user_console.csv')
    for v in a.itertuples():
        h=base.query("culture==@v.culture and tau_h==@v.tau").iloc[0]
        verify(0<=v.lowS_in_lowD<=v.lowD-v.flat and 0<=v.lowR_in_lowD<=v.lowD<=v.n)
        if v.panel=='A':
            verify((v.n,v.lowD,v.R,v.S)==(h.observed_dynamic_n,h.nearzero_observed_dynamic_n,h.observed_dynamic_median_R,h.observed_dynamic_median_S))
            if v.tau in [3,24]:
                p=nz.query("culture==@v.culture and tau_h==@v.tau")
                verify(p[['stratum_n','nearzero_n','nearzero_R_below_0p2_n','nearzero_S_below_0p2_n','nearzero_flat_shift_n']].sum().tolist()==[getattr(v,k) for k in counts])
        else: verify(v.n==h.fixed4_n)
    t=a.groupby(['panel','tau'])[counts].sum()
    t['lowD_pct']=100*t.lowD/t.n
    t['smallS_pct_defined']=100*t.lowS_in_lowD/(t.lowD-t.flat)
    t['smallR_pct']=100*t.lowR_in_lowD/t.lowD
    t.to_csv(out/'V02_common_panels.csv')
    print(t.to_string())
    x=a.query("tau==12").merge(a.query("tau==24"),on=['culture','panel','n'],suffixes=['12','24'])
    verify(len(x)==8 and ((x.D24<x.D12)&(x.R24<x.R12)&(x.S24>x.S12)).all())
    x.to_csv(out/'V02_medians.csv',index=False)
    pd.DataFrame(design).to_csv(out/'V02_grid.csv',index=False)
    print(design)
    fig,axes=plt.subplots(2,3,figsize=(9,5.15),sharex=True)
    for row,panel in enumerate(['A','F']):
        for col,(var,label) in enumerate(zip('DRS',['Residual','Retained range','Shape separation'])):
            ax=axes[row,col]
            for (c,z),color,marker in zip(a.query('panel==@panel').groupby('culture'),['#0B6072','#D66024','#54459B','#258052'],'os^D'):
                ax.plot(range(4),z[var],'-',color=color,label=c,marker=marker,ms=4.5,lw=1.7)
            ax.set_xticks(range(4),[3,6,12,24])
            ax.set_xlim(-.2,3.2)
            ax.axvspan(1.92,3.08,color='#E8EDF2',zorder=-5)
            if row==0:ax.set_title(label+'  ('+var+')',fontsize=11,weight='bold')
            if col==0:ax.set_ylabel(['Initially dynamic','All shifts eligible'][row],fontsize=10,weight='bold')
            ax.set_ylim([(.125,.247),(.635,1.01),(.415,1)][col])
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',alpha=.27)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.subplots_adjust(bottom=.21,top=.91,hspace=.16,wspace=.29,left=.09,right=.98)
    fig.text(.53,.11,'Candidate shift (hours)',ha='center')
    fig.savefig(root/'journal/figures/common_panels.pdf')
    plt.close(fig)
    (out/'V02_checks.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,seed=764027,random_vectors=4000,grid_and_panel_checks='PASS',raw_counts_rerun=False),indent=2))
if __name__=='__main__': main()
