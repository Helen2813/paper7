#!/usr/bin/env python3
"""P7_CBAC_REAL_ROBUSTNESS_V02: frozen GSE246591 sensitivity workup.

Run with NO flags. Expects Python+numpy+pandas. If the 1.7-MB deposited
GSE246591 count file is not found locally, downloads it from GEO.
SHA256 and all 40 culture/time headers are verified before calculation.

No known true lag. Outcomes here are deterministic reference diagnostics,
not p-values, noise power, validation, or independent genetic samples.

Exports: all-feature rows, 16 culture x shift summaries, fixed universe,
threshold sensitivity, nonnegative slope sensitivity, interpolation/boundary
stress tests, environment and reproducibility manifest, unique review ZIP.
Never edits existing inputs, Git, paper source, or earlier outputs.
"""
from __future__ import annotations
import csv,gzip,hashlib,json,platform,sys,urllib.request,zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
SOURCE_NAME='GSE246591_Decidualization_timecourse_RNAseq_counts_matrix.txt.gz'
SOURCE_URL=('https://ftp.ncbi.nlm.nih.gov/geo/series/GSE246nnn/GSE246591/suppl/'+SOURCE_NAME)
SHA='1d340b52b0eac564f73fe892ab28560748a122a7d3d51e21aa3c13e8a667cb08'
TIMES=np.array([0,3,6,9,12,18,24,36,48,96],dtype=float)
CULTURES=('S169','S170','S506','S508')
TAUS=(3.,6.,12.,24.)
BASE_THRESHOLD=.5
SHIFT_THRESHOLD=.5
NEAR_THRESHOLD=.05
SOURCE_FILES=[ROOT/'data'/SOURCE_NAME,Path.home()/'Desktop/paper7/data'/SOURCE_NAME,Path.home()/'Downloads'/SOURCE_NAME]


def sha(path):
    s=hashlib.sha256()
    with Path(path).open('rb') as h:
        for block in iter(lambda:h.read(1<<20),b''):s.update(block)
    return s.hexdigest()


def locate():
    for p in SOURCE_FILES:
        if p.is_file():
            if sha(p)!=SHA:raise RuntimeError(f'SOURCE HASH MISMATCH {p}, stop')
            return p
    dest=SOURCE_FILES[0];dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+'.partial')
    print('[DOWNLOAD]',SOURCE_URL,flush=True)
    req=urllib.request.Request(SOURCE_URL,headers={'User-Agent':'Paper7-CBAC-replication/1.0'})
    try:
        with urllib.request.urlopen(req,timeout=90) as resp,tmp.open('wb') as f:
            n=0
            while True:
                block=resp.read(1<<20)
                if not block:break
                n+=len(block)
                if n>100_000_000:raise RuntimeError('Unexpected large GEO input')
                f.write(block)
        if sha(tmp)!=SHA:raise RuntimeError('Downloaded counts SHA not expected; no analysis')
        tmp.replace(dest)
        return dest
    finally:
        tmp.unlink(missing_ok=True)


def shift(F,tau,kind='linear',prezero='flat'):
    xx=TIMES-tau
    xi=np.clip(xx,0,TIMES[-1])
    if kind=='linear':
        j=np.searchsorted(TIMES,xi,side='right')
        j=np.minimum(j,len(TIMES)-1)
        i=np.maximum(j-1,0)
        w=np.divide(xi-TIMES[i],TIMES[j]-TIMES[i],out=np.zeros_like(xi),where=TIMES[j]>TIMES[i])
        out=(1-w)[None,:]*F[:,i]+w[None,:]*F[:,j]
    elif kind=='left_step':
        i=np.searchsorted(TIMES,xi,side='right')-1
        out=F[:,np.maximum(i,0)].copy()
    else:raise ValueError(kind)
    if prezero=='flat':return out
    if prezero=='linear_extrapolate':
        idx=np.flatnonzero(xx<0)
        if len(idx):
            out[:,idx]=F[:,0,None]+(xx[idx]/(TIMES[1]-TIMES[0]))[None,:]*(F[:,1,None]-F[:,0,None])
        return out
    raise ValueError(prezero)


def calc(F,G,range_denominator=None):
    fr=np.ptp(F,axis=1) if range_denominator is None else range_denominator
    gr=np.ptp(G,axis=1)
    f=F-F.mean(axis=1,keepdims=True)
    g=G-G.mean(axis=1,keepdims=True)
    f2=np.sum(f*f,axis=1)
    g2=np.sum(g*g,axis=1)
    cross=np.sum(f*g,axis=1)
    slope=np.divide(cross,f2,out=np.full(len(fr),np.nan),where=f2>1e-12)
    residual=g-np.nan_to_num(slope)[:,None]*f
    rms=np.sqrt(np.mean(residual**2,axis=1))
    delta=np.divide(rms,fr,out=np.full(len(fr),np.nan),where=fr>1e-12)
    R=np.divide(gr,fr,out=np.full(len(fr),np.nan),where=fr>1e-12)
    S=np.divide(np.sqrt(np.sum(residual**2,axis=1)),np.sqrt(g2),out=np.full(len(fr),np.nan),where=g2>1e-16)
    # Restrict slope to nonnegative; intercept remains unrestricted. Sign
    # reversal is then *not* treated as shape equivalence.
    positive_slope=np.maximum(0,np.nan_to_num(slope))
    p_res=g-positive_slope[:,None]*f
    rms_positive=np.sqrt(np.mean(p_res*p_res,axis=1))
    delta_positive=np.divide(rms_positive,fr,out=np.full(len(fr),np.nan),where=fr>1e-12)
    S_positive=np.divide(np.sqrt(np.sum(p_res**2,axis=1)),np.sqrt(g2),out=np.full(len(fr),np.nan),where=g2>1e-16)
    att=g-np.clip(positive_slope,0,1)[:,None]*f
    Datt=np.divide(np.sqrt(np.mean(att**2,axis=1)),fr,out=np.full(len(fr),np.nan),where=fr>1e-12)
    return dict(Datt=Datt,rank2=f2>1e-12,range_f=fr,range_g=gr,delta=delta,delta_positive=delta_positive,
                R=R,S=S,S_positive=S_positive,slope=slope,flat=g2<=1e-16)


def med(x):
    x=np.asarray(x,dtype=float)
    x=x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else None


def summaries(label,mask,geom,c,tau):
    d=geom
    eligible=int(mask.sum())
    near=mask&(d['delta']<NEAR_THRESHOLD)
    return dict(culture=c,tau_hours=int(tau),stratum=label,n_records=eligible,
          near_D005=int(near.sum()),near_pct=float(100*near.sum()/eligible) if eligible else None,
          median_D=med(d['delta'][mask]),median_R=med(d['R'][mask]),
          median_S=med(d['S'][mask]),median_S_positive=med(d['S_positive'][mask]),
          median_D_positive=med(d['delta_positive'][mask]),
          negative_slope_pct=float(100*np.sum(mask&(d['slope']<0))/eligible) if eligible else None,
          near_with_small_R=int(np.sum(near&(d['R']<.2))),
          near_with_small_S=int(np.sum(near&(d['S']<.2))),
          near_with_small_S_positive=int(np.sum(near&(d['S_positive']<.2))),
          flat_shifted=int(np.sum(mask&d['flat'])))


def execute(out,log):
    p=locate();log('[SOURCE]',p,'SHA',sha(p))
    df=pd.read_csv(p,sep='\t',compression='gzip',low_memory=False)
    names=[f'{c}_{int(t)}' for c in CULTURES for t in TIMES]
    if not (len(df)==60676 and len(df.columns)==41 and df.columns[0]=='Ensemvl.ID' and set(df.columns[1:])==set(names)):
        raise RuntimeError('Unexpected GEO matrix size / 40 columns: stop before analysis')
    counts=df[names].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not (np.isfinite(counts).all() and (counts>=0).all() and np.allclose(counts,np.rint(counts),rtol=0,atol=1e-7)):
        raise RuntimeError('GEO counts not verified nonnegative integers')
    lib=counts.sum(axis=0)
    if np.any(lib<=1000):raise RuntimeError('Bad library size')
    expr=np.log2(1+counts/lib[None,:]*1e6)
    features=df.iloc[:,0].astype(str).to_numpy()
    all_rows=[]; summary=[]; sensitivity=[]; unit=[]
    aliases=[]; paired=[]; design=[]; eps=1e-10
    for i,c in enumerate(CULTURES):
        F=expr[:,i*10:(i+1)*10]
        f_range=np.ptp(F,axis=1)
        m_observed=f_range>=BASE_THRESHOLD
        store={}
        for tau in TAUS:
            G=shift(F,tau)
            d=calc(F,G)
            shifted_gate=d['range_g']>=SHIFT_THRESHOLD
            store[tau]=(d,m_observed&shifted_gate)
        fixed=np.logical_and.reduce([s[1] for s in store.values()])
        terminal=m_observed&(np.ptp(F[:,:-1],axis=1)==0)
        for idx in np.flatnonzero(terminal):
            aliases.append(dict(culture=c,source_row=int(idx+1),id=features[idx],
                early_total=int(counts[idx,i*10:i*10+9].sum()),last_count=int(counts[idx,i*10+9]),
                range_f=f_range[idx],slope24=store[24][0]['slope'][idx],range_g24=store[24][0]['range_g'][idx]))
        expressed=m_observed&((F>=1).sum(1)>=3)
        for panel,panel_mask in [('A',m_observed),('F',fixed),('CPM',expressed)]:
            for model in ['linear','left_step','extrapolate','nonnegative','attenuation','post24']:
                profiles=[]
                for lag in [12.,24.]:
                    d=store[lag][0]
                    if model=='left_step': d=calc(F,shift(F,lag,kind='left_step'))
                    if model=='extrapolate': d=calc(F,shift(F,lag,prezero='linear_extrapolate'))
                    if model=='post24':
                        ix=TIMES>=24
                        d=calc(F[:,ix],shift(F,lag)[:,ix],range_denominator=f_range)
                        d['S'][~d['rank2']]=np.nan
                    D=d['delta']; S=d['S']
                    if model=='nonnegative': D=d['delta_positive']; S=d['S_positive']
                    if model=='attenuation':
                        D=d['Datt']
                        G=shift(F,lag)
                        S=np.divide(D*f_range,np.std(G,axis=1),out=np.full(len(F),np.nan),where=~d['flat'])
                    profiles.append((D,S,d['R']))
                (a,b,r),(u,v,w)=profiles
                valid=panel_mask&np.isfinite(b)&np.isfinite(v)
                rev=valid&(u<a-eps)&(v>b+eps)
                opp=valid&(u>a+eps)&(v<b-eps)
                paired.append(dict(culture=c,panel=panel,model=model,total=int(panel_mask.sum()),valid=int(valid.sum()),
                    D_down_S_up=int(rev.sum()),pct=float(100*rev.sum()/valid.sum()),D_up_S_down=int(opp.sum()),
                    D_down_S_up_R_down=int((rev&(w<r-eps)).sum()),
                    large_both_002=int((rev&(a-u>.02)&(v-b>.02)).sum()),
                    median_D_drop=med((a-u)[rev]),median_S_increase=med((v-b)[rev]),D12=med(a[valid]),D24=med(u[valid]),
                    S12=med(b[valid]),S24=med(v[valid]),R12=med(r[valid]),R24=med(w[valid])))
        for tau in TAUS:
            d,eligible=store[tau]
            mask_excluded=m_observed&~eligible
            early=F[:,TIMES<=tau]
            early_fraction=np.divide(np.var(early,axis=1)*early.shape[1],np.var(F,axis=1)*len(TIMES),out=np.full(len(F),np.nan),where=m_observed)
            valid=m_observed&~d['flat']
            if not np.all(early_fraction[valid]<=d['S'][valid]**2+1e-10):raise ValueError("Early bound")
            if not np.all((d['delta'][valid]<=d['delta_positive'][valid]+eps)&(d['delta_positive'][valid]<=d['Datt'][valid]+eps)):raise ValueError("Constraints")
            near=m_observed&(d['delta']<.05)
            design.append(dict(culture=c,tau=int(tau),n=int(m_observed.sum()),flat=int((m_observed&d['flat']).sum()),
                exact_terminal_only=int((m_observed&(np.ptp(F[:,:-1],axis=1)==0)).sum()),
                slope_negative=int((m_observed&(d['slope']<0)).sum()),
                numerical_alias=int((valid&(d['S']<1e-10)).sum()),
                S_below=int((valid&(d['S']<.2)).sum()),bound_rules_out_low_S=int((valid&(early_fraction>=.04)).sum()),
                near=int(near.sum()),near_bound_rules_out_low_S=int((near&valid&(early_fraction>=.04)).sum()),
                near_sign=int((m_observed&(d['delta_positive']<.05)).sum()),near_atten=int((m_observed&(d['Datt']<.05)).sum())))
            
            summary.extend([summaries('initial_observed_gate',m_observed,d,c,tau),
                            summaries('shifted_gate_retained',eligible,d,c,tau),
                            summaries('shifted_gate_excluded',mask_excluded,d,c,tau),
                            summaries('fixed_all_taus',fixed,d,c,tau)])
            # Summarize perturbation to modeled shifted curve and early-window removal.
            alt={}
            for label,Galt in [('left_step',shift(F,tau,kind='left_step')),
                               ('linear_extrapolate_negative_time',shift(F,tau,prezero='linear_extrapolate'))]:
                q=calc(F,Galt)
                alt[label]=q['delta']
                common=m_observed&np.isfinite(q['delta'])
                sensitivity.append(dict(culture=c,tau_hours=int(tau),stress=label,
                    n_common=int(common.sum()),median_D_primary=med(d['delta'][common]),
                    median_D_stress=med(q['delta'][common]),
                    median_absolute_change=med(np.abs(q['delta'][common]-d['delta'][common])),
                    pct_crosses_D005=float(100*np.sum(common&((q['delta']<.05)!=(d['delta']<.05)))/np.sum(common))))
            # Restricted grid drops points where t-tau < 0; no extrapolated pre-zero.
            ix=TIMES>=tau
            if np.sum(ix)<3:raise RuntimeError('not enough post-boundary times')
            restricted=calc(F[:,ix],shift(F,tau)[:,ix],range_denominator=f_range)
            common=m_observed&restricted['rank2']&np.isfinite(restricted['delta'])
            sensitivity.append(dict(culture=c,tau_hours=int(tau),stress='exclude_pre_zero_points',
                n_common=int(common.sum()),median_D_primary=med(d['delta'][common]),
                median_D_stress=med(restricted['delta'][common]),
                median_absolute_change=med(np.abs(restricted['delta'][common]-d['delta'][common])),
                pct_crosses_D005=float(100*np.sum(common&((restricted['delta']<.05)!=(d['delta']<.05)))/np.sum(common))))
            for threshold in (.25,.5,1.):
                base=d['range_f']>=threshold
                retained=base&(d['range_g']>=threshold)
                for cutoff in (.025,.05,.1):
                    sensitivity.append(dict(culture=c,tau_hours=int(tau),stress=f'threshold_{threshold:g}_D_{cutoff:g}',
                        n_common=int(retained.sum()),median_D_primary=med(d['delta'][retained]),
                        median_D_stress=med(d['delta'][retained]),median_absolute_change=0.,
                        pct_below_cutoff=float(100*np.mean(d['delta'][retained]<cutoff)) if np.sum(retained) else None))
            # Source feature rows are not unique genes; no independence claim.
            out_rows=pd.DataFrame(dict(culture=c,source_row=np.arange(1,len(F)+1),feature_id=features,D_attenuation=d["Datt"],early_variance_fraction=early_fraction,restricted_rank2=restricted["rank2"],tau_hours=int(tau),
                measured_range=d['range_f'],shifted_range=d['range_g'],base_eligible=m_observed,
                shift_eligible=eligible,fixed4_eligible=fixed,delta_D=d['delta'],R=d['R'],
                S=d['S'],S_nonnegative=d['S_positive'],D_nonnegative=d['delta_positive'],
                fitted_slope=d['slope'],shift_flat=d['flat'],delta_left_step=alt['left_step'],
                delta_linear_extrapolated=alt['linear_extrapolate_negative_time'],
                delta_restricted_window=restricted['delta']))
            all_rows.append(out_rows)
        log('[CULTURE]',c,'initial_range_gate',int(m_observed.sum()),'fixed4',int(fixed.sum()))
    prior=pd.read_csv(ROOT/'evidence/panels_console.csv')
    for t in prior.itertuples():
        label='initial_observed_gate' if t.panel=='A' else 'fixed_all_taus'
        item,=[z for z in summary if z['stratum']==label and z['culture']==t.culture and z['tau_hours']==t.tau]
        if [item[k] for k in ['n_records','near_D005','near_with_small_R','near_with_small_S','flat_shifted']]!=[t.n,t.lowD,t.lowR_in_lowD,t.lowS_in_lowD,t.flat]:raise ValueError(str((item,t)))
        if max(abs(item['median_'+k]-getattr(t,k)) for k in 'RSD')>.000050001:raise ValueError(str((item,t)))
    log('[PARITY] 32 A and F rows, counts and rounded medians PASS')
    pd.DataFrame(aliases).to_csv(out/'P7_CBAC_REAL_ROBUSTNESS_V02_terminal.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'P7_CBAC_REAL_ROBUSTNESS_V02_pairs.csv',index=False)
    pd.DataFrame(design).to_csv(out/'P7_CBAC_REAL_ROBUSTNESS_V02_grid.csv',index=False)
    full=pd.concat(all_rows,ignore_index=True)
    full.to_csv(out/'P7_CBAC_REAL_ROBUSTNESS_V02_full_feature_records.csv.gz',index=False,compression={'method':'gzip','compresslevel':1},float_format='%.15g')
    pd.DataFrame(summary).to_csv(out/'P7_CBAC_REAL_ROBUSTNESS_V02_summary.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'P7_CBAC_REAL_ROBUSTNESS_V02_sensitivity.csv',index=False)
    # Replicate original frozen 16 medians and counts as an acceptance test.
    old=pd.read_csv(ROOT/'evidence/GSE246591_16_summary_user_console.csv')
    new=pd.DataFrame(summary).query("stratum == 'shifted_gate_retained'")
    for row in old.itertuples(index=False):
        q=new[(new.culture==row.culture)&(new.tau_hours==row.tau_hours)]
        if len(q)!=1 or int(q.iloc[0].n_records)!=int(row.n_included) or not np.isclose(q.iloc[0].median_D,row.median_delta_over_range,rtol=0,atol=3e-5):
            raise AssertionError(f'FROZEN PARITY FAIL {row.culture} tau={row.tau_hours}; no publishable outputs')
    log('[PARITY] Historical 16 culture-by-shift feature counts & D medians: PASS')
    details={'study':'P7_CBAC_REAL_ROBUSTNESS_V02','source':str(p),'source_sha256':sha(p),
             'num_features':len(features),'num_cultures':4,'time_grid_h':TIMES.tolist(),
             'seed':'none (deterministic full-source audit)','numpy':np.__version__,'pandas':pd.__version__,
             'python':platform.python_version(),
             'warnings':['Not a noise-calibrated test','GSE246591 contains no known imposed lag',
                         'Linear extrapolation before 0h is a sensitivity stress only, not a biological assumption',
                         'Full output records are culture-feature rows, not independent patients or unique genes']}
    (out/'P7_CBAC_REAL_ROBUSTNESS_V02_manifest.json').write_text(json.dumps(details,indent=2)+'\n')
    return p


def main():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'analysis_output'/f'P7_CBAC_REAL_ROBUSTNESS_V02_{stamp}'
    out.mkdir(parents=True,exist_ok=False)
    console=out/'P7_CBAC_REAL_ROBUSTNESS_V02_console.log'
    with console.open('w',encoding='utf-8') as f:
        def log(*xs):
            s=' '.join(map(str,xs));print(s,flush=True);f.write(s+'\n');f.flush()
        try:
            p=execute(out,log)
            log('[PASS] Source and parity checks passed.')
        except Exception:
            import traceback
            log('[STOP]',traceback.format_exc())
            raise
    targets={q.name:q for q in sorted(out.iterdir()) if q.is_file()}
    targets['scripts/'+Path(__file__).name]=Path(__file__)
    for q in sorted((ROOT/'evidence').glob('*.csv')):targets['evidence/'+q.name]=q
    z=out/f'P7_CBAC_REAL_ROBUSTNESS_V02_RESULT_{stamp}.zip'
    with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,path in targets.items():archive.write(path,name)
        archive.writestr('SHA256.txt',''.join(sha(path)+'  '+name+chr(10) for name,path in targets.items()))
    print('[RESULT ZIP]',z)

if __name__=='__main__':main()
