#!/usr/bin/env python3
"""P7_CBAC_KLAG_NOISE_V01: reproducible prespecified known-truth simulation.

Runs without CLI flags; saves full outputs and a unique evidence ZIP in the output
folder. Independent synthetic analytic reference functions only; NO REAL GEO data.
All noise values and models are *assumed scenarios*, not RNA-seq noise estimates.

We test M0: y=b+a*f+eps with an unrestricted slope and intercept. For fixed,
noise-free reference f and known sigma, the lack-of-fit statistic is central
chi2(df=m-2) under M0, noncentral chi2(df=m-2, lambda) under a shifted truth.
The test detects violations of affine M0, NOT shift uniquely.

A separate stress-test gives the reference curve independent noise and shows
that using a fixed-f null distribution is generally not calibrated.
The nonnegative-slope sensitivity S+ is DESCRIPTIVE, not a chi-square test.
"""
from __future__ import annotations
import csv, hashlib, json, platform, random, shutil, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.stats import chi2, ncx2
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results'
OUT.mkdir(parents=True,exist_ok=True)
SEED=2026122207
RNG=np.random.default_rng(SEED)
TIMES=np.array([0,3,6,9,12,18,24,36,48,96.],dtype=float)
TAUS=(3.,6.,12.,24.)
NOISE=(0.05,0.15,0.30)   # assumed sigma relative to source dynamic range
AMPLITUDES=(0.5,1.0)
REPS=3000
ALPHA=0.05
M=len(TIMES); DF=M-2
assert M==10
CRIT=float(chi2.ppf(1-ALPHA, DF))


def generator(name,t,mode='primary'):
    t=np.asarray(t,dtype=float)
    if name=='global_exponential':
        return np.exp((t-48.)/25.)
    if name=='global_linear':
        return t/96.
    u=np.maximum(t,0.)
    if name=='sigmoid_pre0': return 1/(1+np.exp(-(u-22.)/7.))
    if name=='pulse_pre0': return np.exp(-0.5*((u-26.)/10.)**2)
    if name=='biphasic_pre0': return .7*np.exp(-.5*((u-14.)/6.)**2)+np.exp(-.5*((u-40.)/12.)**2)
    if name=='saturating_pre0': return 1.-np.exp(-u/15.)
    raise ValueError(name)

SHAPES=('global_exponential','global_linear','sigmoid_pre0','pulse_pre0','biphasic_pre0','saturating_pre0')


def template_pair(name,tau):
    f=generator(name,TIMES)
    # Always use the same scale derived from *unshifted* measured grid.
    lo,hi=float(np.min(f)),float(np.max(f))
    assert hi-lo>1e-10
    f=(f-lo)/(hi-lo)
    g=(generator(name,TIMES-tau)-lo)/(hi-lo)
    return f,g


def projection_residual(y,ref):
    # y shape (replicates,m) or (m,); ref shape(m,) or (replicates,m)
    y=np.asarray(y,dtype=float)
    ref=np.asarray(ref,dtype=float)
    yf=y-y.mean(axis=-1,keepdims=True)
    rf=ref-ref.mean(axis=-1,keepdims=True)
    numerator=np.sum(yf*rf,axis=-1,keepdims=True)
    denominator=np.sum(rf*rf,axis=-1,keepdims=True)
    coef=np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>1e-14)
    residual=yf-coef*rf
    return np.sum(residual*residual,axis=-1)


def wilson(n,N):
    z=1.959963984540054
    p=n/N; q=1+z*z/N
    c=(p+z*z/(2*N))/q
    h=z*np.sqrt((p*(1-p)+z*z/(4*N))/N)/q
    return float(c-h),float(c+h)


def geometry(f,g):
    R=np.ptp(g)/np.ptp(f)
    gsd=np.std(g)
    if gsd<1e-12:
        return dict(R=float(R),S_signed=None,S_positive=None,correlation=None,delta_rms=0.,D=0.)
    cor=float(np.corrcoef(f,g)[0,1])
    cor=np.clip(cor,-1.,1.)
    ss=float(np.sqrt(max(0.,1-cor**2)))
    sp=float(np.sqrt(max(0.,1-max(0.,cor)**2)))
    delta=np.sqrt(projection_residual(g,f)/len(g))
    assert abs(delta/np.ptp(f) - R*gsd/np.ptp(g)*ss)<1e-8
    return dict(R=float(R),S_signed=ss,S_positive=sp,correlation=float(cor),delta_rms=float(delta),D=float(delta/np.ptp(f)))


def save_csv(fname,records):
    dest=OUT/fname
    if not records: raise RuntimeError('empty records')
    with dest.open('w',encoding='utf-8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(records[0]))
        w.writeheader(); w.writerows(records)
    print('[OUTPUT]',dest,flush=True)


def go():
    check=[]
    # mandatory checks: exact affine alias under global references, direction constraint
    for shape in ('global_exponential','global_linear'):
        for t in TAUS:
            f,g=template_pair(shape,t)
            delta=projection_residual(g,f)
            assert delta<1e-24,(shape,t,delta)
            check.append(dict(control=shape,tau_h=int(t),residual_sq=float(delta)))
    assert geometry(*template_pair('global_exponential',24))['S_positive']<1e-7
    assert np.allclose(projection_residual(np.ones(10),np.arange(10)),0.)
    assert np.allclose(projection_residual(np.arange(10),np.arange(10)),0.)
    print('[ALGEBRA] EXACT_AFFINE_NEGATIVE_CONTROLS: PASS')

    simulations=[]; geometries=[]; boundary=[]
    for shape in SHAPES:
        for tau in TAUS:
            f,g=template_pair(shape,tau)
            geom=geometry(f,g)
            geometries.append(dict(shape=shape,tau_h=int(tau),**geom))
            for amp in AMPLITUDES:
                for sigma in NOISE:
                    f_norm=f
                    y_null=amp*f_norm[None,:]+RNG.normal(0,sigma,size=(REPS,M))
                    y_delayed=amp*g[None,:]+RNG.normal(0,sigma,size=(REPS,M))
                    a=projection_residual(y_null,f_norm)/sigma**2
                    b=projection_residual(y_delayed,f_norm)/sigma**2
                    null_n=int(np.sum(a>CRIT)); delay_n=int(np.sum(b>CRIT))
                    lam=float(amp**2*projection_residual(g,f_norm)/sigma**2)
                    power=float(ncx2.sf(CRIT,DF,lam))
                    fpr=float(null_n/REPS); tpr=float(delay_n/REPS)
                    ci_null=wilson(null_n,REPS); ci_alt=wilson(delay_n,REPS)
                    simulations.append(dict(shape=shape,tau_h=int(tau),amplitude=amp,
                        assumed_sigma_frac_range=sigma,n_replicates=REPS,alpha=ALPHA,
                        noncentrality_lambda=lam,
                        theoretical_power=power,monte_carlo_power=tpr,
                        power_wilson_lo=ci_alt[0],power_wilson_hi=ci_alt[1],
                        false_positive_rate=fpr,null_wilson_lo=ci_null[0],null_wilson_hi=ci_null[1],
                        separation_D=geom['D'],R=geom['R'],S_signed=geom['S_signed'],
                        S_positive=geom['S_positive']))
                    if abs(power-tpr)>0.065:
                        raise AssertionError(f'Theory vs simulation mismatch: {shape} {tau} {amp} {sigma}: {power} {tpr}')
                    if not ci_null[0]-0.01 <= ALPHA <= ci_null[1]+0.01:
                        raise AssertionError(f'Unexpected null calibration: {shape} {tau} {amp} {sigma}: {fpr}')
    save_csv('P7_CBAC_KLAG_NOISE_V01_geometry.csv',geometries)
    save_csv('P7_CBAC_KLAG_NOISE_V01_knownlag_power.csv',simulations)

    # Interpolation/boundary stress: counterfactual pre-zero clamp on global aliases.
    for shape in ('global_exponential','global_linear'):
        base=generator(shape,TIMES)
        lo=float(np.min(base));rg=float(np.ptp(base))
        f=(base-lo)/rg
        for tau in TAUS:
            unrestricted=(generator(shape,TIMES-tau)-lo)/rg
            clamped=(generator(shape,np.maximum(0,TIMES-tau))-lo)/rg
            a=geometry(f,unrestricted)
            b=geometry(f,clamped)
            boundary.append(dict(shape=shape,tau_h=int(tau),D_unclamped=a['D'],D_clamped=b['D'],
                                 S_clamped=b['S_signed'],R_clamped=b['R']))
    save_csv('P7_CBAC_KLAG_NOISE_V01_boundary_controls.csv',boundary)

    # Null sensitivity to unknown reference noise (fixed-template chi-square is invalid here).
    noisy=[]
    for shape in SHAPES:
        f,_=template_pair(shape,3.)
        for response_sigma in NOISE:
            for ref_sigma_relative in (0.,.5,1.):
                for amp in AMPLITUDES:
                    y=amp*f+RNG.normal(0,response_sigma,size=(REPS,M))
                    noisy_ref=f+RNG.normal(0,response_sigma*ref_sigma_relative,size=(REPS,M))
                    t=projection_residual(y,noisy_ref)/response_sigma**2
                    n=int(np.count_nonzero(t>CRIT))
                    lo,hi=wilson(n,REPS)
                    noisy.append(dict(shape=shape,amplitude=amp,assumed_response_sigma=response_sigma,
                                      assumed_reference_sigma_over_response_sigma=ref_sigma_relative,
                                      n_replicates=REPS,false_positive_rate=n/REPS,ci_lo=lo,ci_hi=hi))
    save_csv('P7_CBAC_KLAG_NOISE_V01_reference_noise.csv',noisy)

    # Non-delay shape change control: rejects alternatives that are NOT delays.
    nondelay=[]
    for shape in SHAPES:
        f,_=template_pair(shape,3.)
        wiggle=np.sin(2*np.pi*TIMES/96.)
        wiggle-=wiggle.mean()
        # Remove f component so the perturbation is a true shape change.
        fc=f-f.mean()
        wiggle-=np.dot(wiggle,fc)/np.dot(fc,fc)*fc
        wiggle/=np.ptp(wiggle)
        for sigma in NOISE:
            y=f[None,:]+.3*wiggle[None,:]+RNG.normal(0,sigma,size=(REPS,M))
            v=projection_residual(y,f)/sigma**2
            n=int(np.count_nonzero(v>CRIT))
            nondelay.append(dict(shape=shape,non_delay_shape_change_amplitude=0.3,assumed_sigma=sigma,
                                 rejection_rate=float(n/REPS),n_replicates=REPS))
    save_csv('P7_CBAC_KLAG_NOISE_V01_nonlag_shape_control.csv',nondelay)

    # Summary / visual: show at sigma=0.15, amplitude=1 across shifts and shapes.
    rec=[r for r in simulations if r['amplitude']==1. and r['assumed_sigma_frac_range']==.15]
    fig,ax=plt.subplots(figsize=(9.5,5.7),layout='constrained')
    for shape in SHAPES:
        vals=sorted([r for r in rec if r['shape']==shape],key=lambda x:x['tau_h'])
        ax.plot([r['tau_h'] for r in vals],[r['theoretical_power'] for r in vals],marker='o',label=shape.replace('_',' '))
    ax.set_xlabel('Imposed shift (hours)')
    ax.set_ylabel('Conditional power against affine amplitude-only model')
    ax.set_ylim(-.02,1.02);ax.set_xticks(TAUS)
    ax.axhline(ALPHA,linestyle=':',label='Nominal 5% test')
    ax.legend(fontsize=8,ncol=2,loc='lower right')
    ax.set_title('Analytic references; Gaussian noise is assumed, not estimated from GEO')
    fig.savefig(OUT/'P7_CBAC_KLAG_NOISE_V01_power.png',dpi=190)
    fig.savefig(OUT/'P7_CBAC_KLAG_NOISE_V01_power.pdf')
    plt.close(fig)

    summary={
      'important_scope':'Synthetic fixed-reference Gaussian demonstration; not empirical lag validation or RNA-seq noise calibration.',
      'test_target':'Departure from amplitude-plus-intercept affine model, not uniquely delayed onset.',
      'seed':SEED,'reps_per_cell':REPS,'number_power_cells':len(simulations),'num_shapes':len(SHAPES),
      'time_grid_h':TIMES.tolist(),'taus_h':list(TAUS),'assumed_noise_fracs':list(NOISE),
      'amplitudes':list(AMPLITUDES),'alpha':ALPHA,'df':DF,'critical_chi2':CRIT,
      'max_abs_theory_MC_diff':float(max(abs(r['theoretical_power']-r['monte_carlo_power']) for r in simulations)),
      'median_FPR_clean_reference':float(np.median([r['false_positive_rate'] for r in simulations])),
      'max_FPR_clean_reference':float(max(r['false_positive_rate'] for r in simulations)),
      'median_FPR_noisy_ref_equal_sigma':float(np.median([r['false_positive_rate'] for r in noisy if r['assumed_reference_sigma_over_response_sigma']==1.])),
      'median_FPR_noisy_ref_half_sigma':float(np.median([r['false_positive_rate'] for r in noisy if r['assumed_reference_sigma_over_response_sigma']==.5])),
      'median_FPR_noisy_ref_clean':float(np.median([r['false_positive_rate'] for r in noisy if r['assumed_reference_sigma_over_response_sigma']==0.])),
      'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
    }
    (OUT/'P7_CBAC_KLAG_NOISE_V01_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('[SUMMARY]',json.dumps(summary,indent=2),flush=True)
    now=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    manifest=[]
    for p in sorted([Path(__file__),*OUT.glob('P7_CBAC_KLAG_NOISE_V01*')]):
        if p.suffix=='.zip':continue
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        manifest.append(f'{sha}  {p.relative_to(ROOT)}')
    (OUT/'P7_CBAC_KLAG_NOISE_V01_SHA256.txt').write_text('\n'.join(manifest)+'\n')
    zip_path=OUT/f'P7_CBAC_KLAG_NOISE_V01_RESULT_{now}.zip'
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in [Path(__file__),*OUT.glob('P7_CBAC_KLAG_NOISE_V01*')]:
            if p!=zip_path and p.is_file():z.write(p,p.relative_to(ROOT))
    print('[RESULT ZIP]',zip_path)
    print('[PASS] Completed independent synthetic known-truth validation',flush=True)

if __name__=='__main__':
    from contextlib import redirect_stdout,redirect_stderr
    # Multiplex to both terminal and persistent log without suppressing traceback.
    class Tee:
        def __init__(self,*f):self.f=f
        def write(self,s):
            for x in self.f:x.write(s);x.flush()
        def flush(self):
            for x in self.f:x.flush()
    with (OUT/'P7_CBAC_KLAG_NOISE_V01_console.log').open('w',encoding='utf-8') as h:
        with redirect_stdout(Tee(sys.stdout,h)),redirect_stderr(Tee(sys.stderr,h)):
            go()
