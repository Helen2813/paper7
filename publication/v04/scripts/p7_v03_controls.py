"""Exploratory comparisons, full donor-block enumeration and numerical controls."""
import csv,gzip,hashlib,re,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2,f as fdist
import p7_cbac_KLAG_NOISE_V01 as bank
R=Path(__file__).resolve().parents[1]
O=R/'results'/'v03_checks'
def source(name,digest):
    p=R/'data'/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    return p
def explained(x,y):
    x=x-x.mean(1,keepdims=True)
    y=y-y.mean(1,keepdims=True)
    den=(x*x).sum(1)*(y*y).sum(1)
    return np.divide(np.maximum((x*y).sum(1),0)**2,den,out=np.zeros(len(x)),where=den>1e-24)
def donor_check():
    meta=source('GSE243039_series_matrix.txt.gz','030dbc8230ae36c4c8ad99e356ff981e92493e5c427cef9471e31b553ddc773f')
    mat=source('GSE243039_normalized_all_counts.csv.gz','d3a4d90320341b5a2373df7ec445ebc458d7f99e8d8a38d4e7538c5dfda1ffd2')
    df=pd.read_csv(mat,index_col=0)
    with gzip.open(meta,'rt') as h:
        info={l[0]:l[1:] for l in csv.reader(h,delimiter='\t') if l and l[0] in ['!Sample_title','!Sample_geo_accession']}
    links=[]
    for name,gsm in zip(info['!Sample_title'],info['!Sample_geo_accession']):
        group,num,d=re.fullmatch(r'(Normal endometrial stroma|Endometriosis stroma), Replicate (\d+), Day(\d+)',name).groups()
        donor=group[0]+num.zfill(2)
        links.append(dict(gsm=gsm,donor=donor,day=int(d),column=donor+'_'+d))
    assert len({x['gsm'] for x in links})==40 and sorted(x['column'] for x in links)==sorted(df.columns)
    pd.DataFrame(links).to_csv(O/'GSE243039_map.csv',index=False)
    donors=sorted(set(x['donor'] for x in links))
    assert len(donors)==8 and len(df)==22667
    controls={i for i,d in enumerate(donors) if d.startswith('N')}
    v=df[[d+'_'+str(i) for d in donors for i in [0,2,4,6,8]]].to_numpy(float)
    assert np.isfinite(v).all() and (v>=0).all()
    F=np.log2(1+v.reshape(-1,8,5))
    ranges=np.ptp(F,axis=2)
    pairs=[]; res=[]; loo=[]; perms=[]
    for th in [.25,.5,1.]:
        X=F[np.min(ranges,1)>=th]
        for lag in [48,24]:
            A=np.zeros((8,8));B=A.copy()
            for i,j in itertools.permutations(range(8),2):
                x,y=X[:,i],X[:,j]
                g=x+(x[:,[0,0,1,2,3]]-x)*lag/48
                change=explained(g,y)-explained(x,y)
                A[i,j]=(change>1e-10).mean()
                B[i,j]=change.mean()
                pairs.append(dict(ref=donors[i],target=donors[j],gate=th,lag=lag,n=len(X),prefer=A[i,j],gain=B[i,j]))
            for name,M in [('preference',A),('gain',B)]:
                def contrast(C,E):
                    cross=np.mean([M[i,j] for i in C for j in E])
                    within=np.mean([M[i,j] for i in C for j in C if i!=j])
                    return cross,within,cross-within
                all_ids=set(range(8)); cases=all_ids-controls
                cr,w,delta=contrast(controls,cases)
                dist=[]
                for combo in itertools.combinations(range(8),4):
                    C=set(combo); cc,ww,d=contrast(C,all_ids-C);dist.append(d)
                    perms.append(dict(lag=lag,gate=th,stat=name,treated_as_control=' '.join(donors[i] for i in combo),cross=cc,within=ww,delta=d))
                up=sum(z>=delta-1e-12 for z in dist)
                low=sum(z<=delta+1e-12 for z in dist)
                res.append(dict(lag=lag,gate=th,stat=name,n=len(X),cross=cr,within=w,delta=delta,upper=up,lower=low,two_sided=min(1,2*min(low,up)/70),reverse=contrast(cases,controls)[0]))
                for i in all_ids:
                    loo.append(dict(lag=lag,gate=th,stat=name,removed=donors[i],delta=contrast(controls-{i},cases-{i})[2]))
    for vals,label in [(res,'summary'),(pairs,'pairs'),(perms,'permutations'),(loo,'donor_deletion')]:
        pd.DataFrame(vals).to_csv(O/('GSE243039_'+label+'.csv'),index=False)
    print(pd.DataFrame(res).to_string(index=False))
def split_check():
    p=source('GSE200200_THESC_RawCounts.txt.gz','45f061ab9086928fe05c25780b9463f2453f9b30260aff15bbc623e6cfad7b47')
    a=pd.read_csv(p,sep='\t',index_col=0).iloc[:,:16].to_numpy(float)
    F=np.log2(1+1e6*(a/a.sum(0))).reshape(-1,8,2)
    X=F[np.ptp(F.mean(2),axis=1)>=.5]
    t=np.array([0,6,18,24,36,48,72,144])
    assert len(X)==11678
    rows=[]
    for ix in itertools.product([0,1],repeat=len(t)):
        x=X[:,np.arange(8),ix];y=X[:,np.arange(8),1-np.array(ix)]
        null=explained(x,y)
        improvements=[]
        for lag in [3,6,12,24]:
            q=np.maximum(t-lag,0)
            j=np.searchsorted(t,q);i=np.maximum(j-1,0)
            w=(q-t[i])/np.maximum(1,t[j]-t[i])
            improvements.append(explained(x[:,i]+w*(x[:,j]-x[:,i]),y)-null)
        gain=np.max(improvements,0)
        rows.append(dict(rep_for_reference=''.join(str(i+1) for i in ix),n=len(x),improved=int((gain>1e-10).sum()),pct=100*(gain>1e-10).mean(),
            median_best_gain=np.median(np.maximum(gain,0)),gain_over_0p1=int((gain>.1).sum())))
    splits=pd.DataFrame(rows)
    splits.to_csv(O/'GSE200200_all_splits.csv',index=False)
    print(splits.iloc[[0,-1]],splits.pct.describe())
def test_control():
    rng=np.random.default_rng(764029)
    m=10; n=3000; threshold=chi2.ppf(.95,m-2);ft=fdist.ppf(.95,m-2,16)
    old=pd.read_csv(next((R/'results').glob('P7*reference_noise.csv')))
    o=old.groupby(['amplitude','assumed_reference_sigma_over_response_sigma']).false_positive_rate.median()
    o.to_csv(O/'V01_amp_strata.csv')
    rows=[]
    for shape,sigma,ratio,a in itertools.product(bank.SHAPES,bank.NOISE,[.5,1.],bank.AMPLITUDES):
        for lag in [0,3,6,12,24]:
            f,g=bank.template_pair(shape,lag)
            X=f+rng.normal(size=(n,m))*sigma*ratio
            Y=a*g+rng.normal(size=(n,m))*sigma
            naive=bank.projection_residual(Y,X)/sigma**2
            W=np.stack([(X-X.mean(1,keepdims=True))/(ratio*sigma),(Y-Y.mean(1,keepdims=True))/sigma],axis=-1)
            tls=np.linalg.svd(W,compute_uv=False)[:,-1]**2
            assert np.all(tls<=naive+1e-9)
            scale=rng.chisquare(16,n)/16
            rows.append(dict(shape=shape,sigma=sigma,ratio=ratio,amp=a,lag=lag,n=n,
                naive=(naive>threshold).mean(),tls=(tls>threshold).mean(),tls_scaled=(tls/(scale*(m-2))>ft).mean()))
    d=pd.DataFrame(rows)
    d.to_csv(O/'Gaussian_comparison.csv',index=False)
    s=d.query('lag==0').groupby(['amp','ratio'])[['naive','tls','tls_scaled']].median()
    s.to_csv(O/'Gaussian_null_medians.csv')
    print(s)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks must be enabled')
    O.mkdir(parents=True,exist_ok=True)
    donor_check()
    split_check()
    test_control()
