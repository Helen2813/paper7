"""Generate the schedule diagram, biological examples and simulation figure from archived inputs."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':11.7,'axes.spines.top':False,'axes.spines.right':False})
root=Path(__file__).resolve().parents[1]
fdir=root/'journal'/'figures'
r=root/'results'
navy='#142F49';light='#E6F4F1';teal='#006660';rust='#A63717';rose='#FBE9DC';grey='#455E72';mist='#EDF2F6'
T=np.array([0,3,6,9,12,18,24,36,48,96]); Q=T-24
assert np.array_equal(Q,[-24,-21,-18,-15,-12,-6,0,12,24,72])
fig,ax=plt.subplots(figsize=(10,6.20))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,100),ylim=(62,0));ax.axis('off')
def label(x,y,s,c=navy,sz=12.1,b=False,ha='left'):
 ax.text(x,y,s,color=c,fontsize=sz,fontweight='bold' if b else 'normal',ha=ha,va='center')
def rect(x,y,w,h,fc):ax.add_patch(Rectangle((x,y),w,h,ec='none',fc=fc))
def arr(x,y,xx,yy):ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',lw=1.35,mutation_scale=14,color=grey))
label(1,2.1,'1    Start with one expression profile and shift it by 24 hours',sz=15.6,b=True)
label(1,5.8,'GSE246591   /   Four cultures   /   Ten measurements per profile   /   56,988 eligible profiles',grey)
for y,s in [(10.2,'Measured time (h)'),(15,'Time needed (h)'),(19.8,'Value used')]:label(1,y,s,navy,12.2,True)
for i,(t,q) in enumerate(zip(T,Q)):
 x=23.2+i*7.62
 bg,c=(mist,grey) if q<0 else (light,teal) if q in T else (rose,rust)
 rect(x,8.2,7.24,4,navy);rect(x,12.9,7.24,9,bg)
 label(x+3.62,10.2,str(t),'white',12.5,True,'center')
 label(x+3.62,15,str(q).replace('-','−'),c,12.5,True,'center')
 label(x+3.62,19.6,'Base' if q<0 else 'Data' if q in T else '?',c,12,True,'center')
label(1,25,'Base',grey,12.5,True);label(7.6,25,'Assume the 0 h level',grey)
label(34,25,'Data',teal,12.5,True);label(40.8,25,'Use measured values',grey)
label(70,25,'?',rust,14,True);label(72.7,25,'Vary the 72 h value',grey)
ax.plot([1,99],[28,28],color='#BCD0D7',lw=1)
label(1,31.4,'2    Refit the intercept and slope for each possible value at 72 hours',sz=14.6,b=True)
for x,bg,c,head,lines in [(1,light,teal,'How small can the error be?',['Vary expression between the 48 h','and 96 h levels. Find the smallest','and largest relative error D.']),(51,rose,rust,'How similar can the shapes be?',['Bound the shape difference S using','the fixed values. Repeat with only','the three measured values.'])]:
 rect(x,34.5,48,14.7,bg);label(x+1.7,37.1,head,c,13.3,True)
 for i,l in enumerate(lines):label(x+1.7,40.65+3.05*i,l,navy,12.1)
 arr(x+24,49.25,x+24,52.2)
rect(1,52.3,98,9.3,navy)
label(3,55.0,'3    Can the same 72 h value meet both criteria?', 'white',14,True)
label(3,59.0,'Test D < 0.05 and S < 0.20 together. Report flat shifted profiles separately.', 'white',12.4)
fig.savefig(fdir/'pipeline.pdf')
fig.savefig(fdir/'pipeline.png',dpi=200)
plt.close(fig)
p=next((root/'data').glob('GSE246591*gz'))
assert hashlib.sha256(p.read_bytes()).hexdigest()=='1d340b52b0eac564f73fe892ab28560748a122a7d3d51e21aa3c13e8a667cb08'
raw=pd.read_csv(p,index_col=0,sep='\t')
expr=np.log2(1+raw/raw.sum(axis=0)*1e6)
z=pd.read_csv(r/'v04/examples.csv')
fig,axes=plt.subplots(2,2,figsize=(10.3,6.8),gridspec_kw={'width_ratios':[1.24,1]})
fig.subplots_adjust(left=.09,bottom=.1,right=.98,top=.86,wspace=.29,hspace=.57)
colors=[navy,rust,teal,'#7562A4']
cult=['S169','S170','S506','S508']
fig.legend([Line2D([0],[0],color=c,marker=mark,lw=1.6) for c,mark in zip(colors,'os^D')],cult,ncol=4,loc='upper center',frameon=False)
for j,(symbol,gid) in enumerate([('PRL','ENSG00000172179'),('IGFBP1','ENSG00000146678')]):
 ax,bx=axes[j]
 for a in (ax,bx):
  a.tick_params(length=0,pad=5,labelsize=10.8)
  a.spines['left'].set_color('#BFD2D9');a.spines['bottom'].set_color('#BFD2D9')
 ax.grid(axis='y',color=mist);ax.set_axisbelow(True)
 ax.set_title(('A' if not j else 'C')+'    '+symbol+' expression',loc='left',fontsize=13.8,fontweight='bold',color=navy,pad=8)
 ax.set_ylabel(r'$\log_2$(1 + CPM)');ax.set(xlim=(-3,100),xticks=[0,12,24,36,48,72,96])
 ax.axvline(72,color=grey,ls=':',lw=1)
 ax.set_xlabel('Time after stimulation (h)')
 bx.set_title(('B' if not j else 'D')+'    Possible errors at 24 h',loc='left',fontsize=13.4,fontweight='bold',color=navy,pad=8)
 bx.set_xlim(0,.22);bx.set_xticks([0,.05,.10,.15,.20]);bx.set_ylim(3.55,-.55)
 bx.axvspan(0,.05,color=light);bx.axvline(.05,ls='--',color=teal,lw=1.3)
 bx.set_yticks(range(4),cult);bx.set_xlabel('Relative error D')
 for i,(name,c,mark) in enumerate(zip(cult,colors,'os^D')):
  val=expr.loc[gid,[f'{name}_{t}' for t in T]].to_numpy(float)
  ax.plot(T,val,color=c,lw=1.55,marker=mark,ms=5.1,mec='white',mew=.45)
  row=z.loc[(z.feature==gid)&(z.culture==name)].iloc[0]
  assert abs(row.span-np.ptp(val))<1e-10
  bx.plot([row.minD,row.maxD],[i,i],lw=2.3,color=c,marker='|',ms=10,mew=1.6)
  bx.plot(row.midD,i,marker=mark,ms=7.4,color=c,mec='white',mew=.7)
fig.savefig(fdir/'markers.pdf')
plt.close(fig)
q=pd.read_csv(next(r.glob('P7*knownlag_power.csv'))).query('amplitude==1 and assumed_sigma_frac_range==0.15')
fig,ax=plt.subplots(figsize=(8.6,3.85))
for shape,name,c,mm in [('sigmoid_pre0','Sigmoid',navy,'o'),('pulse_pre0','Pulse',rust,'D'),('biphasic_pre0','Biphasic','#7562A4','^'),('saturating_pre0','Saturating',teal,'s'),('global_linear','Linear and exponential',grey,'')]:
 t=q[q['shape']==shape].sort_values('tau_h')
 assert len(t)==4
 ax.plot(t.tau_h,t.theoretical_power,marker=mm,color=c,label=name,lw=2,ls='-' if mm else '--')
ax.set(xticks=[3,6,12,24],xlim=(2,25),ylim=(0,1.05),xlabel='Imposed shift (h)',ylabel='Probability of rejecting the affine fit')
ax.grid(axis='y',color=mist);ax.legend(frameon=False,loc='center left',bbox_to_anchor=(1,.5),fontsize=10.8)
fig.tight_layout()
fig.savefig(fdir/'power.pdf')
plt.close(fig)
