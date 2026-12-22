"""Reproduce the paired comparison and graphical abstract from source summaries."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1]
m=root/'journal'
q=pd.read_csv(next((root/'results/real').glob('*pairs.csv')))
rows=[('A','linear','Primary model'),('F','linear','Eligible at all shifts'),('CPM','linear','Expression screen'),('A','nonnegative','Nonnegative slope'),('A','attenuation','Slope in [0, 1]'),('A','left_step','Previous observation'),('A','post24','Common window'),('A','extrapolate','Linear extrapolation')]
clr=['#006E72','#AD4723']
fig,ax=plt.subplots(figsize=(8.5,4.35))
for i,(p,model,name) in enumerate(rows):
    z=q.query('panel==@p and model==@model').sum(numeric_only=True)
    for k,col in enumerate(['D_down_S_up','D_up_S_down']):
        v=100*z[col]/z.valid
        ax.barh(i-.17+.34*k,v,color=clr[k],height=.30)
        ax.text(v+.55,i-.17+.34*k,f'{v:.1f}',va='center',fontsize=9)
ax.set_yticks(range(8),[r[2] for r in rows])
ax.set_xlim(0,47)
ax.set_ylim(7.6,-.6)
ax.set_xlabel('Share of evaluable records (%)')
ax.set_axisbelow(True)
ax.grid(axis='x',alpha=.25)
ax.spines[['left','top','right']].set_visible(False)
ax.tick_params(axis='y',length=0,pad=8)
ax.legend([Line2D([],[],color=c,lw=7) for c in clr],['D falls, S rises','D rises, S falls'],loc='lower left',bbox_to_anchor=(0,1),ncol=2,frameon=False)
fig.tight_layout()
fig.savefig(m/'figures/paired.pdf')
plt.close(fig)
navy='#162F47';green='#00756D';light='#D6EAE7';rust='#AF4620'
z=pd.read_csv(root/'results/v03/bounds_pooled.csv').query("amplitude=='signed' and cutoff==0.05")
fig=plt.figure(figsize=(12,4.8),facecolor='white')
def title(x,y,t,size=12,c=navy,w='normal'):
    fig.text(x,y,t,color=c,fontsize=size,fontweight=w,va='top')
title(.035,.96,'How much does one missing measurement matter?',21,navy,'bold')
title(.036,.86,'GSE246591    /    24-hour shift    /    56,988 eligible profiles',13)
title(.036,.73,'A    The missing value at 72 h',14,green,'bold')
title(.52,.73,'B    Records with a small residual',14,green,'bold')
ax=fig.add_axes([.076,.25,.35,.38])
ax.fill_between([48,96],[0,0],[1,1],color=light)
ax.plot([48,96],[0,1],ls='--',lw=1.8,color=navy)
ax.plot([72,72],[0,1],lw=3,color=green)
ax.scatter([48,96],[0,1],s=75,color=navy,zorder=5)
ax.scatter([72],[.5],s=85,color=rust,zorder=5)
ax.text(74,.5,'Linear midpoint',va='center',color=rust,fontsize=11)
ax.set(xlim=(44,100),ylim=(-.15,1.15),xticks=[48,72,96],yticks=[0,1])
ax.set_xticklabels(['48 h','72 h','96 h'],fontsize=11)
ax.set_yticklabels(['Low','High'],fontsize=11)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
title(.037,.132,'Illustrative rising profile. The vertical line shows',11)
title(.037,.084,'all values between measured endpoints.',11)
rec=z.query('tau==24').iloc[0]
for y,col,lab,key in [(.579,green,'All allowed values','always_low'),(.452,rust,'Linear interpolation','linear_low'),(.325,navy,'At least one allowed value','possible_low')]:
    n=int(rec[key])
    title(.503,y,lab,10.4)
    fig.add_artist(mpl.patches.Rectangle((.698,y-.037),.205*n/2400,.041,facecolor=col,transform=fig.transFigure))
    title(.708+.205*n/2400,y,f'{n:,}',12,col,'bold')
title(.522,.132,'Each choice refits the offset and slope. The cutoff',11)
title(.522,.084,'D < 0.05 is descriptive. Counts are nested.',11)
fig.savefig(m/'graphical_abstract.pdf')
fig.savefig(m/'graphical_abstract.png',dpi=180)
fig.savefig(m/'figures/bracket.pdf')
plt.close(fig)
