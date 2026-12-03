"""Plot held-out calibration and TreeSHAP results for binary-label models."""
import sys
import subprocess
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import MaxNLocator

root = Path(sys.argv[1])
data = root/'results'/'binary_csf'
out = root/'figures'
(out/'preview').mkdir(parents=True,exist_ok=True)
(out/'TIFF').mkdir(exist_ok=True)
for name in set(subprocess.check_output(['fc-list','-f','%{file}\n','Times New Roman'],text=True).splitlines()):
    font_manager.fontManager.addfont(name)
plt.rcParams.update({'font.family':'Times New Roman','font.size':12,'svg.fonttype':'none',
                      'axes.spines.top':False,'axes.spines.right':False})
def export(fig, stem):
    fig.savefig(out/f'{stem}.svg',metadata={'Date':None})
    fig.savefig(out/'preview'/f'{stem}.png',dpi=220)
    fig.savefig(out/'TIFF'/f'{stem}.tiff',dpi=1200,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

palette={'XGB':('XGBoost','#316589','o'),'Ridge':('Ridge','#a45f38','s'),
         'Elastic':('Elastic net','#34796a','^')}
df=pd.read_csv(data/'calibration.csv')
fig,ax=plt.subplots(figsize=(4.85,4.6))
fig.subplots_adjust(left=.18,right=.96,top=.97,bottom=.27)
size=max(.5,round(max(df.p.max(),df.y.max())+.05,1))
ax.plot([0,size],[0,size],ls='--',lw=.8,color='#687583')
for name,(label,color,marker) in palette.items():
    q=df[df.algorithm==name].sort_values('p')
    ax.plot(q.p,q.y,label=label,color=color,marker=marker,lw=1.4,ms=5)
ax.set(xlim=(0,size),ylim=(0,size),xlabel='Mean predicted probability',ylabel='Observed label proportion')
ax.set_aspect('equal'); ax.xaxis.set_major_locator(MaxNLocator(5)); ax.yaxis.set_major_locator(MaxNLocator(5))
ax.legend(ncol=3,frameon=False,loc='center',bbox_to_anchor=(.50,-.28),fontsize=10.5)
export(fig,'Figure_binary_calibration')
terms=dict(Age='Age',Gender='Sex',Education='Education',APOE4='APOE ε4 dose',CVDHis='Cardiovascular disease',
  HPHis='Hypertension',DMHis='Diabetes',HLHis='Hyperlipidaemia',Alcohol='Alcohol history',Smoking='Smoking history',
  Race='Race',Marriage='Marital status',MMSE='MMSE',CDRSB='CDR-SB',CDGLOBAL='Global CDR',PHS='PHS',
  Hippocampus_icv='Hippocampal volume / ICV',Entorhinal_icv='Entorhinal volume / ICV',
  Fusiform_icv='Fusiform volume / ICV',IntracranialVolume='Intracranial volume',GrayMatterVolume='Grey matter volume',
  VentricularVolume='Ventricular volume',PlasmaNFL='Plasma NfL',PlasmaPTAU181='Plasma p-tau181',
  NFLratioPTAU181='Plasma NfL / p-tau181',CSFAbeta42='CSF Aβ42',CSFAbeta40='CSF Aβ40',CSFAbeta42ratio40='CSF Aβ42/Aβ40')
df=pd.read_csv(data/'shap_importance.csv')
fig,axes=plt.subplots(1,2,figsize=(10.1,5.2))
fig.subplots_adjust(left=.215,right=.984,top=.95,bottom=.215,wspace=.98)
for i,(ax,m) in enumerate(zip(axes,('M6','M6-CSF'))):
    q=df[df.model==m].sort_values('mean_abs_shap',ascending=False)
    q=q[q.feature.isin(q.head(9).feature)|q.feature.str.startswith('CSF')].iloc[::-1]
    ax.barh(q.feature.map(terms),q.mean_abs_shap,color=['#a45f38' if s.startswith('CSF') else '#316589' for s in q.feature],height=.66)
    ax.set_xlim(0,df.mean_abs_shap.max()*1.08)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel('Mean absolute SHAP value')
    ax.tick_params(axis='y',labelsize=11,length=0)
    ax.text(.5,-.22,f'({chr(65+i)})',transform=ax.transAxes,ha='center',weight='bold')
export(fig,'Figure_binary_SHAP')

