import json
import sys
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

source = Path(sys.argv[1])
output = Path(sys.argv[2])
(output/"TIFF").mkdir(parents=True,exist_ok=True)
for font in set(subprocess.check_output(["fc-list","-f","%{file}\n","Times New Roman"],text=True).splitlines()):
    font_manager.fontManager.addfont(font)
assert font_manager.findfont("Times New Roman",fallback_to_default=False)
plt.rcParams.update({"font.family":"Times New Roman", "font.size":12,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.labelsize":12, "svg.fonttype":"none"})
colors = ["#375983","#007e77","#975337"]

def export(fig,name):
    fig.savefig(output/f"{name}.svg")
    fig.savefig(output/f"{name}.tiff",dpi=1200,pil_kwargs={"compression":"tiff_lzw"})
    (output/f"{name}.tiff").replace(output/"TIFF"/f"{name}.tiff")
    fig.savefig(output/f"{name}.png",dpi=250)
    plt.close(fig)

def distributions(d, label, prediction, weight=None):
    result = {}
    for key, group in d.groupby(label,sort=False):
        result[key]=[]
        for keys in (["repeat","fold"],["repeat"]):
            values=[]
            for _, part in group.groupby(keys,sort=True):
                w=part[weight] if weight else np.ones(len(part))
                assert part.loc[np.asarray(w)>0,"y"].nunique()==2
                values.append(roc_auc_score(part.y,part[prediction],sample_weight=w))
            assert len(values)==(50 if len(keys)==2 else 10)
            result[key].append(values)
    return result

long = pd.read_csv(source/"landmark_oof.csv")
binary = pd.read_csv(source/"binary_csf/oof_predictions.csv")
assert binary.RID.nunique() > 0
assert long.groupby(["repeat","model"]).size().eq(long.ID.nunique()).all()
assert binary.groupby(["repeat","feature_set","algorithm"]).size().eq(binary.RID.nunique()).all()
binary=binary.loc[binary.feature_set.eq("M6-CSF")]
levels = ["Clinical", "Plasma", "MRI", "PHS"]
longitudinal = distributions(long, "model", "prediction", "ipcw")
sets = [
    (longitudinal, [f"{stage} | {label}" for stage in levels], levels, label)
    for label in ["No CDR-SB", "With CDR-SB"]
]
sets.append((distributions(binary, "algorithm", "prob"),
             ["XGB","Ridge","Elastic"], ["XGBoost","Ridge","Elastic net"], "Binary label"))

fig, axes = plt.subplots(3, 2, figsize=(7.3, 7.9), sharey=True)
fig.subplots_adjust(left=.14, right=.98, bottom=.10, top=.94, wspace=.19, hspace=.56)
rng = np.random.default_rng(261116)
for row, (dist, keys, labels, group) in enumerate(sets):
    for col, ax in enumerate(axes[row]):
        palette = ["#356b96","#336d65","#745d94","#9a573a"]
        for pos, key, color in zip(range(1,len(keys)+1), keys, palette):
            values = dist[key][col]
            ax.boxplot(values,positions=[pos],widths=.52,showfliers=False,patch_artist=True,
                       boxprops={"facecolor":color,"alpha":.20,"edgecolor":color},
                       medianprops={"color":color,"linewidth":2},
                       whiskerprops={"color":color},capprops={"color":color})
            ax.scatter(pos+rng.uniform(-.19,.19,len(values)),values,color=color,
                       alpha=.48 if col==0 else .72,s=10 if col==0 else 16,linewidths=0,zorder=3)
        ax.axhline(.5,color="#777777",linewidth=.75,linestyle="--",zorder=0)
        ax.set(ylim=(.35,1.025),xlim=(.55,len(keys)+.45),xticks=range(1,len(keys)+1),
               xticklabels=labels,yticks=(.50,.75,1),
               title=(("Outer folds" if col==0 else "Complete repeats") + " · " + group))
        ax.set_yticklabels(["0.50","0.75","1.00"])
        if col==0:
            ax.set_ylabel("Three-year AUC" if row<2 else "Binary-label AUC")
        ax.text(.5,-.26,"("+chr(ord("A")+2*row+col)+")",transform=ax.transAxes,
                ha="center",va="top",fontweight="bold")
export(fig,"Figure_S3_validation_auc")

cohort = pd.read_csv(source/"landmark_cohort.csv", usecols=["time","event"])
assert len(cohort) == long.ID.nunique()
assert cohort.time.gt(0).all()
time=cohort.time.to_numpy()
event=cohort.event.to_numpy()
distinct=np.unique(time)
risk=np.array([(time>=t).sum() for t in distinct])
deaths=np.array([((time==t)&(event==1)).sum() for t in distinct])
s=np.cumprod(1-deaths/risk)
greenwood=np.cumsum(np.divide(deaths,risk*(risk-deaths),out=np.zeros(len(risk),float),where=(risk>deaths)))
valid=(s>0)&(s<1)
low=s.copy()
high=s.copy()
transformed=np.log(-np.log(s[valid]))
se=np.sqrt(greenwood[valid])/np.abs(np.log(s[valid]))
z=norm.ppf(.975)
low[valid]=np.exp(-np.exp(transformed+z*se))
high[valid]=np.exp(-np.exp(transformed-z*se))
followup_mask=distinct<=14.5
grid=np.r_[0,distinct[followup_mask],14.5]
def stepdata(y):
    return np.r_[1,y[followup_mask],y[followup_mask][-1]]
fig,(ax,table)=plt.subplots(2,1,figsize=(6.8,4.25),gridspec_kw={"height_ratios":[8.5,1]},sharex=True)
fig.subplots_adjust(left=.16,right=.97,bottom=.11,top=.97,hspace=.45)
ax.fill_between(grid,stepdata(low),stepdata(high),step="post",color=colors[0],alpha=.17,linewidth=0)
ax.step(grid,stepdata(s),where="post",color=colors[0],linewidth=1.8)
censored=time[(event==0)&(time<=14.5)]
ax.scatter(censored,s[np.searchsorted(distinct,censored)],marker="|",s=33,color=colors[0],linewidth=.8)
ax.set(xlim=(0,14.5),ylim=(0,1.04),yticks=np.arange(0,1.01,.2),ylabel="Probability of remaining free\nof recorded dementia")
ax.set_xlabel("Years after the measurement landmark")
ticks=np.arange(0,15,2)
table.set_xticks(ticks)
ax.tick_params(axis="x",labelbottom=True)
table.set_axis_off()
table.text(0,.90,"Number at risk",transform=table.transAxes,ha="left",va="center",fontweight="bold")
for t in ticks:
    table.text(t,.03,str((time>=t).sum()),ha="center",va="center",transform=table.get_xaxis_transform())
export(fig,"Figure_S4_dementia_free_survival")

time_all=cohort.time
timing={key:[round(float(v),4) for v in np.quantile(series,[.5,.25,.75,0,1])]
        for key,series in [("All",time_all),("Dementia recorded",cohort.loc[cohort.event.eq(1),"time"]),
                           ("No dementia recorded",cohort.loc[cohort.event.eq(0),"time"])]}
null=[]
for _,d in binary.loc[binary.algorithm.eq("Ridge")].groupby("repeat"):
    errors=[]
    for fld,part in d.groupby("fold"):
        baseline=d.loc[d.fold.ne(fld),"y"].mean()
        errors.extend((part.y-baseline)**2)
    null.append(np.mean(errors))
k=np.searchsorted(distinct,3,"right")-1
stats={"km3":[float(s[k]),float(low[k]),float(high[k])],"timing":timing,
       "null_brier":float(np.mean(null)),"risk":[int((time>=t).sum()) for t in ticks],
       "primary_repeat_auc":{key:float(np.mean(values[1])) for key,values in longitudinal.items()},
       "binary_repeat_auc":{key:float(np.mean(values[1])) for key,values in sets[-1][0].items()},
       "fold_ranges":[{key:[float(np.min(values[0])),float(np.max(values[0]))] for key,values in part[0].items() if key in part[1]} for part in sets]}
print(json.dumps(stats,indent=2))

