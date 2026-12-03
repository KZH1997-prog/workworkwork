"""Draw the six-stage source screen and the fixed-landmark analysis cohorts."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pandas as pd
from subprocess import check_output

results, folder = map(Path, sys.argv[1:3])
(folder/'TIFF').mkdir(parents=True, exist_ok=True)
(folder/'preview').mkdir(exist_ok=True)
for name in set(check_output(['fc-list','-f','%{file}\n','Times New Roman'],text=True).splitlines()):
    font_manager.fontManager.addfont(name)
plt.rcParams.update({'font.family':'Times New Roman','svg.fonttype':'none','font.size':10.8})
counts = json.loads((results/'landmark_counts.json').read_text())
checks=json.loads((results/'screening_checks.json').read_text())
second = json.loads((results/'secondary_counts.json').read_text())
source = pd.read_excel('input/model222.xlsx')
steps = checks['reconstructed_source_screen_counts']
assert source.ID.is_unique and len(source) == steps[-1]
d = source['入组当次诊断'].value_counts()
colors=['#275682','#2f6459','#554d7a','#83503b']
fig = plt.figure(figsize=(8.65,8.5), facecolor='white')
ax=fig.add_axes([0,0,1,1]); ax.set(xlim=(0,640),ylim=(630,0)); ax.axis('off')
def rect(x,y,w,h,edge,face,r=5,lw=1):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                                   fc=face,ec=edge,lw=lw,zorder=2))
def text(x,y,s, size=10.8,c='#1c2e3a',bold=False,ha='left'):
    ax.text(x,y,s,fontsize=size,va='center',ha=ha,c=c,weight='bold' if bold else 'normal',zorder=3)
def module(x,y,w,h,title,i):
    rect(x,y,w,h,'#bccbd4','#ffffff')
    rect(x+6,y+6,w-12,25,colors[i],'#f3f7f9')
    text(x+14,y+19,title,13,colors[i],True)
    text(x+w/2,y+h-11,'('+chr(65+i)+')',11,colors[i],True,'center')
def box(x,y,w,h,label,detail,i, emphasis=False):
    rect(x,y,w,h,colors[i], '#e8f0f4' if emphasis else '#f8fafb')
    if detail:
        text(x+w/2,y+h*.33,label,11,colors[i],True,'center')
        text(x+w/2,y+h*.72,detail,9.7,'#364755',False,'center')
    else: text(x+w/2,y+h*.5,label,10.4,colors[i],True,'center')
def arrow(x,y,xx,yy):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>', mutation_scale=7, lw=1, color='#607681',
                                 shrinkA=.7, shrinkB=.7, zorder=2.5))
module(8,8,307,377,'ADNI-GO and ADNI2 source screen',0)
module(325,8,307,377,'Selection of the primary cohort',1)
module(8,397,307,225,'Predictor sets at the MRI landmark',2)
module(325,397,307,225,'Eligibility sensitivity analyses',3)
stages=[
    ('ADNI-GO or ADNI2 records','Unique participants'),
    ('New entrants','REGISTRY baseline enrolment'),
    ('Clinical, cognitive and MRI screen','MMSE 26–30; global CDR 0 or 0.5; CDR-SB ≤2.5'),
    ('Positive amyloid PET','282 within 180 days and 2 PET exceptions'),
    ('Biofluid and genetic measurements','Dated NfL, p-tau181 and CSF Aβ; PHS and APOE'),
    ('Dated diagnostic follow-up','At least one valid follow-up after baseline')]
for i,(n,(name,detail)) in enumerate(zip(steps,stages)):
    y=52+i*51
    box(24,y,275,39,f'{name}  ·  {n:,}',detail,0,i==5)
    if i<5:
        arrow(161.5,y+39,161.5,y+51)
        text(176,y+45,f'{n-steps[i+1]:,} excluded',8.7,'#475963')
text(161.5,353,'ADNI exports and two documented PET exceptions',9.1,'#475963',False,'center')
box(346,52,265,38,f'Source cohort  ·  {len(source)}','First ADNI baseline',1)
ax.plot([478.5,478.5],[90,96],color='#607681',lw=1,zorder=2.5)
ax.plot([378.5,578.5],[96,96],color='#607681',lw=1,zorder=2.5)
for branch in (378.5,478.5,578.5):
    arrow(branch,96,branch,102)
box(341,102,75,32,f'Normal · {d.CN}','',1)
box(420,102,117,32,f'MCI · {d.MCI}','',1,True)
box(541,102,75,32,f'Dementia · {d.Dementia}','',1)
sub=[(counts['timed_plasma'],'Dated outcomes and plasma','One undated dementia diagnosis'),
     (counts['followup_after_landmark'],'Qualifying MRI and follow-up','26 without an eligible selected scan'),
     (counts['n'],'Complete primary predictors','One without eligible FAQ')]
y=145
for n,name,detail in sub:
    arrow(478.5,y-11,478.5,y)
    box(346,y,265,39,f'{name}  ·  {n}',detail,1,n==counts['n'])
    y+=50
arrow(478.5,284,478.5,295)
box(346,295,265,43,f'{counts["events"]} events overall  ·  {counts["events_3y"]} by year 3','MRI landmark: latest baseline, blood draw or scan',1,True)
panels=[('Clinical','Demographics, history, APOE, FAQ and RAVLT'),('Add plasma','p-tau181 and NfL'),
        ('Add MRI','Hippocampal volume / ICV'),('Add PHS','Polygenic hazard score')]
for i,(name,detail) in enumerate(panels):
    y=438+33*i
    box(24,y,275,29,name,detail,2,i==0)
    if i<3: arrow(161.5,y+29,161.5,y+33)
text(161.5,578,'With and without CDR-SB  ·  Identical validation folds',9.5,colors[2],True,'center')
text(161.5,591,'10 repeats of nested cross-validation',9.5,colors[2],False,'center')
exp=pd.read_csv(results/'secondary_expanded_performance.csv').iloc[0]
strict=pd.read_csv(results/'secondary_pet_known_performance.csv').iloc[0]
box(346,439,265,39,f'Expanded MCI cohort  ·  {int(exp.n)}','Includes 21 additional eligible participants',3)
arrow(478.5,478,478.5,491)
box(346,491,265,42,f'Comparison through the MRI predictor set','Identical specifications in the two cohorts',3)
arrow(478.5,533,478.5,546)
box(346,546,265,39,f'Positive PET by the landmark  ·  {int(strict.n)}',
    f'{int(strict.events_3y)} recorded dementia events by year 3',3)
name='Figure_1_cohort_flow'
fig.savefig(folder/(name+'.svg'),metadata={'Date':None})
fig.savefig(folder/'TIFF'/(name+'.tiff'),dpi=1200,pil_kwargs={'compression':'tiff_lzw'})
fig.savefig(folder/'preview'/(name+'.png'),dpi=190)

