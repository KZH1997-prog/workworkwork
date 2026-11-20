"""Draw the study flow using the reported screening counts and analysis plan."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('results', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--preview', action='store_true', help='Also write a PNG preview')
args = parser.parse_args()
out = args.output
counts = json.loads((args.results/"landmark_counts.json").read_text())
out.mkdir(parents=True, exist_ok=True)
(out/'TIFF').mkdir(exist_ok=True)

plt.rcParams.update({'font.family': 'Times New Roman', 'svg.fonttype': 'none'})
width, height = 530, 475
fig = plt.figure(figsize=(width/72,height/72), facecolor='white')
ax = fig.add_axes((0,0,1,1), xlim=(0,width), ylim=(height,0))
ax.axis('off')
ink = '#142b3d'
muted = '#465b6b'
blue = ('#386d98','#e8f2fa','#f6faff')
teal = ('#326e67','#e6f4ef','#f5faf8')
indigo = ('#5b6091','#edecf8','#f8f8fc')
neutral = ('#78858d','#eef1f3','#f8f9fa')

def rounded(x,y,w,h,face,edge,lw=.75,r=5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                                facecolor=face,edgecolor=edge,linewidth=lw,zorder=2))

def text(x,y,value,*,size=11,color=ink,bold=False,ha='left'):
    ax.text(x,y,value,ha=ha,va='center',fontsize=size,color=color,
            fontweight='bold' if bold else 'normal',zorder=4)

def route(points,color=muted,ls='-',head=True):
    if len(points)>2:
        ax.plot(*zip(*points[:-1]),color=color,linewidth=.94,linestyle=ls,zorder=1,
                solid_capstyle='round',solid_joinstyle='round')
    start,end=points[-2:]
    if head:
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=9,
                                     shrinkA=0,shrinkB=0,color=color,linewidth=.94,
                                     linestyle=ls,zorder=3))
    else:
        ax.plot((start[0],end[0]),(start[1],end[1]),color=color,linewidth=.94,linestyle=ls,zorder=1)

def module(x,y,w,h,title,panel,palette):
    edge, tint, _=palette
    ax.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor='#c8d5df',linewidth=.85,zorder=0))
    rounded(x+6,y+6,w-12,23,tint,edge,r=4)
    text(x+13,y+17.5,title,size=13,bold=True,color=edge)
    text(x+w/2,y+h-9,panel,size=10.5,color=edge,ha='center',bold=True)

def card(x,y,w,h,title,detail=(),*,palette=blue,highlight=False):
    edge,tint,pale=palette
    rounded(x,y,w,h,tint if highlight else pale,edge,r=4)
    if not detail:
        text(x+w/2,y+h/2,title,size=11.6,bold=True,ha='center')
        return
    heading_y = y + (h-(14+12*len(detail)))/2 + 7
    text(x+w/2,heading_y,title,size=11.45,bold=True,ha='center')
    for i,line in enumerate(detail):
        text(x+w/2,heading_y+13+i*12,line,size=10.3,color=muted,ha='center')

def screening(x,y,w,title,count,detail,*,highlight=False):
    edge,tint,pale=blue
    rounded(x,y,w,31,tint if highlight else pale,edge,r=4)
    count_width=47
    rounded(x+w-count_width-4,y+5,count_width,21,'white',edge,lw=.6,r=4)
    text(x+w-count_width/2-4,y+15.5,f'n = {count}',size=11,color=edge,bold=True,ha='center')
    text(x+7,y+9.5,title,size=11.35,bold=True)
    text(x+7,y+22,detail,size=9.7,color=muted)

module(8,8,244,295,'Source cohort screening','(A)',blue)
module(278,8,244,295,'Longitudinal analysis cohorts','(B)',teal)
module(8,316,514,151,'Primary model comparison and validation','(C)',indigo)

screen_rows = [
    ('ADNI source roster',940,'New ADNI-GO / ADNI2 (baseline visit)'),
    ('First eligibility screen',810,'130 excluded'),
    ('Visit matching',732,'Clinical, cognitive, imaging (±180 days)'),
    ('Amyloid PET screen',731,'1 excluded at this step'),
    ('Biomarker availability',461,'NfL, p-tau181, CSF Aβ, PHS, APOE'),
    ('Final study cohort',189,'Follow-up diagnosis, 32 complete inputs'),
]
row_y=[46,85,124,163,202,241]
for i,((title,n,detail),y) in enumerate(zip(screen_rows,row_y)):
    screening(16,y,228,title,n,detail,highlight=i in (0,5))
    if i:
        route([(130,row_y[i-1]+31),(130,y)],blue[0])

route([(244,257),(264,257),(264,64),(287,64)],blue[0])
card(287,46,226,35,'Entry diagnosis (n = 189)',
     ('ADNI-GO n = 35  ·  ADNI2 n = 154',),palette=teal,highlight=True)
centres=[320,400,480]
route([(400,81),(400,89),(centres[0],89),(centres[0],99)],teal[0])
route([(400,89),(centres[2],89),(centres[2],99)],teal[0])
route([(400,89),(400,99)],teal[0])
for x,w,title,n,color in [(287,66,'MCI',147,teal),(360,80,'Normal cognition',37,neutral),(447,66,'Dementia',5,neutral)]:
    rounded(x,99,w,37,color[1] if color==teal else color[2],color[0],r=4)
    text(x+w/2,110,title,size=9.8 if n==37 else 11.3,bold=True,ha='center')
    text(x+w/2,124,f'n = {n}',size=10.5,color=color[0],ha='center')
route([(320,136),(320,168)],teal[0])
route([(320,150),(348,150)],teal[0],ls='--',head=False)
text(353,151,'1 undated dementia record',size=9.4,color=muted)
card(287,168,226,36,f"Timed plasma cohort (n = {counts['timed_plasma']})",
     (f"{counts['eligible_mri']} with an eligible MRI scan",),palette=teal)
route([(400,204),(400,228)],teal[0])
text(408,211,'1 without follow-up after MRI',size=8.3,color=muted)
text(408,221,'1 without an eligible FAQ score',size=8.3,color=muted)
card(287,228,226,48,f"Primary MRI landmark (n = {counts['n']})",
     (f"{counts['events']} events overall", f"{counts['events_3y']} events by three years"),
     palette=teal,highlight=True)
route([(513,254),(524,254),(524,306),(435,306),(435,316)],teal[0])

for x,w,title,detail in [
    (16,118,'Clinical',('RAVLT and FAQ',)),
    (143,117,'+ Plasma',('p-tau181 and NfL',)),
    (269,117,'+ MRI',('Hippocampus / ICV',)),
    (395,119,'+ PHS',('Polygenic hazard score',)),
]:
    card(x,349,w,36,title,detail,palette=indigo,highlight=True)
for a,b in [(134,143),(260,269),(386,395)]:
    route([(a,367),(b,367)],indigo[0])
text(267,395,'Each model fitted with and without CDR-SB',ha='center',bold=True,size=10.5)
card(16,409,244,36,'Repeated nested cross-validation',
     ('10 repeats of five outer folds  ·  four inner folds',),palette=indigo)
card(270,409,244,36,'Three-year performance',
     ('Out-of-fold estimates  ·  200 participant bootstraps',),palette=indigo)
route([(260,426),(270,426)],indigo[0])

stem='Figure_1_cohort_flow'
fig.savefig(out/f'{stem}.svg',metadata={'Date':None})
if args.preview:
    fig.savefig(out/f'{stem}.png',dpi=300)
fig.savefig(out/'TIFF'/f'{stem}.tiff',dpi=1200,pil_kwargs={'compression':'tiff_lzw'})
