"""Plot three-year AUC and paired increments for the MRI-landmark models."""

import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from landmark_models import LEVELS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path)
parser.add_argument("figures", type=Path)
parser.add_argument("--preview", type=Path)
args = parser.parse_args()
(args.figures/"TIFF").mkdir(parents=True, exist_ok=True)
if args.preview:
    args.preview.mkdir(parents=True, exist_ok=True)

for name in set(subprocess.check_output(['fc-list','-f','%{file}\n','Times New Roman'],text=True).splitlines()):
    font_manager.fontManager.addfont(name)
assert font_manager.findfont('Times New Roman',fallback_to_default=False)
plt.rcParams.update({"font.family":"Times New Roman","font.size":12,
                     "svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False})
intervals = pd.read_csv(args.results/"landmark_intervals.csv").query("metric == 'AUC'").set_index("model")
paired = pd.read_csv(args.results/"landmark_contrasts.csv").query("metric == 'AUC'").set_index(["target","reference"])
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.15))
fig.subplots_adjust(left=.135,right=.98,bottom=.26,top=.80,wspace=.64)

def mark(axis, row, y, color, marker):
    axis.hlines(y, row.lo, row.hi, color=color, linewidth=1.3)
    axis.vlines([row.lo,row.hi],y-.045,y+.045,color=color,linewidth=1)
    axis.plot(row.estimate,y,marker=marker,color=color,markersize=5.5)

groups = [("No CDR-SB", "#37688e", "o", .15),
          ("With CDR-SB", "#955c3e", "s", -.15)]
for label, color, marker, offset in groups:
    for y, stage in enumerate(LEVELS[::-1]):
        mark(axes[0], intervals.loc[f"{stage} | {label}"], y+offset, color, marker)
    for y, idx in zip((2,1,0), range(1,len(LEVELS))):
        target, ref = LEVELS[idx], LEVELS[idx-1]
        mark(axes[1], paired.loc[(f"{target} | {label}",f"{ref} | {label}")],
             y+offset, color, marker)
    axes[0].plot([],[],color=color,marker=marker,linestyle="None",label=label)
axes[0].set(yticks=range(4),yticklabels=LEVELS[::-1],ylim=(-.5,3.5),xlabel="Three-year AUC")
axes[1].set(yticks=range(3),yticklabels=["Add PHS","Add MRI","Add plasma"],
            ylim=(-.5,2.5),xlabel="Paired difference in three-year AUC")
axes[1].axvline(0,color="#777777",linewidth=.85,linestyle="--",zorder=0)
for index, axis in enumerate(axes):
    axis.tick_params(axis="y",length=0)
    axis.text(.5,-.37,f"({chr(65+index)})",transform=axis.transAxes,
              ha="center",va="top",fontweight="bold")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
           frameon=False, bbox_to_anchor=(.55,.98))
stem = "Figure_2_primary_auc"
fig.savefig(args.figures/f"{stem}.svg",metadata={"Date":None})
fig.savefig(args.figures/"TIFF"/f"{stem}.tiff",dpi=1200,pil_kwargs={"compression":"tiff_lzw"})
if args.preview:
    fig.savefig(args.preview/f"{stem}.png",dpi=260)
