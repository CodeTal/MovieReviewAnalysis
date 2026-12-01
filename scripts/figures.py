"""Generate the stand-alone main-question figure used in the research report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "main"


def main():
    data = pd.read_csv(OUT / "divergence.csv").set_index(["variant", "metric"])
    order = [
        ("All coded reviews", "all_coded", "js_bits"),
        ("Review and sentence polarity agree", "concordant_sentence_sign", "js_bits"),
        ("At least four reviews per sign", "at_least_4_reviews_per_sign", "js_bits"),
        ("Review sign at 90% confidence", "review_confidence_90pct", "js_bits"),
        ("Two mentions per review, fixed", "at_least_2_coded_sentences", "fixed_two_js_bits"),
        ("One mention per review, fixed", "all_coded", "draw_mismatch"),
    ]
    fig, ax = plt.subplots(figsize=(7.3, 2.65))
    ax.axvline(0,color="#9aabae",linewidth=.95,linestyle="--",zorder=1)
    pos = np.arange(len(order))[::-1]
    for y, (_,variant,metric) in zip(pos,order):
        row = data.loc[variant,metric]
        color = "#146562" if variant=="all_coded" and metric=="js_bits" else "#50667b"
        ax.plot([row.ci_low,row.ci_high],[y,y],color=color,linewidth=2)
        ax.scatter([row.difference],[y],s=32,color=color,zorder=3)
    ax.set_yticks(pos, labels=[q[0] for q in order],fontsize=9)
    ax.tick_params(axis="both",length=0,pad=6,labelcolor="#263f49")
    ax.set_xlabel("Difference in divergence (negative minus positive), bits",fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x",color="#e2e7e6",linewidth=.55)
    ax.set_ylim(-.5,len(order)-.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.34,right=.98,top=.97,bottom=.22)
    fig.savefig(OUT/"divergence.png",dpi=230,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)


if __name__=="__main__":
    main()
