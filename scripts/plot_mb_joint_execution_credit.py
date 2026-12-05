"""Plot paired differences without comparing absolute scores from different panels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import eval_mb_coupled_executed_moves as both
import eval_mb_executed_offer_distillation as architecture
import eval_mb_onpolicy_search_credit as training

OUT = both.data.ROOT / "results/sketch5-mb-seventy"


def main():
    p, a, c = training.study, architecture.study, both.study
    def effect(study, candidate, control):
        return study.data.read(study.OUT / "selection.json")["paired"][candidate+"/"+control]
    rows = [
        ("Joint training vs separate training", 128, effect(c, c.JOINT, c.SEPARATE)),
        ("Add the chooser to the joint proposer", 128, effect(c, c.JOINT, c.PROPOSE)),
        ("Add the proposer to the joint chooser", 128, effect(c, c.JOINT, c.CHOOSE)),
        ("Joint proposer alone vs original", 128, effect(c, c.PROPOSE, c.BASE)),
        ("Matched-outcome PPO vs terminal PPO", 256, effect(p, p.BRANCH, p.PG)),
        ("Fine-tuned transformer vs public features", 128, effect(a, a.DEEP, a.PUBLIC)),
    ]
    with plt.rc_context({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "font.family":"DejaVu Sans"}):
        fig, ax = plt.subplots(figsize=(10,4.6))
        fig.subplots_adjust(left=.39,right=.83,top=.81,bottom=.18)
        ax.axvline(0,color="#5a6470",linestyle="--",linewidth=1)
        extremes=[]
        for j, (label,n,stats) in enumerate(rows):
            v=100*stats["delta"]
            low, high=100*np.asarray(stats["interval"])
            extremes.extend([low, high])
            color="#115f69" if j<4 else "#794d86"
            ax.plot([low,high],[j,j],color=color,linewidth=2.2,solid_capstyle="round")
            ax.plot(v,j,"o",color=color,markersize=6)
            ax.text(1.025,j,f"{v:+.2f}  [{low:+.2f}, {high:+.2f}]",transform=ax.get_yaxis_transform(),
                    ha="left",va="center",fontsize=9,clip_on=False)
        reach=max(2.,np.ceil(max(abs(x) for x in extremes)/2)*2)
        ax.set(xlim=(-reach,reach),ylim=(len(rows)-.5,-.6),xlabel="Change in weighted full-game score (percentage points)")
        ax.set_yticks(range(len(rows)),[f"{label}  ({n})" for label,n,_ in rows])
        ax.tick_params(axis="y",length=0,pad=12)
        ax.grid(axis="x",color="#e2e6e8",linewidth=.65)
        ax.set_axisbelow(True)
        fig.text(.035,.94,"Where did joint training help?",fontsize=17,weight="bold")
        fig.text(.035,.87,"Paired 95% intervals resample reciprocal team pairings within opponent. Game counts appear in parentheses.",
                 fontsize=10,color="#42525b")
        fig.savefig(OUT/"joint-execution-effects.png",dpi=180,bbox_inches="tight",facecolor="white")
        plt.close(fig)


if __name__=="__main__":
    main()

