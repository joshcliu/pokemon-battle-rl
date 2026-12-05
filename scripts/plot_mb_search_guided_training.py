"""Plot paired attribution and official league scores from the completed experiment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mb_search_guided_heads as study


def main():
    out=study.OUT
    first=study.data.read(study.heads.OUT/"selection.json")["paired"]
    second=study.data.read(out/"selection.json")["paired"]
    credit=study.data.read(out/"proposer-credit.json")["paired"]
    v=study.data.read(out/"verified.json")
    rows=[
        ("Learned final chooser",first["independentshortlistchoice/independentshortlistonly"]),
        ("Joint vs. separate, both choose",first["coupledshortlistchoice/independentshortlistchoice"]),
        ("Joint vs. separate, search chooses",second["jointproposerwithsearch/replicatedseparateproposer"]),
        ("Same contrast, frozen league",dict(delta=credit["weighted_delta"],interval=credit["paired_95_ci"]))]
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.75),gridspec_kw={"width_ratios":[1.55,1]})
    fig.subplots_adjust(left=.235,right=.98,top=.83,bottom=.21,wspace=.60)
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=7)
        ax.grid(axis="x",color="#e3e8eb",lw=.8)
        ax.set_axisbelow(True)
    ax=axes[0]
    ax.axvline(0,color="#53606d",lw=1)
    for i,(name,d) in enumerate(rows):
        p=100*d["delta"];lo,hi=100*np.array(d["interval"]);y=3-i
        ax.errorbar(p,y,xerr=[[p-lo],[hi-p]],fmt="o",color="#256e76",capsize=3,lw=1.7)
    ax.set_yticks([3,2,1,0],[name for name,_ in rows],fontsize=9)
    ax.set_ylim(-.6,3.6);ax.set_xlabel("Paired change in weighted win rate (points)",fontsize=9)
    ax.set_title("Changing who chooses the move",loc="left",fontweight="bold",fontsize=12)
    ax=axes[1]
    ax.axvline(70,color="#a45530",ls="--",lw=1.2)
    labels=[]
    for i,(key,label) in enumerate((("screen","Frozen 640"),("confirmation","Independent 1,280"))):
        r=v[key]
        if not r:continue
        p=100*r["weighted_score"];lo,hi=100*np.array(r["interval"]);y=1-i
        ax.errorbar(p,y,xerr=[[p-lo],[hi-p]],fmt="o",color="#294367",capsize=3,lw=1.7)
        ax.annotate(f"{p:.2f}%",(p,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=9)
        labels.append((y,label))
    ax.set_yticks([a for a,_ in labels],[b for _,b in labels],fontsize=9)
    ax.set_ylim(-.60,1.65);ax.set_xlabel("Weighted win rate (%)",fontsize=9)
    ax.set_title("Joint proposer with search",loc="left",fontweight="bold",fontsize=12)
    fig.text(.018,.032,"Bars show 95% roster-pair bootstrap intervals. The dashed line marks the 70% benchmark target.",fontsize=8,color="#45545c")
    fig.savefig(out/"joint-training.png",dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":main()

