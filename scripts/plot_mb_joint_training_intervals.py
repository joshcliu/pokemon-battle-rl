"""Plot paired full-game effects across the three panels and the training ablations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mb_action_value_credit as credit
import mb_joint_actor_replication as replication
import mb_actor_first_joint_ppo as projection
import mb_onpolicy_final_critic as joint

data=joint.data


def read(folder):
    return data.read(folder/"selection.json")


def contrast(folder,left,right):
    return read(folder)["paired"][left+"/"+right]


def main():
    rep=read(replication.OUT)["panels"]
    first=[("First panel · 128",rep["original"]),("Second panel · 128",rep["gradient_control"]),
           ("Independent replication · 256",rep["replication"]),("All three panels · 512",rep["pooled"])]
    other=[("Partner-sensitive vs. uniform turns",contrast(joint.s.OUT,joint.s.TARGETED,joint.s.UNIFORM)),
           ("Shared vs. detached critic",contrast(joint.OUT,joint.ARMS[1],joint.ARMS[0])),
           ("Projected vs. capped gradient",contrast(projection.OUT,projection.PROJECT,projection.CAP)),
           ("Action-value vs. state-value credit",contrast(credit.OUT,credit.ACTION,credit.STATE))]
    fig=plt.figure(figsize=(11,6.7),facecolor="white")
    fig.text(.045,.955,"Joint training and full-game win rate",fontsize=22,weight="bold",color="#162e35")
    fig.text(.045,.906,"Paired differences in weighted score. Points to the right of zero favor the first policy.",fontsize=11,color="#425b60")
    fig.text(.045,.82,"Joint PPO versus the fixed slot-averaged player",weight="bold",fontsize=13,color="#162e35")
    fig.text(.045,.45,"Training ablations on matched 128-game panels",weight="bold",fontsize=13,color="#162e35")
    color="#18766b"
    for group,bottom in ((first,.545),(other,.175)):
        ax=fig.add_axes([.415,bottom,.329,.236],facecolor="white")
        ax.axvline(0,color="#566c70",lw=1.1)
        ax.set_xlim(-13,13)
        ax.set_ylim(-.5,3.5)
        for i,(label,r) in enumerate(group):
            y=3-i
            pt=100*r["delta"]
            low,high=[100*v for v in r["interval"]]
            tone="#163f4b" if group is first and i==3 else color
            if i in (0,2):ax.axhspan(y-.48,y+.48,facecolor="#f3f7f6",zorder=0)
            ax.plot([low,high],[y,y],color=tone,lw=2.3,solid_capstyle="round")
            ax.plot([pt],[y],marker="o",markersize=6.5,color=tone)
            yp=bottom+.236*(y+.5)/4
            fig.text(.064,yp,label,va="center",fontsize=10.4,
                     weight="bold" if group is first and i==3 else "normal",color="#243b3f")
            fig.text(.78,yp,f"{pt:+.2f}  [{low:+.2f}, {high:+.2f}]",va="center",fontsize=10.4,color=tone)
        ax.set_yticks([])
        ax.set_xticks([-10,-5,0,5,10])
        ax.tick_params(axis="x",colors="#55686c",length=3,labelsize=9)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#bccbc9")
    fig.text(.78,.82,"Difference [95% interval]",fontsize=10,weight="bold",color="#425b60")
    fig.text(.58,.102,"Percentage points",ha="center",fontsize=10,color="#425b60")
    fig.text(.045,.038,"Four checkpoint seeds. Intervals resample reciprocal team pairs within opponent. "
             "The 640-game frozen league is a separate evaluation.",fontsize=9.3,color="#52686b")
    dest=data.ROOT/"results/sketch5-mb-seventy/joint-training-intervals.png"
    fig.savefig(dest,dpi=170,facecolor="white")
    plt.close(fig)
    print(dest,flush=True)


if __name__=="__main__":
    main()

