"""Plot the selector versus its fixed search control on the three matched panels."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

import mb_augmented_joint_actor as augmentation

study,data=augmentation.study,augmentation.data


def main():
    a=data.read(study.OUT/"selection.json")
    b=data.read(augmentation.OUT/"selection.json")
    frozen=data.read(study.OUT/"against-slot-average.json")
    verified=data.read(study.OUT/"verified.json")["screen"]
    ref=data.read(study.parent.symmetry.OUT/"verified.json")["screen"]
    arm=study.DEEP
    key=arm+"/"+study.FIXED
    rows=[]
    for title,source in (("Selection · 128 games",a),("New matchups · 128 games",b)):
        d=source["paired"][key]
        rows.append((title,source["scores"][study.FIXED],source["scores"][arm],d["delta"],d["interval"]))
    rows.append(("Frozen league · 640 games",ref["weighted_score"],verified["weighted_score"],frozen["weighted_delta"],frozen["paired_95_ci"]))
    dark,teal="#1b383d","#006f72"
    fig=plt.figure(figsize=(10.6,3.85),facecolor="white")
    fig.text(.035,.90,"When should PPO override search?",fontsize=20,weight="bold",color=dark)
    fig.text(.035,.81,"Change in weighted win rate for a learned selector over two joint Pokémon orders",fontsize=11,color="#4b5d61")
    ax=fig.add_axes([.34,.23,.40,.47])
    ax.axvline(0,color="#849395",lw=1.1)
    ax.set(xlim=(-4,9),ylim=(-.5,2.5),yticks=[],xticks=[-3,0,3,6,9])
    for side in ("left","right","top"):ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b9c4c3")
    ax.tick_params(axis="x",colors="#425457",length=3,labelsize=9)
    ax.set_xlabel("Percentage points vs fixed search",fontsize=10,color="#425457")
    for i,(title,base,score,d,(lo,hi)) in enumerate(rows):
        y=2-i;v=.23+.47*(y+.5)/3
        ax.hlines(y,100*lo,100*hi,color=teal,lw=2.7)
        ax.plot(100*d,y,"o",color=teal,ms=7)
        fig.text(.035,v,title,va="center",fontsize=12,color=dark,weight="bold" if i==2 else "normal")
        fig.text(.77,v,f"{base:.2%}  →  {score:.2%}",va="center",fontsize=12,color=dark)
    fig.text(.77,.73,"Search → selector",weight="bold",fontsize=10,color="#425457")
    fig.text(.035,.037,"Bars show paired 95% bootstrap intervals over roster pairs. All games started from native team preview.",fontsize=9,color="#4b5d61")
    fig.savefig(study.OUT/"selector-intervals.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":main()

