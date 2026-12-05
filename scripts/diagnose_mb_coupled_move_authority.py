"""Measure the learned conditional policy even when greedy decisions retain search."""
import numpy as np

import audit_mb_coupled_executed_moves as audit

study, data, league = audit.study, audit.data, audit.league


def probabilities(z):
    return np.exp(z-np.logaddexp.reduce(z,axis=-1,keepdims=True))


def summarize(rows):
    records=[]
    for r in rows:
        i=r["index"]
        b=data.load_gzip(study.board_path(i))
        target=data.read(study.target_path(i))
        assert b["digest"]==target["digest"]
        y=np.mean(target["draws"],axis=0)
        options=b["actions"]
        eligible=np.array([a!=c for a,c in options])
        can=eligible.any()
        heads=[]
        for arm in (study.SEPARATE,study.JOINT):
            wp,wc=study.parameters(arm,r["seed"])
            proposal=probabilities(study.old.LOG_PRIOR+b["p"]@wp)
            raw=b["c"]@wc
            cond=probabilities(study.KEEP+np.stack([np.zeros_like(raw),raw],axis=-1))[:,1]
            j=int(proposal.argmax())
            override=bool(eligible[j] and cond[j]>.5)
            neutral=bool(eligible[j] and raw[j]>0.)
            expected=float(proposal@((1-cond)*y[:,0]+cond*y[:,1]))
            heads.append(dict(slate=j,order=options[j][int(override)],override=override,may_override=bool(eligible[j]),
                 neutral=neutral,neutral_gain=y[j,int(neutral)]-y[j,int(override)],expected=expected,
                 reached_prob=float(cond[j]),outside_mass=float(proposal[1:].sum()),
                 mean_prob=float(cond[eligible].mean()) if can else None))
        s,j=heads
        records.append(dict(index=i,seed=r["seed"],op=r["op"],own=r["own"],foe=r["foe"],signal=bool((np.ptp(y,axis=1)[eligible]>0).any()),
            eligible=bool(can),same_order=s["order"]==j["order"],same_slate=s["slate"]==j["slate"],
            soft_delta=j["expected"]-s["expected"],neutral_gain=j["neutral_gain"],separate=s,joint=j))
    w=data.read(league.OUT/"weights.json")["weights"]
    keys=("soft_delta","neutral_gain")
    point=np.zeros(2);rng=np.random.default_rng(824316);boot=np.zeros((16000,2))
    for op,weight in w.items():
        x=np.asarray([[v[k] for k in keys] for v in records if v["op"]==op])
        point+=weight*x.mean(0)
        boot+=weight*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    stats={k:dict(mean=point[i],ci=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,k in enumerate(keys)}
    return dict(records=records,stats=stats)


def main():
    sets={"Fitting":data.read(study.OUT/"inputs.json")["training"],"Held":data.read(study.OUT/"held-turn-inputs.json")["fixtures"]}
    outputs={k:summarize(v) for k,v in sets.items()}
    md=["# Why did or didn’t the conditional head change the final move?", "",
        "The fitted weights and native return labels are fixed. Greedy play overrides search when the learned probability exceeds 0.5, starting from a 0.30 prior. Soft policy evaluation integrates the learned proposer and chooser probabilities over every measured outcome on the board.", "",
        "| Boards | Number | Any shortlist permitted an override | Nonzero mean terminal difference on any eligible shortlist | Jointly chosen shortlist permitted an override | Greedy overrides | Neutral-prior overrides | Joint and separate picked the same physical move |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,d in outputs.items():
        rows=d["records"]
        tally=[len(rows),sum(v["eligible"] for v in rows),sum(v["signal"] for v in rows),sum(v["joint"]["may_override"] for v in rows),
               sum(v["joint"]["override"] for v in rows),sum(v["joint"]["neutral"] for v in rows),sum(v["same_order"] for v in rows)]
        md.append("| "+" | ".join([name,*map(str,tally)])+" |")
    md+=["","| Held-board comparison | Weighted terminal difference, points [95%] |","|---|---:|"]
    for k,title in (("soft_delta","Sample both jointly trained heads vs both separately trained heads"),("neutral_gain","Greedy chooser with 0.50 initial override prior vs deployed 0.30 prior")):
        st=outputs["Held"]["stats"][k];lo,hi=st["ci"]
        md.append(f"| {title} | {100*st['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    md+=["","The neutral-prior comparison is an exploratory decoding diagnostic proposed after seeing the held-turn result. It uses the original joint proposer's fitted shortlist for each board in this experiment. It had no role in full-game selection. [Full-game factorial](README.md) · [Preselected held-turn interventions](held-turns.md)"]
    league.write_locked(study.OUT/"authority.json",outputs)
    (study.OUT/"authority.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    main()

