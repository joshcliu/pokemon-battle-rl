"""Check cross-fitted teachers and their actors against held-out paired native endings."""
import numpy as np
import torch

import mb_action_value_credit as study

s,data,league,OUT=study.s,study.data,study.league,study.OUT


@torch.no_grad()
def main():
    teachers=data.read(OUT/"critics.json")["models"]
    held=[r for r in data.read(s.OUT/"boards.json") if r["validation"]]
    outcomes={(r["index"],r["request"],r["draw"]):r for r in data.read(s.OUT/"returns.json")["rows"]}
    recs=[]
    for row in held:
        for kind,b in data.load_gzip(s.rootfile(row["index"]))["kept"].items():
            seed=row["seed"]
            ex=study.final.prepare(seed,b["frames"][seed],b["public"],b["win"])
            z=study.predictors([dict(example=ex)])
            pred=[]
            for k,arm in enumerate(study.ARMS):
                x,offset=z[k]
                prob=[]
                for m in teachers[arm]["folds"]:
                    w=np.array(m["weights"])
                    standardized=np.clip((x[0]-np.array(m["mean"]))/np.array(m["scale"]),-8,8)
                    prob.append(study.expit(offset[0]+w[0]+standardized@w[1:]))
                pred.append(np.mean(prob,axis=0))
            y=np.array([outcomes[row["index"],b["request"],j]["scores"] for j in range(6)])
            assert y.shape==(6,3)
            q=y.mean(0)
            # A state-only teacher is constant across actions; ties preserve incumbent at index zero.
            np.testing.assert_allclose(pred[0],np.full(3,pred[0][0]),atol=1e-9)
            choices=[0,int(np.argmax(pred[1])),*[int(study.learned(seed,a)([ex])[0].argmax()) for a in study.ARMS]]
            gains=[q[c]-q[0] for c in choices]
            raw=np.asarray(b["win"])
            errors=[np.mean(((v[1:]-v[0])-(q[1:]-q[0]))**2) for v in (raw,*pred)]
            recs.append(dict(kind=kind,index=row["index"],seed=seed,op=row["op"],own=row["own"],foe=row["foe"],
               actions=b["actions"],orders=b["orders"],truth=q.tolist(),predicted=[v.tolist() for v in pred],chosen=choices,
               metrics=[*gains,gains[3]-gains[2],*errors]))
    summary={}
    md=["# Can the learned credit identify a better joint command?","",
        "The held-out branch test has 48 roster-disjoint champion fixtures. Each supplies a uniform decision and a partner-sensitive decision under an earlier frozen proposer. For each of three legal joint orders, six native games to terminal give a matched estimate. The four cross-fitted action critics are averaged for this independent teacher diagnostic. The PPO actors score the same physical orders.","",
        "| Test positions | Greedy action critic vs incumbent, points [95%] | State-credit actor vs incumbent | Action-credit actor vs incumbent | Action-credit minus state-credit actor |","|---|---:|---:|---:|---:|"]
    for kind in ("uniform","targeted"):
        rng=np.random.default_rng(233621)
        point=np.zeros(8)
        boot=np.zeros((20000,8))
        for op in s.CHAMPIONS:
            x=np.array([r["metrics"] for r in recs if (r["kind"],r["op"])==(kind,op)])
            assert len(x)==24
            point+=.5*x.mean(0)
            boot+=.5*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        ci=np.quantile(boot,[.025,.975],axis=0)
        summary[kind]={k:dict(mean=point[i],interval=ci[:,i].tolist()) for i,k in enumerate(
            ("incumbent","teacher","state_actor","action_actor","action_minus_state","search_gap_mse","state_gap_mse","action_gap_mse"))}
        parts=[f"{100*point[i]:+.2f} [{100*ci[0,i]:+.2f}, {100*ci[1,i]:+.2f}]" for i in (1,2,3,4)]
        md.append("| "+kind.capitalize()+" | "+" | ".join(parts)+" |")
    md+=["","The branch continuation after the tested move uses the earlier frozen player. Its three proposed alternatives can differ from those encountered when the trained actor plays a full battle. The paired full-game evaluation remains the promotion test.","",
        "[Every physical move, forecast, terminal estimate and actor choice](held-credit.json) · [Full-game results](README.md)"]
    league.write_locked(OUT/"held-credit.json",dict(summary=summary,fixtures=recs))
    (OUT/"held-credit.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[4:9]),flush=True)


if __name__=="__main__":
    data.init()
    main()

