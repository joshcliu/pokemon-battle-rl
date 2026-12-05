"""Verify all four cells, compute paired estimates, and export replay evidence."""
from pathlib import Path
import json
import numpy as np
import mb_continuation_ablation as run

def fmt(p):
    return f"{100*p:+.1f}"

def name(slot):
    return slot[0] if slot else "empty"

def table(*items):
    return "| "+" | ".join(map(str,items))+" |"

def main():
    assert all((run.RUN/f"{s}.status").read_text().strip()=="0" for s in ("replays","hybrids","cases"))
    refs=run.references()
    modes=run.MODES
    all_rows=[]
    scores=np.zeros((4,8,4,2))
    times={m:[] for m in modes}
    for i in range(8):
        for j,s in enumerate(range(2,6)):
            for d in (0,1):
                base=refs[s,i,d,"heuristic"]
                for h,m in enumerate(modes):
                    r=refs[s,i,d,m] if m in ("heuristic","neural") else json.loads(run.filename(s,i,d,m).read_text())
                    assert all(base[k]==r[k] for k in ("seed","sim","side","own","foe","lineup","opp_lineup","opening_audit"))
                    scores[h,i,j,d]=(r["reward"]+1)/2
                    times[m].extend(t for t,w in zip(r["seconds"][1:],r["worlds"][1:]) if w>=2)
                    all_rows.append({k:r[k] for k in ("mode","seed","pair","direction","sim","side","own","foe","lineup","opp_lineup","reward","turns","opening_audit")})
    hh,nh,hn,nn=scores
    effects={"Carol with heuristic rival":nh-hh,"Carol with BC rival":nn-hn,"BC with heuristic learner":hn-hh,
             "BC with Carol":nn-nh,"Carol average":((nh-hh)+(nn-hn))/2,"BC average":((hn-hh)+(nn-nh))/2,
             "interaction":(nn-nh)-(hn-hh)}
    idx=np.random.default_rng(7920).integers(8,size=(20000,8))
    estimates={}
    for label,x in effects.items():
        boots=x.mean(axis=(1,2))[idx].mean(1)
        estimates[label]=[float(x.mean()),*np.quantile(boots,[.025,.975]).tolist()]
    out=run.OUT
    cases=[json.loads((run.RUN/"cases"/f"{s}-{i}-{d}.json").read_text()) for s,i,d in run.cases()]
    def alignment(c,m):
        a=c["choices"][m]["action"]
        return next((label for label in ("heuristic","neural") if a==c["choices"][label]["action"]),"other")
    metrics=dict(arms=modes,score=scores.mean(axis=(1,2,3)).tolist(),effects=estimates,per_pair=scores.sum(axis=(2,3)).T.tolist(),
                 per_seed=scores.sum(axis=(1,3)).T.tolist(),median_searched_s=[float(np.median(times[m])) for m in modes],
                 opening_disagreements=sum(c["turn"]==1 for c in cases),single_flips=sum(c["single_change_reward"]==c["neural_reward"] for c in cases),
                 alignments={m:{a:sum(alignment(c,m)==a for c in cases) for a in ("heuristic","neural","other")} for m in ("own","opponent")})
    run.dump(out/"summary.json",metrics)
    (out/"games.jsonl").write_text("".join(json.dumps(r)+"\n" for r in all_rows))
    (out/"first-disagreements.jsonl").write_text("".join(json.dumps(c)+"\n" for c in cases))
    import gzip
    with gzip.open(out/"replays.jsonl.gz","wt") as f:
        for s,i,d in run.cases():
            for m in ("heuristic","neural"):
                f.write(run.filename(s,i,d,m).read_text()+"\n")
    rows=["# Whose follow-up moves help?","",
          "All four planners played the same 64 full games against released BC on Sketch5. We reused both corrected endpoint arms and ran 128 new hybrid games. The actual team picker, battle actor, root candidate orders, opening world draws and checkpoint seeds were matched across all four arms.","",
          table("Our simulated policy","Simulated opponent","Wins","Median searched decision"),"|---|---|---:|---:|"]
    labels=[("Heuristic","Heuristic"),("Carol round 2","Heuristic"),("Heuristic","Released BC"),("Carol round 2","Released BC")]
    for k,(a,b) in enumerate(labels):
        rows.append(table(a,b,f"{int(scores[k].sum())}/64",f"{metrics['median_searched_s'][k]:.2f} s"))
    rows+=["","Intervals are paired 95% bootstrap intervals over eight roster pairs, conditional on four checkpoint seeds. Positive differences favor adding the specified neural policy.","",
           table("Change inside simulated turns two and three","Score difference","95% interval"),"|---|---:|---:|"]
    for label,(v,l,h) in estimates.items():rows.append(table(label,fmt(v)+" pp",fmt(l)+" to "+fmt(h)+" pp"))
    rows+=["","The highest score came from changing only the simulated opponent to BC, with two extra wins over heuristic search. The paired interval includes zero. Adding Carol’s actor to that configuration cost four wins. This makes BC opponent modeling a candidate for broader evaluation, with full heuristic search as the speed baseline.",""]
    rows+=["","## First disagreement in the 12 win reversals","",
           "The recorded histories match up to each decision, with timestamp metadata removed. Each alternative was rescored against exactly the same candidates and immediate leaves. The last column gives the result after forcing the neural planner’s first differing command and then resuming heuristic search for the rest of the game. Commands list the left and right Pokémon’s choices in order. Positive target indices 1 and 2 denote the opposing left and right slots.","",
           table("Our roster → BC roster","Seed / turn","Our active pair","Heuristic → neural command","Neural full game","Single change"),"|---|---:|---|---|---:|---:|"]
    for c in cases:
        rows.append(table(f"{c['own']} → {c['foe']}",f"{c['seed']} / {c['turn']}",", ".join(map(name,c["our_active"])),
                          c["choices"]["heuristic"]["order"]+" → "+c["choices"]["neural"]["order"],
                          "win" if c["neural_reward"]==1 else "loss","win" if c["single_change_reward"]==1 else "loss"))
    rows+=["",f"The first different action came on turn one in {metrics['opening_disagreements']}/12 cases. The single-command intervention reproduced the neural outcome in {metrics['single_flips']}/12. Each result is one seeded continuation. These 12 were selected because the endpoints disagreed on the winner.","",
           "## Exact team and seed matrix","",
           "Each row played both directions, once per checkpoint seed 2–5, with native BC preview on both sides. Columns give full-game wins.","",
           table("A ↔ B","Both heuristics","Carol only","BC only","Both neural"),"|---|---:|---:|---:|---:|"]
    for i in range(8):
        r=refs[2,i,0,"heuristic"]; rows.append(table(r["own"]+" ↔ "+r["foe"],*[f"{int(x)}/8" for x in metrics["per_pair"][i]]))
    rows+=["",table("Seed","Both heuristics","Carol only","BC only","Both neural"),"|---|---:|---:|---:|---:|"]
    for i,s in enumerate(range(2,6)):rows.append(table(s,*[f"{int(x)}/16" for x in metrics["per_seed"][i]]))
    rows+=["","## Two decisions worth watching","",
           "On MB23 against MB15, seed 5, Sinistcha used Rage Powder on turn two. Both Metagross’s Iron Head and Pelipper’s Weather Ball went into Sinistcha. Blaziken survived, and the single changed command turned the heuristic continuation into a win. In the other replay Sinistcha attacked and Blaziken fainted.","",
           "On MB439 against MB458, seed 5, Blastoise protected in both replays. Primarina could KO Tyranitar with Moonblast. The BC-only and fully neural searches targeted Sneasler instead, leaving both opposing Pokémon alive. Forcing that one target change and then resuming heuristic search turned the win into a loss. These two cases motivate separate redirection and target-selection tests on new positions."]
    rows+=["","[Protocol](protocol.md) · [Full game results](games.jsonl) · [First-decision scores and events](first-disagreements.jsonl) · [24 replay traces](replays.jsonl.gz)"]
    (out/"README.md").write_text("\n".join(rows)+"\n")
    print(json.dumps(metrics))

if __name__=="__main__":main()
