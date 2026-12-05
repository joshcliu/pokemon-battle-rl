"""Evaluate coordinate averaging on the trained policy that actually chooses the final joint order."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_terminal_override as previous
from report_mb_belief_team_matrix import names

study = previous.study
s,data,league,parent = study.s,study.data,study.league,study.parent
mirror = parent.symmetry
NAME = "sketch5-mb-final-order-symmetry"
OUT,RUN = data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
ALLIES,BOTH = "alliedfinalorderppo","symmetricfinalorderppo"
ARMS = (*study.ARMS[:2],ALLIES,BOTH)


def lock():
    refs = [Path(__file__),OUT/"protocol.md",study.OUT/"inputs.json",Path(mirror.__file__),
            *[parent.ckpt(k,study.PPO,3) for k in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(matrix=data.read(study.OUT/"inputs.json")["matrix"],
                        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def policy(seed,arm,own,foe,audit):
    if arm in ARMS[:2]:return parent.policy(seed,arm,3,own,foe,audit)
    model = parent.frozen(seed,study.PPO,3)
    coords = ((True,False),) if arm==ALLIES else mirror.TRANSFORMS[1:]
    context = {}
    def score(examples,shared):
        assert len(examples)==1
        native,value = model(examples,shared)
        x = examples[0]
        pairs = torch.from_numpy(x["frame"]["pairs"].astype(np.int64))
        extra = []
        audit["final_choices"] = audit.get("final_choices",0)+1
        for ally,foe_flip in coords:
            view,raw = context["view"],context["raw"]
            v = mirror.mirrored_view(view,ally,foe_flip)
            ob = mirror.transformed(view,raw,ally,foe_flip)
            target = mirror.map_pairs(pairs,ally,foe_flip)
            assert torch.equal(mirror.map_pairs(target,ally,foe_flip),pairs)
            legal,lp = mirror.NATIVE(s.ei.policy(seed,2),ob)
            indices = {tuple(a):i for i,a in enumerate(legal.tolist())}
            if any(tuple(a) not in indices for a in target.tolist()):
                audit["unsupported"] = audit.get("unsupported",0)+1
                return native,value
            pick = [indices[tuple(a)] for a in target.tolist()]
            phi = s.ei.mechanics(v,target)
            base = np.asarray(lp[pick].numpy()+phi@s.ei.fitted(seed),np.float32)
            frame = dict(obs=ob["observation"][0].numpy(),pairs=target.numpy().astype(np.int16),
                         phi=phi.astype(np.float32),base=base)
            original = s.actor.frozen(seed,s.original.fit.TARGET,s.actor.UPDATES)([frame])[0][0].numpy().copy()
            extra.append(dict(x,frame=frame,frozen=original))
        res = model(extra,shared)[0]
        scores = torch.cat((native,res))
        avg = scores.logsumexp(0)-np.log(len(scores))
        torch.testing.assert_close(avg.exp().sum(),torch.tensor(1.),rtol=2e-5,atol=2e-5)
        audit["coordinate_disagreement"] = audit.get("coordinate_disagreement",0)+int(bool((scores.argmax(1)!=native.argmax(1)).any()))
        audit["changed_from_ppo"] = audit.get("changed_from_ppo",0)+int(int(avg.argmax())!=int(native.argmax()))
        return avg[None],value
    with patch.object(parent,"frozen",lambda *args:score):
        base = parent.policy(seed,study.PPO,3,own,foe,audit)
    def play(m,v,raw):
        context.update(view=v,raw=raw)
        return base(m,v,raw)
    return play


def path(r,arm):
    if arm in ARMS[:2]:return previous.path(r,arm)
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(task):
    runner = s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(task)


def games(jobs):
    schedule = data.read(OUT/"inputs.json")["matrix"]
    tasks = [(r,a) for a in ARMS[2:] for r in schedule if not path(r,a).exists()]
    perm = np.random.default_rng(361390).permutation(len(tasks))
    s.old.exp.pool(game,[tasks[i] for i in perm],jobs)


def select():
    p = previous.prior
    with patch.object(p,"OUT",OUT),patch.object(p,"ARMS",ARMS),patch.object(p,"path",path):
        p.select()


def version(arm,seed):
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    refs=[OUT/"inputs.json",OUT/"selection.json",parent.ckpt(seed,study.PPO,3)]
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return dest


def screen(jobs):
    with patch.object(previous,"OUT",OUT),patch.object(previous,"policy",policy),patch.object(previous,"version",version):
        previous.screen(jobs)


def report():
    assert all(int((RUN/(k+".status")).read_text())==0 for k in ("lock","games","select","screen"))
    sel=data.read(OUT/"selection.json")
    v=data.read(OUT/"verified.json")
    md=["# Should the final joint PPO policy average the active slots?","",
        "Each of the four seed-specific actors played the same 128 fixtures from native preview. For the two new policies we mapped the same three physical joint orders into the equivalent active-slot representations, scored them with the original PPO checkpoint, and averaged their probabilities. The number of battle simulations was fixed.","",
        "| Player | Full-game score | Change vs native shared PPO, points [paired 95%] | Different final orders / decisions | Any coordinate disagreement | Unsupported mappings |",
        "|---|---:|---:|---:|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,("Slot-averaged search","Original shared PPO","Average allied slots","Average allied and opposing slots"),strict=True)):
        diff=count=discord=unsupported="—"
        if i>=2:
            d=sel["paired"][a+"/"+study.PPO]
            lo,hi=d["interval"]
            diff=f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            audits=[r["audit"][i] for r in sel["fixtures"]]
            count=f"{sum(x.get('changed_from_ppo',0) for x in audits)} / {sum(x.get('final_choices',0) for x in audits)}"
            discord=str(sum(x.get("coordinate_disagreement",0) for x in audits))
            unsupported=str(sum(x.get("unsupported",0) for x in audits))
        md.append(f"| {title} | {sel['scores'][a]:.2%} | {diff} | {count} | {discord} | {unsupported} |")
    md+=["",f"Selected for the frozen league: {sel['selected'] or 'neither variant'}.",
         "",f"Frozen league score: {v['screen']['weighted_score']:.2%}." if v["screen"] else "",
         f"Independent confirmation: {v['confirmation']['weighted_score']:.2%}." if v["confirmation"] else "",
         "[Protocol](protocol.md) · [Exact team and four matrix](../sketch5-mb-terminal-override/team-matrix.md) · [Full paired results](selection.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=20)
    a=p.parse_args()
    data.init()
    RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="games":games(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

