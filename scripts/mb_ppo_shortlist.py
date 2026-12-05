"""Factor the trained joint proposal into shortlist construction and final prior weighting."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_natural_actor_ppo as trained
import mb_payoff_and_replacement as archived
import mb_partner_proposals as gate

actor=trained.study
data,league,inc=actor.data,actor.league,trained.inc
NAME="sketch5-mb-ppo-shortlist"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARMS=("incumbent","proposalshortlist","proposalprior","pairedreturnppo")
TARGET=actor.ARMS[1]
assert TARGET==ARMS[-1]


def lock():
    from itertools import groupby
    matrix=data.read(archived.OUT/"inputs.json")["matrix"]
    assert len(matrix)==256 and set(r["seed"] for r in matrix)==set(data.SEEDS)
    for _,rows in groupby(matrix,key=lambda r:r["index"]):
        a,b=rows
        assert (a["own"],a["foe"])==(b["foe"],b["own"]) and a["op"]==b["op"]
    refs=[Path(__file__),OUT/"protocol.md",actor.OUT/"inputs.json",archived.OUT/"selection.json",
          archived.OUT/"identity.json",archived.OUT/"inputs.json"]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,files={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def exact_scores(s,raw,view,new):
    q,ex=(actor.ctx.trained(s) if not new else
          (actor.frozen(s,TARGET,actor.UPDATES).head,actor.frozen(s,TARGET,actor.UPDATES).encoder))
    pairs,lp=actor.ctx.parent.ARCHIVED_DISTRIBUTION(actor.ei.policy(s,2),raw)
    mechanics=actor.ei.mechanics(view,pairs)
    phi=torch.from_numpy(mechanics.astype(np.float32))[None]
    values=q(actor.ctx.contextual(ex,raw["observation"]),raw["observation"],pairs[None],phi,ex)[0]
    return pairs,(lp+actor.ctx.BETA*values).log_softmax(0).numpy()+mechanics@actor.ei.fitted(s)


def policy(s,arm,own,foe,audit):
    if arm==ARMS[0] or arm==ARMS[3]:
        return trained.policy(s,arm,actor.UPDATES,own,foe,"searched")
    assert arm in (*ARMS[1:3],"identity")
    proposer=TARGET if arm==ARMS[1] else ARMS[0]
    want_new=arm==ARMS[2]
    base=trained.policy(s,proposer,actor.UPDATES,own,foe,"searched")
    def act(m,view,raw):
        def plan(*args):
            res=data.ORIGINAL_PLANNER(*args)
            pairs,scores=exact_scores(s,raw,view,want_new)
            assert torch.equal(pairs,res["pairs"])
            if res["ids"] is None:
                k=int(scores.argsort()[::-1][0]);action=pairs[k].tolist();kind="fallback"
            else:
                ix=res["ids"]
                gap=.025*(scores[ix]-scores[ix[0]])
                k=int(np.argmax(res["values"]+gap));action=pairs[ix[k]].tolist();kind="search"
            audit[kind]+=1;audit["changed_"+kind]+=int(action!=res["action"])
            if arm=="identity":assert action==res["action"]
            return dict(res,action=action)
        with patch.object(league,"plan",plan):return base(m,view,raw)
    return act


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


@torch.no_grad()
def game(t):
    r,a=t
    if path(r,a).exists():return
    audit={k:0 for k in ("search","fallback","changed_search","changed_fallback")}
    s,own,foe=r["seed"],r["own"],r["foe"]
    act=policy(s,a,own,foe,audit);m=data.Match();league.league_opponent(m,r["op"],own,foe)
    m.reset(own,foe,r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    while True:
        done,reward=m.step(act(m,m.view,data.batch_obs(m.obs())))
        if done:break
    digest=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    league.write_locked(path(r,a),dict(**r,arm=a,score=(1+reward)/2,lineup=m.lineup,opp_lineup=m.opponent.lineup,
                                 turns=m.battle.turn,digest=digest,audit=audit))


def parity(jobs):
    originals=data.read(archived.OUT/"identity.json")["games"]
    matrix=data.read(OUT/"inputs.json")["matrix"]
    by={(r["index"],r["direction"]):r for r in matrix}
    rows=[by[r["index"],r["direction"]] for r in originals]
    actor.pool(game,[(r,"identity") for r in rows],jobs)
    for r in originals:
        g=data.read(path(r,"identity"))
        assert g["digest"]==r["digest"] and (1+r["reward"])/2==g["score"]
        assert all(g[k]==r[k] for k in ("lineup","opp_lineup","turns","seed","sim"))
    league.write_locked(OUT/"parity.json",dict(fixtures=[data.read(path(r,"identity")) for r in rows]))
    print("matched",len(rows),"archived game transcripts",flush=True)


def select(jobs):
    matrix=data.read(OUT/"inputs.json")["matrix"]
    files=[OUT/"inputs.json",OUT/"parity.json",*[actor.ckpt(s,TARGET,actor.UPDATES) for s in data.SEEDS]]
    league.write_locked(OUT/"checkpoint-lock.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    pending=[(r,a) for r in matrix for a in ARMS[1:] if not path(r,a).exists()]
    rng=np.random.default_rng(874629);actor.pool(game,[pending[i] for i in rng.permutation(len(pending))],jobs)
    rows=[]
    for r in matrix:
        base=data.read(archived.path(r,ARMS[0]))
        new=[data.read(path(r,a)) for a in ARMS[1:]]
        assert all(all(g[k]==base[k] for k in (*r.keys(),"lineup","opp_lineup")) for g in new)
        rows.append(dict(**r,lineup=base["lineup"],opp_lineup=base["opp_lineup"],
                         scores=[base["outcome"],*[g["score"] for g in new]],audits=[g["audit"] for g in new]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    avg=np.zeros(4);boot=np.zeros((24000,4));rng=np.random.default_rng(874632);by_op={}
    for op,w in weights.items():
        ix=sorted({r["index"] for r in rows if r["op"]==op})
        x=np.array([np.mean([r["scores"] for r in rows if r["index"]==i],axis=0) for i in ix])
        by_op[op]=x.mean(0).tolist();avg+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    assert np.isclose(avg[0],data.read(archived.OUT/"selection.json")["scores"]["incumbent"])
    comps={}
    for name,c in (("shortlist",[-1,1,0,0]),("prior",[-1,0,1,0]),("both",[-1,0,0,1]),
                   ("shortlist_minus_both",[0,1,0,-1]),("prior_minus_both",[0,0,1,-1]),("interaction",[1,-1,-1,1])):
        comps[name]=dict(delta=avg@c,interval=np.quantile(boot@c,[.025,.975]).tolist())
    k=1+int(avg[2]>avg[1])
    selected=ARMS[k] if avg[k]-avg[0]>=.01 and avg[k]>=avg[3] else None
    scores=dict(zip(ARMS,avg.tolist()))
    league.write_locked(OUT/"selection.json",dict(scores=scores,by_opponent=by_op,paired=comps,selected=selected,fixtures=rows))
    print(scores,selected,flush=True)


def version(a,s):
    files=[OUT/"checkpoint-lock.json",OUT/"selection.json",actor.ckpt(s,TARGET,actor.UPDATES)]
    dest=OUT/"versions"/f"{a}-{s}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def play(t):
    a,task=t
    if a=="parent":return inc.ev.play(t)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(s,a,own,foe,{k:0 for k in ("search","fallback","changed_search","changed_fallback")})
    with patch.object(league,"battle_policy",factory):league.play(task)


def report():
    assert all(int((RUN/f"{k}.status").read_text())==0 for k in ("lock","parity","select","screen"))
    s,v=[data.read(OUT/f"{k}.json") for k in ("selection","verified")]
    names=("Incumbent for both decisions","Trained shortlist, incumbent final prior","Incumbent shortlist, trained final prior","Trained for both decisions")
    md=["# Where does the trained transformer help search?","","The shortlist determines which eight allied commands receive simulations. The final prior breaks close calls between their simulated values and chooses the move when search is unavailable. The four policies used the same 256 full games and matched native fours. Recombining the incumbent with its own prior reproduced ten complete archived transcripts.","",
    "| Use of the proposal PPO policy | Weighted win rate | Change vs incumbent, points [paired 95%] |","|---|---:|---:|"]
    for a,title,metric in zip(ARMS,names,(None,"shortlist","prior","both"),strict=True):
        d=s["paired"].get(metric);effect="Reference" if d is None else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        md.append(f"| {title} | {s['scores'][a]:.2%} | {effect} |")
    d=s["paired"]["interaction"]
    md+=["",f"The combined change minus the sum of the separate changes was {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]."]
    if v["screen"]:md+=["",f"The promoted mixed policy scored {v['screen']['weighted_score']:.2%} on the 640-game frozen league."]
    else:md+=["","Neither mixed policy met the threshold for league promotion."]
    if v["confirmation"]:md+=["",f"Independent confirmation scored {v['confirmation']['weighted_score']:.2%} over 1,280 games."]
    md+=["","[Protocol](protocol.md) · [Exact reciprocal assignments](inputs.json) · [All lineups and outcomes](selection.json) · [Frozen league fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("lock","parity","select","screen","report"))
    ap.add_argument("--jobs",type=int,default=27);x=ap.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if x.stage=="lock":lock()
    elif x.stage=="parity":parity(x.jobs)
    elif x.stage=="select":select(x.jobs)
    elif x.stage=="report":report()
    else:
        arm=data.read(OUT/"selection.json")["selected"]
        with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",arm),patch.object(gate,"play",play),patch.object(gate,"version",version):gate.screen(x.jobs)

