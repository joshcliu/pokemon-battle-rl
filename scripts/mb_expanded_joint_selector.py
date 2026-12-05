"""Fit a public chooser and its shortlist proposer on a shared terminal-payoff table."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_joint_selector_menu as pilot

p, data, league, s = pilot.p, pilot.data, pilot.league, pilot.s
NAME = "sketch5-mb-expanded-joint-selector"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
BASE = p.BASE
SEP, PROPOSE, CHOOSE, JOINT = ("expandedseparateheads", "expandedproposeronly",
                                "expandedchooseronly", "expandedjointheads")
ARMS = BASE, SEP, PROPOSE, CHOOSE, JOINT
DRAWS = range(72,76)


def lock():
    assert data.read(pilot.OUT/"decision.json")["proceed"]
    source = data.read(p.broad.OUT/"inputs.json")
    rows = []
    for k in data.SEEDS:
        for op in league.OPPONENTS:
            pool = sorted((r for r in source["training"] if r["seed"] == k and r["op"] == op),
                          key=lambda r: s.digest("expanded-joint-fit", r["index"]))
            rows.extend(pool[:10 if op in league.OLD else 4])
    assert len(rows) == 128
    used = {tuple(sorted((r["own"],r["foe"]))) for r in data.read(pilot.OUT/"inputs.json")["fixtures"]}
    assert all(tuple(sorted((r["own"],r["foe"]))) not in used for r in rows)
    with patch.object(p, "OUT", OUT):
        matrix, fresh = p.validation_matrix(source["matrix"])
    matrix = [dict(r, sim=2028060000+r["index"]*43+r["direction"]) for r in matrix]
    def key(r):
        return r["seed"], r["op"], tuple(sorted((r["own"],r["foe"])))
    prior_matrix = data.read(p.OUT/"inputs.json")["matrix"]
    assert {key(r) for r in matrix}.isdisjoint({key(r) for r in prior_matrix})
    assert all(r["sim"] < 2**31 for r in matrix)
    files = [OUT/"protocol.md", Path(__file__), data.ROOT/"scripts/eval_mb_expanded_joint_selector.py",
             pilot.OUT/"decision.json", p.OUT/"inputs.json", p.broad.OUT/"inputs.json", Path(p.previous.__file__),
             *[p.broad.fit_board(r["index"]) for r in rows]]
    league.write_locked(OUT/"inputs.json", dict(training=rows, matrix=matrix, new_pairs=fresh,
        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))


def rootfile(i):
    return RUN/"boards"/f"{i}.pkl.gz"


def drawpath(i,d):
    return RUN/"draws"/f"{i}-{d}.json"


def modelpath(arm):
    return OUT/"models"/(arm+".json")


def physical_prior(actions):
    lookup = {}
    for i, a in enumerate(actions):
        lookup.setdefault(tuple(a), i)
    prior = np.zeros(len(actions), np.float32)
    ids = list(lookup.values())
    prior[0] = .7 if len(ids) > 1 else 1.
    if len(ids)>1:
        prior[ids[1:]] = .3/(len(ids)-1)
    return prior


@torch.no_grad()
def observe(player, m, view, raw, forced=None):
    captured = {}
    native = p.previous.native
    plan = native.NATIVE_PLAN

    def capture(*args):
        result = plan(*args)
        if result["ids"] is not None:
            captured.update(actions=[result["pairs"][i].tolist() for i in result["ids"]],
                            values=np.asarray(result["values"]))
        return result

    with patch.object(native, "NATIVE_PLAN", capture):
        fallback, packet = player.play(m, view, raw, force=forced)
    if packet is None or not captured:
        return fallback, None
    offered = captured["actions"]
    assert len(offered) == 8 and len(set(map(tuple,offered))) == 8
    # An incumbent safety rule can retain a legal move outside the searched eight.
    # Include it as the reference in the neural features, without spending another world.
    distinct = offered if fallback in offered else [*offered, fallback]
    frame = s.actor.frame(player.seed, {k:t[0].numpy() for k,t in raw.items()}, view, only=distinct)
    logits = s.actor.frozen(player.seed,s.original.fit.TARGET,s.actor.UPDATES)([frame])[0][0].numpy()
    actor_pick = offered[int(logits[:len(offered)].argmax())]
    cand = [i for i,a in enumerate(offered) if a != fallback]
    runner = offered[max(cand,key=captured["values"].__getitem__)] if cand else fallback
    actions = [fallback, packet["actions"][1], actor_pick, runner]
    idx = [distinct.index(a) for a in actions]
    phase = min(view.turn, 12)/6.-1.
    phi = s.ei.mechanics(view, torch.tensor(actions)).astype(np.float32).clip(-3,3)
    gap = phi-phi[:1]
    actor_gap = np.clip(logits[idx]-logits[idx[0]],-4,4)/2
    values = list(captured["values"])+[.5]
    forecast = np.clip(10*(np.array([values[j] for j in idx])-values[idx[0]]),-3,3)
    mark = np.array([[float(a==src) for src in actions[1:]] for a in actions])
    x = np.column_stack((gap, gap*phase, actor_gap, forecast, actor_gap*phase, forecast*phase,
                         np.full(4,float(fallback in offered)), mark, np.ones(4))).astype(np.float32)
    x[0] = 0.
    return fallback, dict(actions=actions, p=packet["p"], features=x, prior=physical_prior(actions))


def root(row):
    i, k = row["index"], row["seed"]
    b = p.source_board(i)
    archive = data.load_gzip(p.broad.fit_board(i))
    m = data.Match(independent=True)
    try:
        league.league_opponent(m,row["op"],row["own"],row["foe"])
        m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(row["lineup"],row["opp_lineup"])
        for step in b["prefix"]:
            m.battle.step(step["choices"])
        assert data.old.digest(m.obs()) == archive["digest"] == b["digest"]
        player = p.previous.Player(k,row["own"],row["foe"],BASE,{})
        results=[]
        for j in range(3):
            with torch.random.fork_rng(devices=[]):
                _, packet = observe(player,m,m.view,data.batch_obs(m.obs()),j)
            assert packet and packet["actions"][:2] == archive["actions"][j]
            np.testing.assert_allclose(packet["p"],archive["p"],rtol=1e-5,atol=1e-5)
            results.append(packet)
        data.save_gzip(rootfile(i),dict(digest=b["digest"], p=archive["p"],
            actions=[z["actions"] for z in results], features=np.stack([z["features"] for z in results]),
            prior=np.stack([z["prior"] for z in results])))
    finally:
        m.battle.close()


# Bind the original root loader before temporarily substituting the expanded menus.
original_board = p.source_board


def expanded_board(i):
    return dict(original_board(i), actions=data.load_gzip(rootfile(i))["actions"])


class Incumbent:
    def __init__(self, k, mode, u, own, foe, audit):
        assert mode==p.pilot.old.BRANCH and u==0
        self.policy = p.policy(k,BASE,own,foe,audit)

    def act(self,m,view,obs):
        return self.policy(m,view,obs),None


def collect(task):
    with (patch.object(p,"source_board",expanded_board),patch.object(p,"drawpath",drawpath),
          patch.object(p.pilot.old,"Player",Incumbent)):
        p.run_draw(task)


def prepare(stage,jobs):
    rows = data.read(OUT/"inputs.json")["training"]
    if stage=="roots":
        s.old.exp.pool(root,[r for r in rows if not rootfile(r["index"]).exists()],jobs)
        assert all(rootfile(r["index"]).exists() for r in rows)
        return
    todo = [(r,d) for r in rows for d in DRAWS if not drawpath(r["index"],d).exists()]
    rng = np.random.default_rng(6845369)
    s.old.exp.pool(collect,[todo[j] for j in rng.permutation(len(todo))],jobs)
    total = 0
    for r in rows:
        i = r["index"]
        b = data.load_gzip(rootfile(i))
        for d in DRAWS:
            rec = data.read(drawpath(i,d))
            assert (rec["index"],rec["draw"],rec["digest"]) == (i,d,b["digest"])
            by_move = {}
            for actions, scores in zip(b["actions"],rec["scores"],strict=True):
                for move, score in zip(actions,scores,strict=True):
                    assert by_move.setdefault(tuple(move),score)==score
            assert len(by_move)==rec["games"]
            total += len(by_move)
    league.write_locked(OUT/"training-counts.json",dict(boards=len(rows), draws_per_move=len(DRAWS), native_endings=total))


def fit():
    cfg=data.read(OUT/"inputs.json")
    rows=cfg["training"]
    boards=[data.load_gzip(rootfile(r["index"])) for r in rows]
    tensor=lambda vals: torch.as_tensor(np.asarray(vals),dtype=torch.float32)
    prop=tensor([b["p"] for b in boards])
    feat=tensor([b["features"] for b in boards])
    prior=tensor([b["prior"] for b in boards])
    logprior=torch.where(prior>0,prior.clamp_min(1e-20).log(),-1e5)
    fixed=tensor(p.pilot.old.LOG_PRIOR)
    q=tensor([np.mean([data.read(drawpath(r["index"],d))["scores"] for d in DRAWS],axis=0) for r in rows])
    q=q-q[:,0,0,None,None]
    weights=data.read(league.OUT/"weights.json")["weights"]
    w=tensor([weights[r["op"]]/(len(data.SEEDS)*sum(z["op"]==r["op"] and z["seed"]==r["seed"] for z in rows)) for r in rows])
    np.testing.assert_allclose(float(w.sum()),1.,atol=1e-6)
    for arm in (SEP,JOINT):
        a=torch.zeros(prop.shape[-1],requires_grad=True)
        b=torch.zeros(feat.shape[-1],requires_grad=True)
        opt=torch.optim.Adam([a,b],lr=.015)
        for _ in range(40):
            lp=(fixed+prop@a).log_softmax(-1)
            lc=(logprior+feat@b).log_softmax(-1)
            prob,cond=lp.exp(),lc.exp()
            if arm==JOINT:
                expected=(prob[:,:,None]*cond*q).sum((1,2))
            else:
                expected=((prob[:,:,None]*prior+fixed.exp()[None,:,None]*cond)*q).sum((1,2))
            kl=(prob*(lp-fixed)).sum(-1)+(fixed.exp()*(cond*(lc-logprior)).sum(-1)).sum(-1)
            loss=(w*(-expected+.06*kl)).sum()+.002*(a.square().sum()+b.square().sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        league.write_locked(modelpath(arm),dict(proposal=a.detach().tolist(),chooser=b.detach().tolist(),
                                               arm=arm,boards=len(rows),training=data.read(OUT/"training-counts.json")))


def policy(k,arm,own,foe,audit):
    if arm==BASE:
        return p.policy(k,BASE,own,foe,audit)
    model=data.read(modelpath(SEP if arm==SEP else JOINT))
    player=p.previous.Player(k,own,foe,BASE,audit)
    if arm!=CHOOSE:
        player.arm=p.previous.PROPOSE
        player.params=(np.asarray(model["proposal"],np.float32),None)
    if arm==PROPOSE:
        return lambda m,v,obs:player.play(m,v,obs)[0]
    beta=np.asarray(model["chooser"],np.float32)
    def play(m,v,obs):
        a,packet=observe(player,m,v,obs)
        if not packet:return a
        valid=packet["prior"]>0
        lp=np.full(4,-np.inf)
        lp[valid]=np.log(packet["prior"][valid])+(packet["features"]@beta)[valid]
        move=packet["actions"][int(lp.argmax())]
        audit["expanded_available"]=audit.get("expanded_available",0)+int(valid.sum()>1)
        audit["expanded_overrides"]=audit.get("expanded_overrides",0)+int(move!=a)
        return move
    return play


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("lock","roots","draws","fit"))
    parser.add_argument("--jobs",type=int,default=32)
    args=parser.parse_args()
    data.init()
    if args.stage=="lock":lock()
    elif args.stage=="fit":fit()
    else:prepare(args.stage,args.jobs)

