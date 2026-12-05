"""Infer a frozen opponent-style mixture from public moves on completed turns."""
import argparse
from pathlib import Path

import numpy as np
import torch
from poke_env.data import to_id_str

import eval_mb_terminal_override as base

s,data,league=base.s,base.data,base.league
NAME="sketch5-mb-public-style-posterior"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
ARM=base.study.DEEP
CLASSES=("attack","guard","switch","speed","support","fakeout")
GUARDS={"protect","detect","spikyshield","kingsshield","banefulbunker","silktrap","burningbulwark"}
SPEED={"tailwind","trickroom","electroweb","icywind","scaryface","thunderwave","stringshot","bulldoze"}


def category(move):
    if move.id in GUARDS:return 1
    if move.id in SPEED:return 3
    if move.id=="fakeout":return 5
    return 4 if move.category.name=="STATUS" else 0


def lock():
    original=data.read(base.study.OUT/"inputs.json")
    files=[Path(__file__),OUT/"protocol.md",base.study.OUT/"inputs.json",base.study.OUT/"game-lock.json",league.OUT/"weights.json"]
    league.write_locked(OUT/"inputs.json",dict(cases=original["cases"],hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))


def state(view):
    mine,them=view.active_pokemon,view.opponent_active_pokemon
    if any(view.force_switch) or not all(m and not m.fainted for m in them):return None
    def effects(obj):return {k.name for k in obj}
    both=[*mine,*them]
    remaining=[4-sum(m.fainted for m in side.values()) for side in (view.team,view.opponent_team)]
    public=[min(20,view.turn)/10,min(1,view.turn/3),*(v/4 for v in remaining),
            *[float("TAILWIND" in effects(v)) for v in (view.side_conditions,view.opponent_side_conditions)],
            float("TRICK_ROOM" in effects(view.fields)),*[m.current_hp_fraction if m and not m.fainted else 0. for m in both]]
    slots=[]
    for j,m in enumerate(them):
        groups={k:category(mv) for k,mv in m.moves.items()}
        counts=np.bincount(list(groups.values()),minlength=6)
        mask=(counts>0).tolist();mask[2]=remaining[1]>len([x for x in them if x and not x.fainted])
        mask[0]=True  # A publicly revealed fallback attack remains representable.
        stats=[m.base_stats[k]/150 for k in ("hp","atk","def","spa","spd","spe")]
        boosts=[m.boosts.get(k,0)/3 for k in ("atk","def","spa","spd","spe")]
        features=[*public,float(m.first_turn),m.current_hp_fraction,float(m.status is not None),min(m.protect_counter,3),
                  them[1-j].current_hp_fraction,*stats,*boosts,*(counts/4).tolist()]
        slots.append(dict(name=to_id_str(m.name),slot=view.opponent_role+("a","b")[j],groups=groups,mask=mask,x=features))
    return slots


def resolve(slots,log):
    labels={};started=False
    for line in log:
        parts=line.split("|");tag=parts[1] if len(parts)>1 else ""
        if tag=="turn":break
        if tag=="move":
            started=True
            if len(parts)<4 or any("[from]" in f for f in parts[4:]):continue
            source=parts[2].split(": ",1)
            if len(source)!=2:continue
            for j,q in enumerate(slots):
                if source[0]==q["slot"] and to_id_str(source[1])==q["name"] and j not in labels:
                    move=to_id_str(parts[3])
                    if move in q["groups"]:labels[j]=q["groups"][move]
                    elif move=="struggle":labels[j]=0
        elif tag in ("faint","cant","drag","-damage"):started=True
        elif tag=="switch" and not started and len(parts)>2 and not any("[from]" in f for f in parts[3:]):
            key=parts[2].split(": ",1)[0]
            for j,q in enumerate(slots):
                if q["slot"]==key and j not in labels:labels[j]=2
    return [(j,x) for j,x in labels.items() if slots[j]["mask"][x]]


class Recorder:
    def __init__(self):
        self.turn=None;self.slots=None;self.start=0;self.turns=[]

    def advance(self,m):
        if self.turn!=m.view.turn:
            if self.turn is not None:self.finish(m)
            self.turn=m.view.turn;self.slots=None
        if self.slots is None and m.battle.needs_action(m.foe):
            slots=state(m.view)
            if slots is not None:self.slots=slots;self.start=len(m.battle.log)

    def finish(self,m):
        if self.slots is None:return
        observed=resolve(self.slots,m.battle.log[self.start:])
        if observed:self.turns.append(dict(turn=self.turn,rows=[dict(**self.slots[j],y=y) for j,y in observed]))


def path(i):return RUN/"games"/f"{i}.pkl.gz"


def collect(r):
    if path(r["index"]).exists():return
    m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
    ref=base.policy(r["seed"],ARM,r["own"],r["foe"],{})
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000);rec=Recorder()
    for _ in range(600):
        rec.advance(m)
        done,reward=m.step(ref(m,m.view,data.batch_obs(m.obs())))
        if done:break
    assert done
    rec.finish(m)
    data.save_gzip(path(r["index"]),dict(fixture=r,lineup=m.lineup,opp_lineup=m.opponent.lineup,turns=rec.turns))


def games(jobs):
    tasks=[r for r in data.read(OUT/"inputs.json")["cases"] if not path(r["index"]).exists()]
    rng=np.random.default_rng(756149);s.old.exp.pool(collect,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def mix():
    w=data.read(league.OUT/"weights.json")["weights"]
    return np.array([w[o] for o in league.OPPONENTS])


def train():
    games=[data.load_gzip(path(r["index"])) for r in data.read(OUT/"inputs.json")["cases"] if not r["validation"]]
    samples=[(r,league.OPPONENTS.index(g["fixture"]["op"])) for g in games for turn in g["turns"] for r in turn["rows"]]
    x=np.array([r["x"] for r,_ in samples]);mu=x.mean(0);sd=x.std(0).clip(.1,None)
    xt=torch.tensor(np.clip((x-mu)/sd,-5,5),dtype=torch.float64)
    labels=torch.tensor([r["y"] for r,_ in samples]);styles=torch.tensor([op for _,op in samples])
    mask=torch.tensor(np.array([r["mask"] for r,_ in samples]),dtype=torch.bool)
    w=torch.tensor(mix(),dtype=torch.float64)[styles]/torch.bincount(styles)[styles]
    beta=torch.zeros((xt.shape[1],6),dtype=torch.float64,requires_grad=True)
    intercept=torch.zeros(6,dtype=torch.float64,requires_grad=True)
    residual=torch.zeros((5,6),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([beta,intercept,residual],lr=.9,max_iter=160,tolerance_grad=1e-8,tolerance_change=1e-12,line_search_fn="strong_wolfe")
    def loss():
        opt.zero_grad()
        logits=(xt@beta+intercept+residual[styles]).masked_fill(~mask,-1e6)
        nll=-logits.log_softmax(1)[torch.arange(len(labels)),labels]
        objective=(w*nll).sum()+.004*beta.square().sum()+.002*residual.square().sum()
        objective.backward();return objective
    opt.step(loss)
    league.write_locked(OUT/"model.json",dict(mean=mu.tolist(),scale=sd.tolist(),beta=beta.detach().tolist(),intercept=intercept.detach().tolist(),
        residual=residual.detach().tolist(),games=len(games),rows=len(samples)))


class Predictor:
    def __init__(self,model):
        self.mu=np.array(model["mean"]);self.sd=np.array(model["scale"]);self.beta=np.array(model["beta"])
        self.bias=np.array(model["intercept"]);self.residual=np.array(model["residual"])
        self.prior=mix();self.logweights=np.log(self.prior)

    def weights(self):
        p=np.exp(self.logweights-self.logweights.max());p/=p.sum()
        return .9*p+.1*self.prior

    def experts(self,r):
        x=np.clip((r["x"]-self.mu)/self.sd,-5,5)
        z=(x@self.beta+self.bias)[None]+self.residual
        z[:,~np.array(r["mask"],bool)]=-1e6
        p=np.exp(z-z.max(1,keepdims=True))
        return p/p.sum(1,keepdims=True)

    def update(self,likelihood):
        if likelihood:self.logweights+=.6*np.log(np.array(likelihood).clip(1e-10,1)).mean(0)


def report():
    assert int((RUN/"fit.status").read_text())==0
    model=data.read(OUT/"model.json");games=[]
    for r in data.read(OUT/"inputs.json")["cases"]:
        g=data.load_gzip(path(r["index"]));pred=Predictor(model)
        history=[];op=league.OPPONENTS.index(r["op"])
        for turn in g["turns"]:
            likelihood=[]
            for row in turn["rows"]:
                prob=pred.experts(row)[:,row["y"]]
                prior,post=pred.prior,pred.weights()
                history.append(dict(turn=turn["turn"],move=CLASSES[row["y"]],loss=(-np.log([prior@prob,post@prob,prob[op]])).tolist(),
                                    probability_of_actual_style=float(post[op])))
                likelihood.append(prob)
            pred.update(likelihood)
        games.append(dict(**r,lineup=g["lineup"],opp_lineup=g["opp_lineup"],history=history))
    stats={}
    for val in (False,True):
        group=[g for g in games if g["validation"]==val and g["history"]];point=np.zeros(3);boot=np.zeros((16000,3))
        rng=np.random.default_rng(237692)
        for op,w in zip(league.OPPONENTS,mix(),strict=True):
            x=np.array([np.mean([e["loss"] for e in g["history"]],axis=0) for g in group if g["op"]==op])
            point+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        stats["held" if val else "fit"]=dict(n=len(group),moves=sum(len(g["history"]) for g in group),means=point.tolist(),
                    delta=(point-point[0]).tolist(),ci=np.quantile(boot-boot[:,:1],[.025,.975],axis=0).T.tolist())
    v=stats["held"];go=bool(v["delta"][1]<=-.01 and v["ci"][1][1]<0)
    league.write_locked(OUT/"decision.json",dict(advance=go,stats=stats))
    league.write_locked(OUT/"evidence.json",games)
    md=["# Does public history reveal how the opponent plays?","",
        "At each turn the estimator predicted the publicly revealed move category before incorporating that turn. The comparison uses the same fitted opponent-specific models. The history model updated their weights from earlier actions. The oracle used the real opponent label. Lower log loss indicates better forecasts.","",
        "| Team split | Games | Public orders | Fixed mixture | Earlier public moves | Known identity | History minus fixed, nats [paired 95%] |","|---|---:|---:|---:|---:|---:|---:|"]
    for label,v in stats.items():
        lo,hi=v["ci"][1]
        md.append(f"| {label} | {v['n']} | {v['moves']} | {v['means'][0]:.4f} | {v['means'][1]:.4f} | {v['means'][2]:.4f} | {v['delta'][1]:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    md+=["",f"The prospectively locked decision for a live search test is **{'advance' if go else 'stop'}**.","",
         "[Protocol](protocol.md) · [Public decisions, predictions and actual lineups](evidence.json) · [Model](model.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","games","fit","report"));p.add_argument("--jobs",type=int,default=26)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="games":games(a.jobs)
    elif a.stage=="fit":train()
    else:report()

