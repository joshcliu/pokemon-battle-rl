"""Update opposing spread hypotheses using past public, equal-priority moves."""
import argparse
from pathlib import Path

import numpy as np
import torch
from poke_env.data import to_id_str

import eval_mb_terminal_override as reference
import mb_opponent_belief as belief

s,data,league=reference.s,reference.data,reference.league
NAME="sketch5-mb-public-speed-evidence"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE=reference.study.DEEP
# These public events can change the relevant form, stat, bracket, or field within a turn.
EXCLUDE={"switch","drag","replace","-mega","-formechange","detailschange","-transform","-boost","-unboost",
         "-setboost","-clearboost","-clearallboost","-swapboost","-copyboost","-invertboost","-sidestart",
         "-sideend","-fieldstart","-fieldend","-status","-curestatus","-ability","-item","-enditem"}
SKIP_ABILITIES={"stall","myceliummight","quickdraw","unburden","slowstart","protosynthesis","quarkdrive",
                "neutralizinggas","illusion","imposter","surgesurfer","quickfeet"}
SKIP_ITEMS={"quickclaw","custapberry","laggingtail","fullincense","ironball","poweranklet","machobrace"}
IGNORE_MOVES={"quash","afteryou","instruct","round","pursuit","mefirst","copycat","sleeptalk","dancer","shelltrap"}
BAD_EFFECTS={"QUASH","AFTER_YOU","UNBURDEN","SLOW_START","PROTOSYNTHESIS","QUARK_DRIVE","TRANSFORM"}


def lock():
    inp=data.read(reference.study.OUT/"inputs.json")
    refs=[Path(__file__),OUT/"protocol.md",reference.study.OUT/"inputs.json",reference.study.OUT/"game-lock.json",Path(belief.__file__)]
    league.write_locked(OUT/"inputs.json",dict(cases=inp["cases"],hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def clean_speed(raw,stage,status,tail,scarf,ability,weather):
    raw=int(raw)
    raw=raw*(2+max(stage,0))//(2+max(-stage,0))
    if (ability=="chlorophyll" and "SUN" in weather) or (ability=="swiftswim" and "RAIN" in weather) or (ability=="sandrush" and "SAND" in weather) or (ability=="slushrush" and ("SNOW" in weather or "HAIL" in weather)):
        raw*=2
    return int(raw*(2 if tail else 1)*(1.5 if scarf else 1)*(.5 if status=="PAR" else 1))


def snapshot(view,prior):
    if any(view.force_switch):return None
    weather=" ".join(k.name for k in view.weather)
    field={k.name for k in view.fields}
    sides=[view.side_conditions,view.opponent_side_conditions]
    teams=[view.active_pokemon,view.opponent_active_pokemon]
    if any(m and (m.ability or "") in {"neutralizinggas","illusion","imposter"} for team in teams for m in team):return None
    obs={}
    for side,team in enumerate(teams):
        for mon in team:
            if not mon or mon.fainted:continue
            ability=mon.ability or ""
            if ability in SKIP_ABILITIES or mon.item in SKIP_ITEMS or BAD_EFFECTS.intersection(k.name for k in mon.effects):continue
            key=belief.index_name(mon,prior["profiles"][0]) if side else None
            speed=[belief.estimated_stats(mon,p[key])["spe"] for p in prior["profiles"]] if side else [mon.stats.get("spe")]*4
            if any(v is None for v in speed):continue
            vals=[clean_speed(v,mon.boosts.get("spe",0),mon.status.name if mon.status else "",
                       any(k.name=="TAILWIND" for k in sides[side]),mon.item=="choicescarf",ability,weather) for v in speed]
            role=view.opponent_role if side else view.player_role
            priorities={}
            for move_id,mv in mon.moves.items():
                if (move_id in IGNORE_MOVES or ability in {"galewings","triage"} or
                    (ability=="prankster" and mv.category.name=="STATUS") or move_id=="grassyglide"):continue
                priorities[move_id]=int(mv.priority)
            obs[role,to_id_str(mon.name)]=dict(foe=bool(side),profile=key,speed=vals,moves=priorities)
    return dict(mons=obs,trick="TRICK_ROOM" in field)


class Tracker:
    def __init__(self,prior):
        self.prior=prior
        self.logmass={}
        self.history=[]
        self.turn=None
        self.start=0
        self.before=None

    def weights(self,key):
        log=self.logmass.get(key,np.zeros(4))
        p=np.exp(log-log.max());p/=p.sum()
        return .9*p+.1/4

    def finish(self,public_log):
        if not self.before:return
        moves=[]
        for line in public_log:
            fields=line.split("|")
            if len(fields)<2:continue
            tag=fields[1]
            if tag=="turn":break
            if tag in EXCLUDE:return
            if tag=="-weather" and "[upkeep]" not in fields:return
            if tag=="-activate" and any(word in " ".join(fields[3:]).lower() for word in ("quick claw","custap","after you","quash","quick draw","dancer")):return
            if tag!="move" or len(fields)<4:continue
            move=to_id_str(fields[3])
            if move in IGNORE_MOVES:return
            # The visible identity and move are the only event payload used for ranking.
            actor=fields[2].split(": ",1)
            if len(actor)!=2:continue
            key=(actor[0][:2],to_id_str(actor[1]))
            spec=self.before["mons"].get(key)
            if spec is not None and move in spec["moves"] and not any("[from]" in f for f in fields[4:]):
                moves.append((key,spec,move))
        used=set()
        if any(k in used or used.add(k) for k,_,_ in moves):return
        evidence={}
        for i,(key,mon,move) in enumerate(moves):
            if not mon["foe"]:continue
            foe=mon["profile"]
            weights=self.weights(foe)
            for j,(other,ally,amove) in enumerate(moves):
                if ally["foe"] or mon["moves"][move]!=ally["moves"][amove]:continue
                faster=np.sign(np.array(mon["speed"])-ally["speed"][0])
                if self.before["trick"]:faster=-faster
                prob=.5+.36*faster
                win=int(i<j)
                self.history.append(dict(turn=self.turn,foe=foe,ally=other[1],foe_move=move,ally_move=amove,
                        observed=win,prior=float(prob.mean()),posterior=float(weights@prob),
                        informed=foe in self.logmass,split=bool(np.ptp(prob)>0)))
                evidence.setdefault(foe,[]).append(np.log(prob if win else 1-prob))
        for foe,ev in evidence.items():
            self.logmass[foe]=self.logmass.get(foe,np.zeros(4))+np.mean(ev,axis=0)

    def observe(self,m):
        now=m.view.turn
        if now!=self.turn:
            if self.turn is not None:self.finish(m.battle.log[self.start:])
            self.turn=now;self.before=None
        if self.before is None and not any(m.view.force_switch):
            self.before=snapshot(m.view,self.prior)
            self.start=len(m.battle.log)


def packet(i):return RUN/"games"/f"{i}.json"


def record(r):
    if packet(r["index"]).exists():return
    _,prior=s.ei.public_info(r["own"],r["foe"],r["seed"])
    tracker=Tracker(prior)
    m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
    ref=reference.policy(r["seed"],BASE,r["own"],r["foe"],{})
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    for _ in range(600):
        tracker.observe(m)
        done,reward=m.step(ref(m,m.view,data.batch_obs(m.obs())))
        if done:break
    assert done
    tracker.finish(m.battle.log[tracker.start:])
    league.write_locked(packet(r["index"]),dict(fixture=r,lineup=m.lineup,opp_lineup=m.opponent.lineup,events=tracker.history))


def games(jobs):
    rows=data.read(OUT/"inputs.json")["cases"]
    todo=[r for r in rows if not packet(r["index"]).exists()]
    rng=np.random.default_rng(182756)
    s.old.exp.pool(record,[todo[j] for j in rng.permutation(len(todo))],jobs)


def metric(games,only):
    rows=[]
    count=0
    for g in games:
        ev=[x for x in g["events"] if not only or x[only]]
        if ev:
            p=np.array([[v["prior"],v["posterior"]] for v in ev]);y=np.array([v["observed"] for v in ev])
            rows.append((g["fixture"]["op"],((p-y[:,None])**2).mean(0)))
            count+=len(ev)
    base=np.zeros(2);boot=np.zeros((12000,2));rng=np.random.default_rng(552957)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        pool=np.array([v for k,v in rows if k==op])
        if not len(pool):return dict(games=len(rows),comparisons=count,means=None,delta=None,ci=None)
        base+=w*pool.mean(0)
        boot+=w*pool[rng.integers(len(pool),size=(len(boot),len(pool)))].mean(1)
    return dict(games=len(rows),comparisons=count,means=base.tolist(),delta=float(base[1]-base[0]),
                ci=np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist())


def report():
    assert int((RUN/"games.status").read_text())==0
    cases=data.read(OUT/"inputs.json")["cases"]
    games=[data.read(packet(r["index"])) for r in cases]
    stats={}
    for held in (False,True):
        group=[r for r in games if r["fixture"]["validation"]==held]
        stats["held" if held else "fitting"]={key or "all":metric(group,key) for key in (None,"informed","split")}
    val=stats["held"]["all"];n=stats["held"]["informed"]["comparisons"]
    advance=bool(val["delta"] is not None and val["delta"]<=-.005 and val["ci"][1]<0 and n>=48)
    league.write_locked(OUT/"decision.json",dict(advance=advance,metrics=stats))
    league.write_locked(OUT/"observations.json",games)
    md=["# Public move order as evidence about opposing speed","",
       "The predictor used only completed public moves to update its beliefs. Each scored move order was predicted before it entered the posterior. Losses were averaged within games, then weighted by the five league opponents. Lower Brier loss means a better probability for the order actually observed.","",
       "| Team split and comparisons | Games with evidence | Comparisons | Initial Brier | Updated Brier | Change [paired 95%] |","|---|---:|---:|---:|---:|---:|"]
    for group,values in stats.items():
        for key,z in values.items():
            if z["means"] is None:
                md.append(f"| {group}, {key} | {z['games']} | {z['comparisons']} | — | — | — |");continue
            lo,hi=z["ci"]
            md.append(f"| {group}, {key} | {z['games']} | {z['comparisons']} | {z['means'][0]:.4f} | {z['means'][1]:.4f} | {z['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    md+=["",f"Full-game posterior-sampling decision: **{'advance' if advance else 'stop'}**. Games with no clean equal-priority comparison contribute to the coverage denominator of 320 fitting and 80 held-out games.","",
        "[Locked protocol](protocol.md) · [All visible moves, forecasts and exact matchups](observations.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","games","report"));p.add_argument("--jobs",type=int,default=30)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="games":games(a.jobs)
    else:report()

