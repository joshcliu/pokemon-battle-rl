"""Allocate a fixed number of public search rollouts to two disputed joint commands."""
import argparse
import atexit
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import selectors
import subprocess
from unittest.mock import patch

import numpy as np
import torch

import mb_critic_trust_replication as prior

data, study, league = prior.data, prior.study, prior.league
native = study.p.previous.native
ei = native.NATIVE_PLAN.__globals__["ei"]
NAME = "sketch5-mb-disagreement-search-budget"
RUN, OUT = data.ROOT/"runs"/NAME, data.ROOT/"results"/NAME
BASE, TARGET, UNIFORM, PARITY = "ordinary", "target-two", "uniform-eight", "split-linear"
ARMS = (BASE, TARGET, UNIFORM)
engine_file = data.ROOT/"simulator/league_reply_engine.cjs"
helper_file = data.ROOT/"runs/sketch5-mb-fallen-allies/nativefallencounter.cjs"


def replace_once(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after)


def prepare():
    # The native helper assigns each public world an RNG stream by index. Splitting a
    # batch must preserve those indices, the opponent rule and actual cloned-path counts.
    body = helper_file.read_text()
    body = replace_once(body, "for(let rep=0;rep<samples;rep++){", "for(let j=0;j<samples;j++){\n    const rep=j+input.offset;")
    body = replace_once(body, "const belief=input.beliefs[rep];", "const belief=input.beliefs[j];")
    body = replace_once(body, "const c=Battle.fromJSON(serial);", "input.work.started++;\n      const c=Battle.fromJSON(serial);")
    body = replace_once(body, "leaves.push(depth===1 ? trace[0] : trace);",
                        "input.work.completed++;\n      leaves.push(depth===1 ? trace[0] : trace);")
    adapter = engine_file.read_text().replace('require("./league_reply_features.cjs")',
                  'require('+json.dumps(str(engine_file.with_name("league_reply_features.cjs")))+')')
    adapter = replace_once(adapter, "const result={worlds:forecast(packet)};",
                          "packet.work={started:0,completed:0};\n    const result={worlds:forecast(packet),work:packet.work};")
    RUN.mkdir(exist_ok=True, parents=True)
    for name,text in (("helper.cjs",body),("engine.cjs",adapter)):
        path = RUN/name
        if path.exists():
            assert path.read_text() == text
        else:
            path.write_text(text)
    files = [Path(__file__), OUT/"protocol.md", prior.OUT/"inputs.json", prior.OUT/"evaluation.json",
             prior.ev.critic.CHECKPOINT, prior.ev.parent.OUT/(prior.LINEAR+".json"), helper_file,
             engine_file, RUN/"helper.cjs", RUN/"engine.cjs"]
    league.write_locked(OUT/"inputs.json",dict(matrix=data.read(prior.OUT/"inputs.json")["matrix"],
                                              hashes=study.h.j.manifest(files)))


class Meter:
    def __init__(self, args):
        self.proc = subprocess.Popen([args[0],str(RUN/"engine.cjs"),args[2],str(RUN/"helper.cjs")],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.ready = selectors.DefaultSelector()
        self.ready.register(self.proc.stdout, selectors.EVENT_READ)
        atexit.register(self.close)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()
        self.ready.close()

    def forecast(self, service, pos, orders, beliefs, offset, counts):
        assert Path(service.proc.args[-1]) == helper_file
        assert not service.collect and not service.check
        key = hashlib.sha256(json.dumps(pos,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        packet = dict(position=pos, orders=orders, beliefs=beliefs, samples=len(beliefs), depth=3, offset=offset,
                      key=key, collect=False, model=service.response_model)
        self.proc.stdin.write(json.dumps(packet)+"\n")
        self.proc.stdin.flush()
        if not self.ready.select(90):
            raise TimeoutError("Budgeted public-world forecast timed out")
        result = json.loads(self.proc.stdout.readline())
        if "error" in result:
            raise RuntimeError(result["error"])
        requested = len(orders)*len(beliefs)
        started, ends = (result["work"][k] for k in ("started","completed"))
        assert len(result["worlds"])*len(orders) <= ends <= started <= requested
        counts += np.asarray([requested,started,ends])
        return result["worlds"]


@lru_cache(maxsize=1)
def meter(args):
    return Meter(args)


class Decision:
    def __init__(self, stage, funded):
        self.stage = stage
        self.funded = funded
        self.work = np.zeros(3,dtype=np.int64)
        self.cache = None
        self.calls = 0
        self.replaying = False
        self.more = []
        self.native = native.NATIVE_PLAN

    def run(self, *args):
        service = ei.engine()
        def forecast(pos,orders,beliefs,depth):
            assert depth == 3 and len(beliefs) == 8
            if self.replaying:
                assert orders == self.cache["orders"] and pos == self.cache["pos"]
                return self.cache["first"] + self.more
            self.calls += 1
            assert self.calls == 1
            if not self.funded:
                return []
            backend = meter(tuple(service.proc.args))
            if not self.stage or len(orders)!=8:
                return backend.forecast(service,pos,orders,beliefs,0,self.work)
            first = backend.forecast(service,pos,orders,beliefs[:4],0,self.work)
            self.cache = dict(first=first, service=service, orders=list(orders), pos=pos, beliefs=beliefs,
                              public=ei.public_beliefs, view=args[2], prior=args[4], beta=args[5],
                              weights=ei.CONFIGS[ei.MODE][2], backup=ei.backed_up_values.__globals__["BACKUP"])
            return first+first if len(first)==4 else first
        with patch.object(service,"forecast",forecast):
            ans = self.native(*args)
        if self.cache is not None and not self.replaying and len(self.cache["first"])==4:
            c = self.cache
            test = c["backup"](c["first"],c["beta"],3) @ c["weights"]
            np.testing.assert_allclose(test,ans["values"],rtol=0,atol=1e-7)
        return ans

    def second(self, orders, beliefs, start):
        c = self.cache
        service = c["service"]
        return meter(tuple(service.proc.args)).forecast(service,c["pos"],orders,beliefs,start,self.work)

    def resolve(self, a, b, concentrated):
        c = self.cache
        orders = [ei.text_choice(c["view"],x).removeprefix("/choose ") for x in (a,b)]
        ids = [c["orders"].index(x) for x in orders]
        assert ids[0] != ids[1]
        worlds = [[w[j] for j in ids] for w in c["first"]]
        if concentrated:
            worlds += self.second(orders,c["beliefs"][4:],4)
            # A separately keyed public posterior supplies fresh draws after the usual eight.
            belief_prior = dict(c["prior"],key=c["prior"]["key"]+"-extra-disagreement-worlds")
            with torch.random.fork_rng(devices=[]):
                extra = c["public"](c["view"],c["pos"],belief_prior,12)
            worlds += self.second(orders,extra,8)
        else:
            worlds += [[w[j] for j in ids] for w in self.second(c["orders"],c["beliefs"][4:],4)]
        value = c["backup"](worlds,c["beta"],3) @ c["weights"]
        return bool(value[1] > value[0]+1e-12), len(worlds)


def policy(seed,arm,own,foe,audit,limit):
    ordinary = prior.policy(seed, prior.BASE, own, foe, audit) if arm==BASE else None
    chooser = None if ordinary else prior.Choices(seed,own,foe,audit)
    rows = audit["budget_requests"] = []
    audit["disputes"] = audit["neural_wins"] = audit["pooled_worlds"] = 0

    def act(match,view,raw):
        trial = Decision(arm!=BASE,limit is None or len(rows)<limit)
        state = torch.get_rng_state()
        with patch.object(native,"NATIVE_PLAN",trial.run):
            if ordinary:
                choice = ordinary(match,view,raw)
            else:
                a,b,*_ = chooser.rank(match,view,raw)
                choice = a
                if trial.cache is not None:
                    c = trial.cache
                    if a!=b and len(c["first"])==4 and arm!=PARITY:
                        wins, worlds = trial.resolve(a,b,arm==TARGET)
                        audit["disputes"] += 1
                        audit["neural_wins"] += int(wins)
                        audit["pooled_worlds"] += worlds
                        choice = b if wins else a
                    else:
                        trial.more = trial.second(c["orders"],c["beliefs"][4:],4)
                        trial.replaying = True
                        torch.set_rng_state(state)
                        choice = chooser.rank(match,view,raw)[0]
                    assert trial.work[0] == 64
        if trial.work[0]:
            rows.append(trial.work.tolist())
        return choice
    return act


def path(r,arm,suffix="natural"):
    return RUN/suffix/arm/f"{r['index']}-{r['direction']}.json"


def game(task):
    row,arm,suffix,limit = task
    dest = path(row,arm,suffix)
    if dest.exists():
        return
    runner = study.s.old.exp.games
    def player(seed, name, own, foe, audit):
        return policy(seed,name,own,foe,audit,limit)
    with patch.object(runner,"path",lambda r,a:dest), patch.object(runner,"policy",player):
        runner.game((row,arm))


def sample(jobs):
    rows = data.read(OUT/"inputs.json")["matrix"]
    selected = [next(r for r in rows if r["seed"]==seed and r["op"]==op)
                for seed in data.SEEDS for op in league.OPPONENTS]
    study.s.old.exp.pool(game,[(r,a,"smoke",None) for r in selected for a in (BASE,PARITY,TARGET,UNIFORM)],jobs)
    for r in selected:
        for a,b in ((BASE,prior.BASE),(PARITY,prior.LINEAR)):
            old,new = data.read(prior.path(r,b)),data.read(path(r,a,"smoke"))
            assert all(old[k]==new[k] for k in ("score","digest","turns","lineup","opp_lineup")), (r,a)


def natural(jobs):
    rows = data.read(OUT/"inputs.json")["matrix"]
    tasks = [(r,a,"natural",None) for r in rows for a in ARMS if not path(r,a).exists()]
    rng = np.random.default_rng(813492)
    study.s.old.exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def boundaries(record):
    limits = {(0,0):0}
    total = np.zeros(2,dtype=np.int64)
    for j,c in enumerate(record["audit"]["budget_requests"],1):
        total += c[:2]
        limits[tuple(map(int,total))] = j
    return limits


def capped(jobs):
    cfg = data.read(OUT/"inputs.json")
    tasks = {}
    caps = []
    for r in cfg["matrix"]:
        original = data.read(prior.path(r,prior.BASE))
        records = {a:data.read(path(r,a)) for a in ARMS}
        assert all(records[BASE][k]==original[k] for k in ("score","digest","turns","lineup","opp_lineup"))
        for reference in (BASE,UNIFORM):
            bounds = {a:boundaries(records[a]) for a in (reference,TARGET)}
            common = max(bounds[TARGET].keys() & bounds[reference].keys())
            chosen = {}
            for a in (reference,TARGET):
                count = bounds[a][common]
                suffix = "natural"
                if count < len(records[a]["audit"]["budget_requests"]):
                    suffix = f"fund-{count}"
                    tasks[(r["index"],r["direction"],a,count)] = (r,a,suffix,count)
                chosen[a] = suffix
            caps.append(dict(index=r["index"],direction=r["direction"],reference=reference,
                             slots=common[0],started=common[1],paths=chosen))
    league.write_locked(OUT/"caps.json",caps)
    todo = [v for v in tasks.values() if not path(v[0],v[1],v[2]).exists()]
    study.s.old.exp.pool(game,todo,jobs)
    print("capped replays",len(tasks),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","smoke","natural","capped"))
    parser.add_argument("--jobs",type=int,default=64)
    args = parser.parse_args()
    data.init()
    if args.stage=="prepare":
        prepare()
    else:
        {"smoke":sample,"natural":natural,"capped":capped}[args.stage](args.jobs)

