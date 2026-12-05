"""Learn the conditional distribution of hidden tournament stats for public search."""
import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from poke_env.data import to_id_str
from poke_env.battle import Pokemon
from poke_env.teambuilder import Teambuilder
import mb_opponent_belief as original
import mb_public_policy_search as retrieval
import mb_rollout_precision as player

data,league,s=player.data,player.league,player.s
NAME="sketch5-mb-tournament-spread-belief"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,MIX,FULL=player.BASE,"partiallearnedspreadprior","learnedtournamentspreadprior"
ARMS=BASE,MIX,FULL
STATS=("hp","atk","def","spa","spd","spe")
IMPORTANCE=np.array([1,1,1,1,1,2],float)/7
CONFIGS=list(product((2.,5.),(.55,1.15),(.0,1.5,3.0),(.0,1.25)))
K=12


def normalize(species,ability,item,moves):
    return to_id_str(species),to_id_str(ability),to_id_str(item or "unknown_item"),tuple(sorted(to_id_str(m) for m in moves))


def source_team(path):
    mons=Teambuilder.parse_showdown_team(retrieval.team_text(path).strip())
    out=[]
    for m in mons:
        sheet=normalize(m.species or m.nickname,m.ability,m.item,m.moves)
        assert len(sheet[3])==4
        evs=m.evs or [0]*6
        assert len(evs)==6 and min(evs)>=0 and max(evs)<=32 and sum(evs)<=66
        spread=dict(nature=m.nature,evs=dict(zip(STATS,evs,strict=True)))
        assert spread["nature"].lower() in original.natures()
        out.append((sheet,spread))
    assert len(out)==6 and len({r[0][0] for r in out})==6
    return out


def lock():
    src=data.read(player.OUT/"inputs.json")
    teams=data.read(s.OUT/"inputs.json")["training_teams"]
    refs=[Path(__file__),OUT/"protocol.md",player.OUT/"inputs.json",Path(retrieval.__file__),Path(original.__file__)]
    league.write_locked(OUT/"inputs.json",dict(matrix=src["matrix"],bank=teams,
        hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs},
        training_hashes={f:league.v1.filehash(data.ROOT/f) for f in teams}))


@lru_cache(maxsize=1)
def bank():
    out=[]
    for path in data.read(OUT/"inputs.json")["bank"]:
        roster=source_team(path)
        species=frozenset(x[0][0] for x in roster)
        identity=tuple(sorted((q[0],q[1],q[2],q[3],v["nature"],tuple(v["evs"][k] for k in STATS)) for q,v in roster))
        fold=int.from_bytes(s.digest("spread-roster-fold",identity)[:4],"little")%5
        for q,v in roster:
            out.append(dict(sheet=q,moves=set(q[3]),team=species,spread=v,fold=fold,role=retrieval.role(q[0],q[3])))
    return out


@lru_cache(maxsize=1)
def bank_arrays():
    rows=bank()
    ev=np.asarray([[r["spread"]["evs"][k] for k in STATS] for r in rows])
    mult=np.asarray([[original.natures()[r["spread"]["nature"].lower()].get(k,1) for k in STATS] for r in rows])
    return np.stack([r["role"] for r in rows]),ev,mult,np.array([r["fold"] for r in rows])


@lru_cache(maxsize=256)
def base_stats(species):
    s=Pokemon(gen=9,species=species).base_stats
    return np.asarray([s[k]+(75 if k=="hp" else 20) for k in STATS])


def stat_values(species,spreads):
    base=base_stats(species)
    return np.asarray([[int((base[i]+sp["evs"][k])*original.natures()[sp["nature"].lower()].get(k,1)+1e-6) for i,k in enumerate(STATS)] for sp in spreads])


def features(sheet,teammates):
    species,ability,item,attacks=sheet
    query=set(attacks)
    role=retrieval.role(species,attacks)
    rows=bank()
    cov=np.array([(r["sheet"][0]==species,len(query & r["moves"]),r["sheet"][2]==item,
                   len((teammates-{species}) & (r["team"]-{r["sheet"][0]}))/5,r["sheet"][1]==ability) for r in rows])
    offset=.4*cov[:,4]-1.4*np.linalg.norm(bank_arrays()[0]-role,axis=1)
    return cov[:,:4],offset


def distribution(cov,offset,config,valid=None):
    score=offset+np.einsum("ij,j->i",cov,config)
    if valid is not None:
        score=np.where(valid,score,-np.inf)
    ids=np.argpartition(-score,K-1)[:K]
    # Resolve tied donor scores in the same order across processes.
    cutoff=score[ids].min()
    greater=np.flatnonzero(score>cutoff)
    tied=np.flatnonzero(score==cutoff)
    ids=np.sort(np.r_[greater,tied[:K-len(greater)]])
    mass=np.exp(score[ids]-score[ids].max())
    return ids,mass/mass.sum()


def score(y,x,p):
    err=np.abs(x-y)@IMPORTANCE
    separation=np.abs(x[:,None,:]-x[None,:,:])@IMPORTANCE
    return float(p@err-.5*p@separation@p)


def fit():
    rows=bank()
    _,ev,mult,folds=bank_arrays()
    loss=np.zeros((5,len(CONFIGS)));counts=np.zeros(5)
    for j,r in enumerate(rows):
        q=r["sheet"];f=r["fold"]
        cov,offset=features(q,r["team"])
        candidates=np.floor((base_stats(q[0])+ev)*mult+1e-6)
        truth=candidates[j]
        for i,config in enumerate(CONFIGS):
            ids,p=distribution(cov,offset,config,folds!=f)
            loss[f,i]+=score(truth,candidates[ids],p)
        counts[f]+=1
    means=loss.sum(0)/counts.sum()
    k=int(means.argmin())
    league.write_locked(OUT/"fitted.json",dict(config=CONFIGS[k],configs=CONFIGS,score=means.tolist(),
        fold_scores=(loss/counts[:,None]).tolist(),fold_counts=counts.astype(int).tolist(),mons=len(rows)))
    print("fitted",len(rows),"tournament sets in",counts.tolist(),"held-out examples by fold",flush=True)


@lru_cache(maxsize=1024)
def predict(sheet,seed_key):
    config=data.read(OUT/"fitted.json")["config"]
    team=frozenset(q[0] for q in sheet)
    rng=np.random.default_rng(original.public_seed("tournament-spreads-v1"+seed_key))
    profiles=[{} for _ in range(4)]
    for q in sheet:
        cov,offset=features(q,team)
        ids,p=distribution(cov,offset,config)
        strata=(rng.permutation(4)+rng.random(4))/4
        for j,index in enumerate(ids[np.searchsorted(p.cumsum(),strata,side="right").clip(0,len(ids)-1)]):
            profiles[j][q[0]]=bank()[index]["spread"]
    return profiles


def revise(public,prior,arm):
    sheet=tuple(sorted(normalize(*row) for row in public))
    profiles=predict(sheet,prior["key"])
    assert len(prior["profiles"])==4 and all(set(x)==set(profiles[0]) for x in prior["profiles"])
    chosen=[profiles[j] if arm==FULL or j%2==1 else old for j,old in enumerate(prior["profiles"])]
    return dict(prior,profiles=chosen)


def injected(seed,own,foe,audit,transform):
    source=league.public_info
    calls=[]
    def info(a,b,k):
        sheet,prior=source(a,b,k)
        updated=transform(sheet,prior)
        assert updated["key"]==prior["key"] and updated["lineups"]==prior["lineups"]
        calls.append(True)
        return sheet,updated
    with patch.object(league,"public_info",info):
        actor=player.policy(seed,BASE,own,foe,audit)
    assert calls==[True]
    return actor


def policy(seed,arm,own,foe,audit):
    if arm==BASE:
        return player.policy(seed,BASE,own,foe,audit)
    assert arm in (MIX,FULL)
    return injected(seed,own,foe,audit,lambda sheet,prior:revise(sheet,prior,arm))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("lock","fit"))
    args=ap.parse_args()
    data.init()
    {"lock":lock,"fit":fit}[args.stage]()

