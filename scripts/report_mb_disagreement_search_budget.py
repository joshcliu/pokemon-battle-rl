"""Recount natural and exactly budget-matched full games on the registered fixtures."""
from collections import Counter

import numpy as np
import mb_disagreement_search_budget as s

NAMES = {s.BASE:"Ordinary search",s.TARGET:"Disagreement-targeted search",s.UNIFORM:"Uniform allocation control"}
display = s.prior.critic.full.primary.ev.display


def work(g):
    return np.asarray(g["audit"]["budget_requests"],dtype=int).reshape(-1,3).sum(0)


def summarize(fixes, arms, caps=None):
    fixtures, totals = [], {}
    for a in arms:
        totals[a] = Counter()
    for r in fixes:
        cap = caps[r["index"],r["direction"]] if caps is not None else None
        rec = [s.data.read(s.path(r,a,cap["paths"][a] if cap else "natural")) for a in arms]
        archived = s.data.read(s.prior.path(r,s.prior.BASE))
        assert all(all(g[k] == v for k,v in r.items()) and all(g[k] == archived[k] for k in ("lineup","opp_lineup")) for g in rec)
        if cap:
            assert work(rec[0])[2] == work(rec[1])[2]
            for a,g in zip(arms,rec,strict=True):
                assert work(g)[:2].tolist() == [cap["slots"],cap["started"]]
                if cap["paths"][a]!="natural":
                    natural = s.data.read(s.path(r,a))
                    length = len(g["audit"]["budget_requests"])
                    assert natural["audit"]["budget_requests"][:length] == g["audit"]["budget_requests"]
        for arm,g in zip(arms,rec,strict=True):
            t=totals[arm]
            req,started,finished = map(int,work(g))
            t.update(requested=req,started=started,completed=finished,
                     disputes=g["audit"]["disputes"],neural=g["audit"]["neural_wins"],
                     worlds=g["audit"]["pooled_worlds"],wins=int(g["score"]==1),
                     draws=int(g["score"]==.5),losses=int(g["score"]==0))
            if cap and cap["paths"][arm]!="natural":
                t["truncated"]+=1
        fixtures.append(dict(**r,lineup=archived["lineup"],opp_lineup=archived["opp_lineup"],
                             scores=[g["score"] for g in rec],digests=[g["digest"] for g in rec]))
    weights = s.data.read(s.league.OUT/"weights.json")["weights"]
    stats = s.prior.critic.full.primary.ev.statistics(fixtures,arms,weights)
    for j,a in enumerate(arms):
        assert sum(totals[a][k] for k in ("wins","draws","losses")) == 512
        rate=sum(w*np.mean([r["scores"][j] for r in fixtures if r["op"]==op]) for op,w in weights.items())
        np.testing.assert_allclose(rate,stats["scores"][a],rtol=0,atol=1e-12)
    return dict(**stats,work=totals)


def main():
    cfg = s.data.read(s.OUT/"inputs.json")
    assert all(s.league.v1.filehash(s.data.ROOT/f)==h for f,h in cfg["hashes"].items())
    rows = cfg["matrix"]
    assert rows == s.data.read(s.prior.OUT/"inputs.json")["matrix"] and len(rows)==512
    runs = {"natural":summarize(rows,(s.BASE,s.UNIFORM,s.TARGET))}
    caps = s.data.read(s.OUT/"caps.json")
    for reference in (s.BASE,s.UNIFORM):
        selection = {(v["index"],v["direction"]):v for v in caps if v["reference"]==reference}
        assert len(selection)==512
        runs[reference]=summarize(rows,(reference,s.TARGET),selection)
    archived = s.data.read(s.prior.OUT/"evaluation.json")["scores"][s.prior.BASE]
    np.testing.assert_allclose(archived,runs["natural"]["scores"][s.BASE],rtol=0,atol=1e-12)
    s.league.write_locked(s.OUT/"results.json",runs)
    md=["# Target search at two disputed replacements", "",
        "All players used the registered 512 native-preview fixtures on 58 validation rosters, four frozen PPO checkpoints and five league opponents. The paired intervals resample reciprocal team pairs within opponent and panel. The linear chooser and neural critic first rank the menu after a four-world pilot. At a disagreement the targeted player gives the two nominated moves 16 additional public worlds each, retaining the pilot observations. The uniform control gives every move four additional worlds and chooses between the same two nominees. Search uses three-turn forecasts throughout.", "",
        "## Exact whole-game simulation budgets", "",
        "Within each paired game both policies received exactly the same number of requested candidate-world simulations and started and completed the same number of native paths. Each policy used its own search-free fallback after the last funded decision. The cutoff was determined from simulation counts alone.", "",
        "| Comparison | Player | W–D–L | Weighted score | Requested slots | Native paths started | Paths completed | Games with curtailed search |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ref in (s.BASE,s.UNIFORM):
        block=runs[ref]
        for a in (ref,s.TARGET):
            t=block["work"][a]
            md.append(f"| vs {NAMES[ref]} | {NAMES[a]} | {t['wins']}–{t['draws']}–{t['losses']} | {block['scores'][a]:.2%} | {t['requested']:,} | {t['started']:,} | {t['completed']:,} | {t['truncated']} |")
    md+=["","| Targeted minus reference | Points [paired 95%] | Improved games | Worsened games |",
         "|---|---:|---:|---:|"]
    for ref in (s.BASE,s.UNIFORM):
        e=runs[ref]["paired"][s.TARGET+"/"+ref]
        md.append(f"| {NAMES[ref]} | {display(e)} | {e['improved']} | {e['worsened']} |")
    md+=["","## Normal play with 64 slots per full-menu decision","",
         "This comparison funds search through the end of every battle. Different game lengths can use different totals. Ordinary search reproduced all 512 archived action transcripts, lineups and outcomes.","",
         "| Player | W–D–L | Weighted score | Requested | Started | Completed | Disagreements | Neural move won the second search |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    block=runs["natural"]
    for a in (s.BASE,s.UNIFORM,s.TARGET):
        t=block["work"][a]
        md.append(f"| {NAMES[a]} | {t['wins']}–{t['draws']}–{t['losses']} | {block['scores'][a]:.2%} | {t['requested']:,} | {t['started']:,} | {t['completed']:,} | {t['disputes']} | {t['neural']} |")
    for ref in (s.BASE,s.UNIFORM):
        e=block["paired"][s.TARGET+"/"+ref]
        md+=["",f"Targeted search versus {NAMES[ref].lower()} changed the natural-play score by {display(e)} points."]
    md+=["","## Opponents in the exact match against ordinary search","",
         "| Opponent | Games per policy | League weight | Ordinary | Targeted |","|---|---:|---:|---:|---:|"]
    for op,w in s.data.read(s.league.OUT/"weights.json")["weights"].items():
        cell=[r["scores"] for r in runs[s.BASE]["fixtures"] if r["op"]==op]
        a,b=np.mean(cell,axis=0)
        md.append(f"| {op} | {len(cell)} | {w:.2%} | {a:.2%} | {b:.2%} |")
    md+=["","Each extra world samples opponent reserves, public stat beliefs and battle randomness from the player's public position. Both disputed orders share those draws. A pilot world repeated to supply the frozen chooser's fixed-size summary is charged once and pooled once. Validity checks and early termination can cause differences between completed and requested work. The budget unit is a three-turn candidate/world trajectory. Inference overhead and wall-clock time are separate.", "",
         "[Locked protocol](protocol.md) · [Exact teams, submitted fours, seats and battle seeds](../sketch5-mb-critic-trust-replication/teams.md) · [Fixture outcomes and confidence intervals](results.json) · [Per-game budget caps](caps.json) · [Budget pooled across games](suite.md) · [Independent terminal labels](terminal-diagnostic.md)"]
    (s.OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[8:21]),flush=True)


if __name__ == "__main__":
    s.data.init()
    main()

