"""Find the first differing move in every reciprocal game whose outcome changed."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

import mb_ppo_shortlist as study
import resume_mb_actor_pass as recovery


@torch.no_grad()
def replay(fixture):
    data,league=study.data,study.league
    r={k:v for k,v in fixture.items() if k not in ("scores","audits","lineup","opp_lineup")}
    traces=[]
    for arm in ("incumbent",study.TARGET):
        choose=study.trained.policy(r["seed"],arm,0 if arm=="incumbent" else study.actor.UPDATES,r["own"],r["foe"],"searched")
        m=data.Match()
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(fixture["lineup"],fixture["opp_lineup"])
        torch.manual_seed(r["sim"]+700000000)
        decisions=[]
        while True:
            raw=m.obs()
            def observe(*args):
                res=data.ORIGINAL_PLANNER(*args)
                def command(a):return league.text_choice(m.view,a).removeprefix("/choose ")
                options=[]
                if res["ids"] is not None:
                    options=[dict(command=command(res["pairs"][i].tolist()),search=float(v),prior=float(g)) for i,v,g in zip(res["ids"],res["values"],res["gap"],strict=True)]
                decisions.append(dict(turn=m.battle.turn,board=hashlib.sha256(raw["observation"].tobytes()).hexdigest(),
                    chosen=command(res["action"]),force=list(map(bool,m.view.force_switch)),options=options,
                    own=[p.species if p else None for p in m.view.active_pokemon],
                    foe=[p.species if p else None for p in m.view.opponent_active_pokemon]))
                return res
            with patch.object(league,"plan",observe):
                move=choose(m,m.view,data.batch_obs(raw))
            done,reward=m.step(move)
            if done:break
        digest=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        if arm==study.TARGET:
            original=data.read(study.path(r,arm))
            assert digest==original["digest"] and (1+reward)/2==original["score"]
        else:
            original=data.read(study.archived.path(r,arm))
            assert m.battle.turn==original["turns"] and (1+reward)/2==original["outcome"]
        traces.append(dict(arm=arm,score=(1+reward)/2,digest=digest,decisions=decisions))
    for x,y in zip(traces[0]["decisions"],traces[1]["decisions"]):
        assert x["board"]==y["board"]
        if x["chosen"]!=y["chosen"]:
            return dict(**fixture,first_change=dict(incumbent=x,ppo=y),traces=traces)
    raise AssertionError("scores differ without a changed command")


def main():
    recovery.init()
    result=study.data.read(study.OUT/"selection.json")
    altered=[r for r in result["fixtures"] if r["scores"][0]!=r["scores"][-1]]
    rows=[replay(r) for r in altered]
    counts={key:sum(r["audits"][1][key] for r in result["fixtures"]) for key in ("search","fallback","changed_search","changed_fallback")}
    study.league.write_locked(study.OUT/"changed-games.json",dict(examined=256,prior_counts=counts,fixtures=rows))
    md=["# Which reciprocal games changed?", "",
        f"Across all 256 games, the trained final prior changed {counts['changed_search']} of {counts['search']} decisions with usable search and {counts['changed_fallback']} of {counts['fallback']} decisions without it. The full PPO policy changed {len(rows)} terminal outcomes relative to the incumbent. Each row shows the first differing command on a shared board. Later play could diverge as well.", "",
        "| Own vs opposing team | Opponent | Seed | Turn | Incumbent order | PPO order | Search available |",
        "|---|---|---:|---:|---|---|---|"]
    for r in rows:
        x,y=r["first_change"]["incumbent"],r["first_change"]["ppo"]
        md.append(f"| {Path(r['own']).stem} vs {Path(r['foe']).stem} | {r['op']} | {r['seed']} | {x['turn']} | {x['chosen']} | {y['chosen']} | {'Yes' if x['options'] and y['options'] else 'No'} |")
    md+=["","[Full paired turn logs and search scores](changed-games.json) · [All 256 paired results and selected fours](selection.json)"]
    (study.OUT/"changed-games.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    main()

