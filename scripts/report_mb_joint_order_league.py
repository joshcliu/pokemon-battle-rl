"""Report the exact paired native fixtures for the joint-order experiments."""
import argparse
from pathlib import Path

import mb_augmented_joint_actor as latest
from report_mb_belief_team_matrix import names

s,league,data = latest.s,latest.league,latest.data
base = latest.study.FIXED
studies = [("sketch5-mb-terminal-override","Reward-trained selector"),("sketch5-mb-final-order-symmetry","Averaged final PPO"),
           (latest.NAME,"Augmented-policy experiment")]
dest = data.ROOT/"results/sketch5-mb-terminal-override"


def load(arm):
    label=latest.coord.previous.prior.panel.league_eval.label(arm)
    return {(r["seed"],r["pair"],r["direction"],r["opponent"]):r for path in (league.RUN/"games"/label).glob("*-1-*.json")
            if (r:=data.read(path))["shift"]==1}


def main(champions=False):
    selected_studies=studies
    destination=dest
    incumbent=base
    if champions:
        incumbent="jointterminaloverride"
        destination=data.ROOT/"results/sketch5-mb-fallen-allies"
        selected_studies=[("sketch5-mb-fallen-allies","Restore native KO counts"),
                          ("sketch5-mb-champion-proposal-coverage","PPO proposal study"),
                          ("sketch5-mb-pessimistic-proposals","Offline proposal study"),
                          ("sketch5-mb-fallen-ppo-proposals","Corrected world and proposal"),
                          ("sketch5-mb-coupled-shortlist-choice","Two learned policy heads"),
                          ("sketch5-mb-joint-proposal-width","Wider joint PPO shortlist"),
                          ("sketch5-mb-search-guided-heads","Replicated proposer and search control"),
                          ("sketch5-mb-onpolicy-search-credit","On-policy proposal credit"),
                          ("sketch5-mb-public-move-locks","Public move restrictions"),
                          ("sketch5-mb-executed-offer-distillation","Native-return shortlist improvement"),
                          ("sketch5-mb-coupled-executed-moves","Coupled proposer and conditional selector"),
                          ("sketch5-mb-interaction-prioritized-heads","Interaction-sampled joint heads"),
                          ("sketch5-mb-rollout-precision","Rollout budget for joint heads"),
                          ("sketch5-mb-tournament-spread-belief","Learned tournament stat profiles"),
                          ("sketch5-mb-spread-factorial","Stat profiles in simulation and reply prediction"),
                          ("sketch5-mb-shared-rollout-credit","Joint heads shared across PPO backbones"),
                          ("sketch5-mb-expanded-joint-selector","Expanded public move selector"),
                          ("sketch5-mb-expanded-proposer-replication","Separate proposer replication"),
                          ("sketch5-mb-contextual-move-critic","Transformer move-value critic"),
                          ("sketch5-mb-staged-joint-credit","Staged joint decision training"),
                          ("sketch5-mb-physical-joint-ppo","Joint PPO on physical order probabilities"),
                          ("sketch5-mb-late-joint-ppo","Joint PPO after turn two"),
                          ("sketch5-mb-first-disagreement","Selective joint heads on first disagreements"),
                          ("sketch5-mb-first-joint-credit","Two-way joint training on first disagreements"),
                          ("sketch5-mb-full-menu-credit","Joint credit over every searched move")]
    players=[("Previous best",incumbent,load(incumbent))]
    for folder,title in selected_studies:
        out=data.ROOT/"results"/folder
        if not (out/"verified.json").exists():continue
        v=data.read(out/"verified.json")
        if v["screen"]:
            a=data.read(out/"selection.json")["selected"]
            players.append((title,a,load(a)))
    assert len(players)>=(2 if champions else 3) and all(len(rows)==640 for _,_,rows in players)
    keys=sorted(players[0][2])
    metadata=("seed","shift","pair","direction","opponent","sim","seat","own","foe","lineup","opp_lineup")
    for _,_,ds in players[1:]:
        assert sorted(ds)==keys
        for key in keys:
            assert all(ds[key][v]==players[0][2][key][v] for v in metadata)
    md=["# The 640 frozen games with joint move policies","",
        "Each opponent played 128 games against each candidate. Entries below are wins out of 128, and draws count as half a win for the weighted total. Seed, seat, both rosters and both native fours matched across every policy in every fixture.","",
        "| Opponent | Weight | "+" | ".join(p[0] for p in players)+" |",
        "|---|---:|"+"---:|"*len(players)]
    weights=data.read(league.OUT/"weights.json")["weights"]
    for op in league.OPPONENTS:
        winnings=[sum(r["reward"]==1 for r in rows.values() if r["opponent"]==op) for _,_,rows in players]
        md.append("| "+" | ".join([op,f"{weights[op]:.2%}",*map(str,winnings)])+" |")
    md+=["","## Exact team matrix","",
         "The result string uses the player order from the table above. W, D and L are from the candidate's perspective. The first two roster slots in a submitted four are the leads.","",
         "| Seed | Pair | Opponent | Our team | Their team | Our four | Their four | Seat | Battle seed | Results |",
         "|---:|---:|---|---|---|---|---|---|---:|---|"]
    for key in keys:
        r=players[0][2][key]
        outcome=" / ".join({-1:"L",0:"D",1:"W"}[p[2][key]["reward"]] for p in players)
        md.append(f"| {r['seed']} | {r['pair']} | {r['opponent']} | {r['own']} | {r['foe']} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} | {outcome} |")
    md+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    rosters=data.read(league.v1.OUT/"development.json")
    for path in sorted(set(rosters["a"]+rosters["b"])):
        md.append("| "+" | ".join([Path(path).stem,*names(path)])+" |")
    (destination/"frozen-team-matrix.md").write_text("\n".join(md)+"\n")
    print("Verified all native metadata on",len(keys),"games for",len(players),"policies",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--champions", action="store_true")
    main(parser.parse_args().champions)

