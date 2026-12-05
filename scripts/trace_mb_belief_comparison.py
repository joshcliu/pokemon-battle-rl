"""Recover first differing actions on a matched win and loss from the full-game ablation."""
import hashlib
import json
import argparse
from pathlib import Path

import torch

import eval_mb_belief_action_ppo as exp_eval

exp, play, data, league = exp_eval.exp, exp_eval.play, exp_eval.data, exp_eval.league
CONTROL, TREATMENT = exp.ARMS[0], exp.ARMS[2]


@torch.no_grad()
def trace(row, arm):
    choose=play.policy(row["seed"],arm,exp.UPDATES,row["own"],row["foe"])
    match=data.Match(independent=True)
    league.league_opponent(match,row["op"],row["own"],row["foe"])
    decisions=[]
    try:
        match.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        torch.manual_seed(row["sim"]+700000000)
        while True:
            obs=match.obs();turn=match.battle.turn;start=len(match.battle.log)
            forced=any(match.view.force_switch)
            action=choose(match,match.view,data.batch_obs(obs))
            command=league.text_choice(match.view,action).removeprefix("/choose ")
            rival="p2" if match.side=="p1" else "p1"
            done,reward=match.step(action)
            events=[line for line in match.battle.log[start:] if any(line.startswith("|"+k+"|"+rival) for k in ("move","switch","cant","drag","faint"))]
            decisions.append(dict(turn=turn,observation=data.old.digest(obs),command=command,forced=forced,opponent_public_events=events))
            if done:
                break
        digest=hashlib.sha256(json.dumps(match.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        j=exp_eval.ARMS.index(arm)
        assert digest==row["digests"][j] and (1+reward)/2==row["scores"][j]
        assert (match.lineup,match.opponent.lineup)==(row["lineup"],row["opp_lineup"])
    finally:
        match.battle.close()
    return dict(arm=arm,digest=digest,score=(1+reward)/2,decisions=decisions)


def main(treatment):
    data.init()
    rows=data.read(exp.OUT/"selection.json")["fixtures"]
    a,b=map(exp_eval.ARMS.index,(CONTROL,treatment))
    title="PPO with opponent prediction" if treatment==exp.ARMS[1] else "PPO with the forecast and paired returns"
    filename="forecast-differences" if treatment==exp.ARMS[1] else "first-differences"
    pairs=[]
    for sign,label in ((1,"gain"),(-1,"loss")):
        subset=[r for r in rows if sign*(r["scores"][b]-r["scores"][a])>0]
        if not subset:
            continue
        r=min(subset,key=lambda x:(x["index"],x["direction"]))
        first,second=[trace(r,arm) for arm in (CONTROL,treatment)]
        common=0;why=None
        for left,right in zip(first["decisions"],second["decisions"]):
            if left["observation"]!=right["observation"]:
                why="The public observation diverged before an action comparison.";break
            if left["command"]!=right["command"]:
                why="different_command";break
            common+=1
        pairs.append(dict(fixture=r,terminal=first,paired=second,kind=label,shared_actions=common,reason=why,
                          available_examples=len(subset)))
    league.write_locked(exp.OUT/(filename+".json"),dict(control=CONTROL,treatment=treatment,cases=pairs))
    lines=[f"# First different commands for {title} against the terminal-PPO control","",
       "Each comparison starts from the same native team preview against the same frozen opponent. We selected the first fixture in locked order in each direction of outcome change. Both complete action transcripts matched the recorded game digests.", ""]
    for ex in pairs:
        r=ex["fixture"];i=ex["shared_actions"]
        teams=f"{Path(r['own']).stem} vs {Path(r['foe']).stem}"
        lines.append(f"## {teams} against {r['op']}");lines.append("")
        lines.append(f"Seed {r['seed']}, simulator seed {r['sim']}, seat {r['seat']}. There were {ex['available_examples']} fixtures with this direction of outcome change.")
        if ex["reason"]=="different_command":
            left,right=[ex[k]["decisions"][i] for k in ("terminal","paired")]
            lines.append(f"After {i} identical allied commands, terminal PPO issued `{left['command']}` on turn {left['turn']}. {title} issued `{right['command']}` from the identical public board.")
        lines.append(f"The final scores were {ex['terminal']['score']:g} and {ex['paired']['score']:g}, respectively. Later decisions could also affect the outcome.")
        lines.append("")
    if not pairs:
        lines+=["All 128 results agreed between these two policies.",""]
    lines.append(f"[Both complete move histories and public opposing events]({filename}.json) · [All matched games](selection.json)")
    (exp.OUT/(filename+".md")).write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    # Match the simulator compatibility behavior of the league workers.
    import resume_mb_actor_pass as recovery
    recovery.init()
    parser=argparse.ArgumentParser()
    parser.add_argument("--treatment", choices=exp.ARMS[1:], default=TREATMENT)
    main(parser.parse_args().treatment)

