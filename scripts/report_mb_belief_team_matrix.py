"""Render the reciprocal full-game team matrix and native leads directly from verified results."""
from collections import Counter
from pathlib import Path
import re

import mb_belief_action_data as exp


def team_id(path):
    return Path(path).stem


def names(path):
    blocks=re.split(r"\n\s*\n",(exp.data.ROOT/path).read_text().strip())
    mons=[block.splitlines()[0].split(" @ ",1)[0] for block in blocks]
    assert len(mons)==6
    return mons


def main(factorial=False):
    folder=exp.OUT
    if factorial:
        import mb_belief_training_factorial as training
        folder=training.OUT
    inputs=exp.data.read(folder/"inputs.json");rows=exp.data.read(folder/"selection.json")["fixtures"]
    assert len(rows)==128
    teams=sorted({r[k] for r in rows for k in ("own","foe")},key=team_id)
    counts=Counter(r["op"] for r in rows)
    lines=["# Which teams and lineups did the joint policies actually play?", "",
       f"The 128 full games cover 64 distinct roster pairs and {len(teams)} tournament teams. Each pairing is played in both directions. Checkpoints 2–5 each play 32 games. The opponent, teams, native BC preview choices, seat, and RNG are identical across policies within a fixture. Each policy faces both search champions 40 times apiece and the three other opponents 16 times apiece.",
       "", "A four-digit order gives the selected Pokémon in roster order. The first two lead. For example, 2416 leads slots 2 and 4 with slots 1 and 6 in back. The key below gives the species in all six positions.", "",
       "| Seed | Frozen opponent | A ↔ B | A fields A four / B four | B fields B four / A four | A fields seat, RNG | B fields seat, RNG |",
       "|---:|---|---|---|---|---|---|"]
    assert sorted(counts.values())==[16,16,16,40,40]
    for i in sorted({r["index"] for r in rows}):
        a,b=sorted((r for r in rows if r["index"]==i),key=lambda r:r["direction"])
        assert (a["own"],a["foe"],a["op"],a["seed"])==(b["foe"],b["own"],b["op"],b["seed"])
        assert all(len(r[k])==len(set(r[k]))==4 and all(c in "123456" for c in r[k]) for r in (a,b) for k in ("lineup","opp_lineup"))
        lines.append(f"| {a['seed']} | {a['op']} | {team_id(a['own'])} ↔ {team_id(a['foe'])} | {a['lineup']} / {a['opp_lineup']} | {b['lineup']} / {b['opp_lineup']} | {a['seat']}, {a['sim']} | {b['seat']}, {b['sim']} |")
    lines+=["","## Roster slot key","","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for path in teams:
        lines.append("| "+" | ".join([team_id(path),*names(path)])+" |")
    if "training_teams" not in inputs:
        lines.extend(["","[Locked fixtures](inputs.json) · [Paired scores and replay hashes](selection.json) · [Study report](README.md)"])
        (folder/"team-matrix.md").write_text("\n".join(lines)+"\n")
        return
    lines+=["","## Training and frozen league","",
       f"The public forecast fitting pool used {len(inputs['training_teams'])} tournament rosters. The policy training schedule below records every seed, opponent, roster direction, seat and simulator seed for all four rounds. Each arm played 256 training games per seed. The round reports record the resulting fours.",
       "","[Exact fitting matchups and all PPO schedules](inputs.json) · [Training fours by checkpoint and round](updates/) · [Evaluation scores and replay hashes](selection.json) · [640-game league matrix and 1,280-game confirmation schedule](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    if factorial:
        lines[-1]=lines[-1].replace("[Training fours by checkpoint and round](updates/)",
                "[Auxiliary-loss-only training fours](auxiliarylossonlyppo/updates/) · [Forecast-input-only training fours](forecastinputonlyppo/updates/) · [Original diagonal training fours](../sketch5-mb-belief-action-ppo/updates/)")
    (folder/"team-matrix.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--factorial",action="store_true")
    main(parser.parse_args().factorial)

