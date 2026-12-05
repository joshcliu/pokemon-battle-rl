"""Verify the training collections, paired full games, simulator recovery and league gates."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import mb_joint_payoff as study

data, league = study.data, study.league
STAGES = {"joint-payoff":"smoke roots endings fit select screen report",
          "replacement-policy":"smoke roots endings endings_verified fit select screen report",
          "payoff-and-replacement":"lock identity select screen report",
          "natural-payoffs":"collect fit transfer select screen report",
          "joint-return-gradient":"smoke fit select screen report"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines()]
    return []


def main():
    out, run = data.ROOT/"results", data.ROOT/"runs"
    studies = {}
    for key, stages in STAGES.items():
        name = "sketch5-mb-" + key
        result, logs = out/name, run/name
        codes = {s:int((logs/f"{s}.status").read_text()) for s in stages.split()}
        assert not any(codes.values()), codes
        selection = data.read(result/"selection.json")
        rows = selection["fixtures"]
        n = 256 if key=="payoff-and-replacement" else 128
        assert len(rows)==n
        assert set(r["seed"] for r in rows)==set(data.SEEDS)
        assert set(r["op"] for r in rows)==set(league.OPPONENTS)
        assert len({(r["index"],r["sim"]) for r in rows})==n
        assert all(r["lineup"] and r["opp_lineup"] and r["own"] and r["foe"] for r in rows)
        verified = data.read(result/"verified.json")
        assert bool(verified["screen"])==bool(selection["selected"])
        assert bool(verified["confirmation"])==bool(verified["screen"] and verified["screen"]["weighted_score"]>=.70)
        recovery = read_jsonl(logs/"undefined-hypothetical-requests.jsonl")
        studies[key] = dict(exit_codes=codes, validation_games_per_arm=n, selection=selection["scores"],
                            screen=verified["screen"] and verified["screen"]["weighted_score"],
                            confirmation=verified["confirmation"] and verified["confirmation"]["weighted_score"],
                            simulator_fallbacks=dict(Counter(r["stage"] for r in recovery)),
                            result_hashes={f:digest(result/f) for f in ("selection.json","verified.json","README.md")})
    folder = run/"sketch5-mb-joint-payoff"/"endings"
    existing = data.read(out/"sketch5-mb-joint-payoff"/"worker-recovery.json")["completed"]
    assert all(digest(folder/name)==sha for name,sha in existing.items())
    a = data.read(out/"sketch5-mb-joint-payoff"/"branches.json")
    assert len(list(folder.glob("*.json")))*4 == a["terminal_games"]
    roster = out/"sketch5-mb-replacement-policy"
    for stage,foldername in (("roots","roots"),("endings","endings")):
        recovery = data.read(roster/f"{stage}-recovery.json")["retained"]
        assert all(digest(run/roster.name/foldername/name)==sha for name,sha in recovery.items())
    identity = data.read(out/"sketch5-mb-payoff-and-replacement"/"identity.json")
    natural = data.read(out/"sketch5-mb-natural-payoffs"/"natural.json")
    assert natural["reused"]+natural["new"]==natural["terminal"]
    summary = dict(studies=studies, checked_payoff_recovery_hashes=len(existing),
                   unchanged_game_transcripts=len(identity["games"]), unchanged_game_requests=identity["requests"],
                   archived_double_pass_records=len(read_jsonl(run/"sketch5-mb-joint-payoff"/"fitting-double-pass.jsonl")),
                   forced_payoff_games=a["terminal_games"],
                   replacement_games=data.read(roster/"branches.json")["terminal_games"],
                   natural_games={k:natural[k] for k in ("reused","new","terminal","parity")})
    dest = out/"sketch5-mb-payoff-and-replacement"/"study-status.json"
    league.write_locked(dest, summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()

