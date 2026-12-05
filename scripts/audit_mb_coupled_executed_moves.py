"""Test the coupled policies' physical decisions on held-out fitting matchups."""
import argparse
from pathlib import Path

import numpy as np

import mb_coupled_executed_moves as study

data, league = study.data, study.league
OUT = study.OUT
RULES = (*study.ARMS, "split-proposer", "split-chooser", "split-both")


def lock():
    train = data.read(OUT / "inputs.json")["training"]
    used = {tuple(sorted([r["own"], r["foe"]])) for r in train}
    source = data.read(study.old.OUT / "trajectories-sharedinitial-0.json")
    rows = []
    for seed in data.SEEDS:
        for op in league.OPPONENTS:
            eligible = [r for r in source if r["seed"] == seed and r["op"] == op and r["board"]]
            picked = 0
            for r in sorted(eligible, key=lambda v: study.s.digest("audit-executed-joint", v["index"])):
                pair = tuple(sorted([r["own"], r["foe"]]))
                if pair in used:
                    continue
                used.add(pair)
                rows.append(r)
                picked += 1
                if picked == 4:
                    break
    assert {r["seed"] for r in rows} == set(data.SEEDS)
    assert {r["op"] for r in rows} == set(league.OPPONENTS)
    refs=[Path(__file__), OUT / "inputs.json", study.old.OUT / "trajectories-sharedinitial-0.json"]
    league.write_locked(OUT / "held-turn-inputs.json", dict(fixtures=rows,
        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def report(rows):
    results = []
    for r in rows:
        i = r["index"]
        board = data.load_gzip(study.board_path(i))
        target = data.read(study.target_path(i))
        assert board["digest"] == target["digest"]
        y = np.asarray(target["draws"]).reshape(3, 6)
        actions = board["actions"]
        picks = [0]
        for arm in study.ARMS[1:]:
            proposer, chooser = study.parameters(arm, r["seed"])
            j = 0 if arm == study.CHOOSE else int((study.old.LOG_PRIOR + board["p"] @ proposer).argmax())
            eligible = actions[j][0] != actions[j][1]
            take = eligible and arm != study.PROPOSE and study.KEEP[1]+board["c"][j]@chooser > study.KEEP[0]
            picks.append(2*j+int(take))
        value = y[:, picks].mean(0).tolist()
        for allowed in ([0,2,4], [0,1], list(range(6))):
            wins = []
            for k in range(3):
                j = allowed[int(np.delete(y[:, allowed], k, axis=0).mean(0).argmax())]
                wins.append(y[k,j])
            value.append(float(np.mean(wins)))
        scores = (np.array(value)-value[0]).tolist()
        results.append(dict(index=i, seed=r["seed"], opponent=r["op"], own=r["own"], foe=r["foe"], picks=picks,
                            gains=scores, chooser_available=any(a!=b for a,b in actions), extra=target["extra"]))
    point=np.zeros(len(RULES)); samples=np.zeros((16000,len(RULES)));rng=np.random.default_rng(2187743)
    for op,w in data.read(league.OUT / "weights.json")["weights"].items():
        x=np.asarray([r["gains"] for r in results if r["opponent"] == op])
        point+=w*x.mean(0)
        samples+=w*x[rng.integers(len(x),size=(len(samples),len(x)))].mean(1)
    def delta(i,j):
        return dict(mean=point[i]-point[j],ci=np.quantile(samples[:,i]-samples[:,j],[.025,.975]).tolist())
    estimates={k:delta(i,0) for i,k in enumerate(RULES)}
    paired=delta(4,1)
    def show(e):
        lo,hi=e["ci"]
        return f"{100*e['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    names=("Original shortlist and selector","Separately fitted heads","Joint proposer only","Joint chooser only","Coupled heads",
           "Choose shortlist on two draws; search plays","Choose final order on two draws; fixed shortlist","Choose both on two draws")
    md=["# Which decisions transfer to another fitting matchup?", "",
        f"The {len(results)} native boards came from roster pairings excluded from the coupled-head fitting set. Each had at least two possible search-selected orders. The conditional final head could change a physical move on {sum(r['chooser_available'] for r in results)} of them. Stage one and stage two therefore had different numbers of opportunities. Each intervention changes one move and resumes the same sampled continuation policy.", "",
        "| Decision on the held board | Weighted win-score change vs original, points [95%] |", "|---|---:|"]
    for name, rule in zip(names, RULES, strict=True):
        md.append(f"| {name} | {show(estimates[rule])} |")
    md.extend(["",f"The coupled-minus-separate estimate was {show(paired)} points. The last three rules use two native endings to make a board-specific choice, then score it on the third ending. They measure repeatability of native outcomes. The actual policies use public features and one search.", "",
               "[Fitting and full-game comparison](README.md) · [Held boards, choices and outcomes](held-turns.json)"])
    league.write_locked(OUT/"held-turns.json",dict(rules=RULES,results=results,estimates=estimates,paired=paired))
    (OUT/"held-turns.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("lock","frames","ends","report"))
    parser.add_argument("--jobs",type=int,default=12)
    args=parser.parse_args()
    data.init()
    if args.stage=="lock":
        lock()
    else:
        rows=data.read(OUT/"held-turn-inputs.json")["fixtures"]
        if args.stage=="report":
            report(rows)
        else:
            worker, path=(study.restore,study.board_path) if args.stage=="frames" else (study.endings,study.target_path)
            study.s.old.exp.pool(worker,[r for r in rows if not path(r["index"]).exists()],args.jobs)
            assert all(path(r["index"]).exists() for r in rows)

