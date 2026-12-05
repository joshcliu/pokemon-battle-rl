"""Test the trained pair and each of its components on matched full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_executed_offer_distillation as previous
import mb_coupled_executed_moves as study

data, league, s = study.data, study.league, study.s
OUT, RUN, ARMS = study.OUT, study.RUN, study.ARMS
TITLES = ("Original joint proposer, search chooses", "Separately fitted heads",
          "Jointly fitted proposer only", "Jointly fitted chooser only", "Both jointly fitted heads")


def policy(seed, arm, own, foe, audit):
    player = study.Player(seed, own, foe, arm, audit)
    return lambda m, v, obs: player.play(m, v, obs)[0]


def path(r, arm):
    return RUN / "games" / arm / f"{r['index']}-{r['direction']}.json"


def game(job):
    runner = s.old.exp.games
    with patch.object(runner, "RUN", RUN), patch.object(runner, "policy", policy):
        runner.game(job)


def games(controls, jobs):
    matrix = data.read(OUT / "inputs.json")["matrix"]
    files = [Path(__file__), Path(study.__file__), OUT / "inputs.json"]
    if controls:
        files.extend([previous.OUT / "baseline-lock.json"])
        arms = ARMS[:1]
    else:
        files.extend(OUT / "models" / f"{arm}-{k}.json" for k in data.SEEDS for arm in (study.JOINT, study.SEPARATE))
        arms = ARMS[1:]
    league.write_locked(OUT / ("control-lock.json" if controls else "game-lock.json"),
                        {str(f.relative_to(data.ROOT)): league.v1.filehash(f) for f in files})
    todo = [(r, a) for r in matrix for a in arms if not path(r, a).exists()]
    rng = np.random.default_rng(929562)
    s.old.exp.pool(game, [todo[i] for i in rng.permutation(len(todo))], jobs)
    if controls:
        for r in matrix:
            direct, archived = data.read(path(r, study.BASE)), data.read(previous.path(r, study.BASE))
            assert all(direct[k] == archived[k] for k in (*r, "lineup", "opp_lineup", "score", "digest"))
        league.write_locked(OUT / "parity.json", dict(transcripts=len(matrix)))


def select():
    rows = []
    for r in data.read(OUT / "inputs.json")["matrix"]:
        g = [data.read(path(r, a)) for a in ARMS]
        assert all(o[k] == g[0][k] for o in g for k in (*r, "lineup", "opp_lineup"))
        rows.append(dict(**r, lineup=g[0]["lineup"], opp_lineup=g[0]["opp_lineup"], scores=[o["score"] for o in g],
                         audits=[o["audit"] for o in g], digests=[o["digest"] for o in g]))
    point = np.zeros(5)
    boot = np.zeros((20000, 5))
    rng = np.random.default_rng(152562)
    by_op = {}
    for op, weight in data.read(league.OUT / "weights.json")["weights"].items():
        group = [r for r in rows if r["op"] == op]
        pairs = []
        for key in sorted({r["index"] for r in group}):
            a,b = sorted((r for r in group if r["index"] == key), key=lambda r: r["direction"])
            assert (a["own"], a["foe"], a["seed"]) == (b["foe"], b["own"], b["seed"])
            pairs.append(np.mean([a["scores"], b["scores"]], axis=0))
        x = np.asarray(pairs)
        point += weight*x.mean(0)
        by_op[op] = x.mean(0).tolist()
        boot += weight*x[rng.integers(len(x), size=(len(boot), len(x)))].mean(1)

    def contrast(coeff):
        return dict(delta=float(point@coeff), interval=np.quantile(boot@coeff, [.025, .975]).tolist())
    eye = np.eye(5)
    diff = {a+"/"+b: contrast(eye[i]-eye[j]) for i, a in enumerate(ARMS) for j,b in enumerate(ARMS[:i])}
    selected = study.JOINT if point[-1] >= point[:-1].max()+.01-1e-12 else None
    league.write_locked(OUT / "selection.json", dict(selected=selected, scores=dict(zip(ARMS, point.tolist(), strict=True)),
        paired=diff, interaction=contrast(np.array([1, 0, -1, -1, 1])), by_opponent=by_op, fixtures=rows))


def version(arm, seed):
    refs = [OUT / "models" / f"{study.JOINT}-{seed}.json", OUT / "selection.json", OUT / "game-lock.json"]
    dest = OUT / "versions" / f"{arm}-{seed}.json"
    league.write_locked(dest, {str(f.relative_to(data.ROOT)): league.v1.filehash(f) for f in refs})
    return dest


def benchmark(job):
    with patch.object(previous.onpolicy, "policy", policy):
        previous.onpolicy.benchmark(job)


def screen(jobs):
    with patch.object(previous, "OUT", OUT), patch.object(previous, "benchmark", benchmark), patch.object(previous, "version", version):
        previous.screen(jobs)


def report():
    assert all((RUN / f"{key}.status").read_text().strip() == "0"
               for key in ("lock", "frames", "ends", "fit", "controls", "games", "select", "screen"))
    result = data.read(OUT / "selection.json")
    models = [data.read(OUT / "models" / f"{study.JOINT}-{k}.json") for k in data.SEEDS]
    rows = result["fixtures"]
    def delta(v):
        lo, hi = v["interval"]
        return f"{100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    md = ["# Can the proposer and final selector learn together?", "",
          f"Both arms trained on the same {sum(m['boards'] for m in models)} positions. Across their three possible shortlists, {sum(m['eligible'] for m in models)} offered a different move within the search margin. We reused the three original common-random outcomes per known move and played {sum(m['extra'] for m in models)} extra native continuations for newly exposed moves. Each seed learned exclusively from its own games.", "",
          "| Policy | Weighted score | Change vs original, points [paired 95%] | Changed shortlist / offers | Final overrides / available |",
          "|---|---:|---:|---:|---:|"]
    for i, (a, title) in enumerate(zip(ARMS, TITLES, strict=True)):
        count = lambda key: sum(r["audits"][i].get(key, 0) for r in rows)
        contrast = result["paired"].get(a+"/"+study.BASE)
        md.append(f"| {title} | {result['scores'][a]:.2%} | {delta(contrast) if contrast else 'Reference'} | {count('proposal_changes')} / {count('offers')} | {count('overrides')} / {count('changes_available')} |")
    md.extend(["", f"The paired effect of optimizing both heads together versus separate optimization was **{delta(result['paired'][study.JOINT+'/'+study.SEPARATE])} points**. The deployment interaction was {delta(result['interaction'])} points. Its contrast is both heads minus proposer only minus chooser only plus the incumbent.",
               "", f"The initial greedy player reproduced all {data.read(OUT/'parity.json')['transcripts']} incumbent game transcripts. The locked decision was {result['selected'] or 'no promotion'}."])
    for key, label in (("screen","Development"), ("confirmation","Shifted confirmation")):
        panel = data.read(OUT / "verified.json")[key]
        if panel:
            md.append(f"{label} scored {panel['weighted_score']:.2%} on {panel['games']} games.")
    md.extend(["", "[Exact matchups and submitted lineups](team-matrix.md) · [Fitting boards and teams](inputs.json) · [Paired full-game outcomes](selection.json) · [Protocol](protocol.md)"])
    (OUT / "README.md").write_text("\n".join(md)+"\n")
    matrix = study.old.prior.heads.matrix_report
    with patch.object(matrix.exp, "OUT", OUT):
        matrix.main()
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("controls", "games", "select", "screen", "report"))
    parser.add_argument("--jobs", type=int, default=32)
    args = parser.parse_args()
    data.init()
    if args.stage in ("controls", "games"):
        games(args.stage == "controls", args.jobs)
    elif args.stage == "select":
        select()
    elif args.stage == "screen":
        screen(args.jobs)
    else:
        report()

