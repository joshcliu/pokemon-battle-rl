"""Verify all matched scores directly from the search-credit and coupled-head games."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

import eval_mb_coupled_executed_moves as coupled
import eval_mb_executed_offer_distillation as deep
import eval_mb_onpolicy_search_credit as ppo
import eval_mb_public_move_locks as locks
from verify_mb_search_guided_league import collect

data, league = ppo.data, ppo.league
DEST = data.ROOT / "results/sketch5-mb-seventy"
META = ("seed", "shift", "pair", "direction", "opponent", "sim", "seat", "own", "foe", "lineup", "opp_lineup")


def weighted(rows, arms, weights):
    return np.array([sum(w*np.mean([r["scores"][i] for r in rows if r["op"] == op])
                         for op, w in weights.items()) for i in range(len(arms))])


def recount(study, weights):
    arms, folder = study.ARMS, study.OUT
    selected = data.read(folder / "selection.json")
    inputs = data.read(folder / "inputs.json")
    manifests = [inputs["hashes"]]
    for key in ("control", "game", "baseline", "ppo", "learners"):
        manifest = folder / f"{key}-lock.json"
        if manifest.exists():
            manifests.append(data.read(manifest))
    for manifest in manifests:
        for relative, expected in manifest.items():
            path = data.ROOT / relative
            current = league.v1.filehash(path)
            if current != expected:
                if folder.name == "sketch5-mb-interaction-prioritized-heads" and path.name == "mb_joint_decision_sampling.py":
                    import ast
                    import mb_joint_decision_sampling as pilot
                    fix = data.read(pilot.OUT / "execution-provenance.json")
                    assert (expected, current) == (fix["original"], fix["executed"])
                    archived = data.ROOT / fix["archive"]
                    assert league.v1.filehash(archived) == expected
                    def remaining(text):
                        tree = ast.parse(text)
                        tree.body = [v for v in tree.body if getattr(v, "name", None) != "replay"]
                        return ast.dump(tree)
                    assert remaining(archived.read_text()) == remaining(path.read_text())
                    continue
                assert study is coupled and path == Path(coupled.study.__file__)
                provenance = data.read(folder / "execution-provenance.json")
                assert (expected, current) == (provenance["locked"], provenance["executed"])
                old_source = path.read_text().replace("m = data.old.probe.branch_match.__wrapped__()", "m = data.old.probe.branch_match()")
                assert hashlib.sha256(old_source.encode()).hexdigest() == expected
    records = []
    for matrix in inputs["matrix"]:
        games = [data.read(study.path(matrix, a)) for a in arms]
        for g in games:
            assert all(g[k] == v for k, v in matrix.items())
            assert all(g[k] == games[0][k] for k in ("lineup", "opp_lineup"))
            assert g["score"] in (0, .5, 1)
        records.append(dict(**matrix, scores=[g["score"] for g in games]))
    assert {r["seed"] for r in records} == set(data.SEEDS)
    panels = sorted({r.get("panel", 0) for r in records})
    rates = np.mean([weighted([r for r in records if r.get("panel", 0) == k], arms, weights) for k in panels], axis=0)
    for a, score in zip(arms, rates, strict=True):
        np.testing.assert_allclose(score, selected["scores"][a], rtol=0, atol=1e-12)
    for r, old in zip(records, selected["fixtures"], strict=True):
        assert r["scores"] == old["scores"] and all(old[k] == r[k] for k in ("seed","index","direction","sim","own","foe"))
    return dict(scores=dict(zip(arms, rates.tolist(), strict=True)), count=len(records), selected=selected["selected"],
                raw={a:{str(k):v for k,v in sorted(Counter(r["scores"][i] for r in records).items())} for i,a in enumerate(arms)})


def official(study, arm, weights):
    verified = data.read(study.OUT / "verified.json")
    assert bool(arm) == bool(verified["screen"])
    if not arm:
        return {}
    comparison = data.read(study.OUT / "against-guided.json")
    label = ppo.study.prior.heads.compare.panel.league_eval.label
    seen_pairs, seen_seeds, result = set(), set(), {}
    for key, shifts, size in (("screen", (1,), 640), ("confirmation", (5, 9), 1280)):
        reported = verified[key]
        if reported is None:
            continue
        rows = collect(label(arm), shifts, size)
        ref = collect(label(ppo.study.BASE), shifts, size)
        assert rows.keys() == ref.keys()
        pairings = {tuple(sorted((r["own"], r["foe"]))) for r in rows.values()}
        simulator_seeds = {r["sim"] for r in rows.values()}
        assert len(pairings) == 16*len(shifts) and not pairings & seen_pairs and not simulator_seeds & seen_seeds
        seen_pairs.update(pairings)
        seen_seeds.update(simulator_seeds)
        for i in rows:
            assert all(rows[i][k] == ref[i][k] for k in META)
        def calculate(g):
            return sum(w*np.mean([(r["reward"]+1)/2 for r in g.values() if r["opponent"] == op]) for op,w in weights.items())
        rate = calculate(rows)
        diff = rate-calculate(ref)
        np.testing.assert_allclose([rate, diff], [reported["weighted_score"],comparison[key]["weighted_delta"]], rtol=0, atol=1e-12)
        tally = Counter(r["reward"] for r in rows.values())
        assert tally[1] == reported["wins"] and sum(tally.values()) == size and set(tally) <= {-1,0,1}
        result[key] = dict(score=rate, wins=tally[1], draws=tally[0], losses=tally[-1], games=size,
                           delta=diff, ci=comparison[key]["paired_95_ci"])
        md = [f"# {arm} on {size:,} frozen fixtures", "", "Scores are for the new challenger and the original jointly trained proposer. The first two slots lead.", "",
              "| Seed | Opponent | Our team | Their team | Our four | Their four | Seat | Simulator seed | Outcomes |",
              "|---:|---|---|---|---|---|---|---:|---|"]
        for i,r in sorted(rows.items()):
            outcome = " / ".join({1:"W",0:"D",-1:"L"}[x["reward"]] for x in (r, ref[i]))
            md.append(f"| {r['seed']} | {r['opponent']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} | {outcome} |")
        (study.OUT / f"{key}-team-matrix.md").write_text("\n".join(md)+"\n")
    assert ("confirmation" in result) == (result["screen"]["score"] >= .70)
    return result


def pp(d):
    lo,hi = d["interval"]
    return f"{100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]"


def main():
    weights = data.read(league.OUT / "weights.json")["weights"]
    all_results = {}
    for study in (ppo, deep, coupled, locks):
        assert (study.RUN/"report.status").read_text().strip() == "0"
        row = recount(study, weights)
        row["official"] = official(study, row["selected"], weights)
        all_results[study.OUT.name] = row
    original = data.read(ppo.study.prior.OUT / "verified.json")
    assert original["screen"]["games"] == 640 and original["confirmation"]["games"] == 1280
    decision = data.read(coupled.OUT / "selection.json")
    a = data.read(ppo.OUT / "selection.json")
    c = data.read(deep.OUT / "selection.json")
    diagnostic = data.read(ppo.OUT / "prospective-turns.json")
    d = coupled.study
    md = ["# Which parts of joint training improved full games?", "",
          f"The incumbent that uses its jointly trained head to propose moves and lets search make the final choice scored {original['screen']['weighted_score']:.2%} on 640 development games and {original['confirmation']['weighted_score']:.2%} on 1,280 shifted games. All new studies retained its native preview, five opponents, four seeds, and eight candidates, eight worlds and three turns.", "",
          "## Training both stages on the same terminal outcomes", "",
          f"The jointly optimized proposer and chooser scored **{decision['scores'][d.JOINT]:.2%}** across 128 full games. Training each with the other held at its initial distribution scored **{decision['scores'][d.SEPARATE]:.2%}**. The paired effect of joint training was **{pp(decision['paired'][d.JOINT+'/'+d.SEPARATE])}**. Deploying both joint heads contributed {pp(decision['interaction'])} beyond their individual deployment effects. These intervals resample reciprocal roster pairs within opponent and condition on the four model seeds.", "",
          f"The proposer alone scored {decision['scores'][d.PROPOSE]:.2%}, the conditional chooser alone {decision['scores'][d.CHOOSE]:.2%}, and the original proposer with search {decision['scores'][d.BASE]:.2%}. [Factorial experiment and exact teams](../{coupled.OUT.name}/README.md)", "",
          "## Giving the proposer credit for realized moves", "",
          f"Across two independent 128-game panels, on-policy terminal PPO scored {a['scores'][ppo.study.PG]:.2%}, PPO with paired native endings {a['scores'][ppo.study.BRANCH]:.2%}, and the original proposer {a['scores'][ppo.study.BASE]:.2%}. The additional simulator feedback changed the score by {pp(a['paired'][ppo.study.BRANCH+'/'+ppo.study.PG])}. On {len(diagnostic['boards'])} later training boards, the first matched-outcome update changed a subsequent single-turn intervention's estimated win score by {100*diagnostic['paired']['mean']:+.2f} points relative to ordinary PPO. [Full games and exact team matrix](../{ppo.OUT.name}/README.md) · [Prospective single-turn estimates](../{ppo.OUT.name}/prospective-turns.md)", "",
          f"On the second study’s 128 games, regularized policy improvement scored {c['scores'][deep.study.PUBLIC]:.2%} from public features and {c['scores'][deep.study.DEEP]:.2%} when the final transformer block and joint-action head also trained. The paired architecture change was {pp(c['paired'][deep.study.DEEP+'/'+deep.study.PUBLIC])}. This panel also supplied the coupled-head factorial. [Architecture study and team matrix](../{deep.OUT.name}/README.md)", "",
          "## Frozen benchmark", "", "| Treatment study | Selected | Development, 640 | Shifted matchups, 1,280 |", "|---|---|---:|---:|"]
    for name, row in all_results.items():
        frozen = row["official"]
        rates = [f"{frozen[k]['score']:.2%}" if k in frozen else "—" for k in ("screen","confirmation")]
        md.append(f"| [{name.removeprefix('sketch5-mb-')}](../{name}/README.md) | {row['selected'] or 'None'} | {rates[0]} | {rates[1]} |")
    held = data.read(coupled.OUT / "held-turns.json")
    both, repeat = held["estimates"][d.JOINT], held["estimates"]["split-both"]
    md.extend(["", "## Single moves on held training matchups", "",
               f"On {len(held['results'])} boards whose roster pairing was excluded from the joint fit, the coupled player's one-move gain was {100*both['mean']:+.2f} points against the unchanged search action, with paired 95% interval [{100*both['ci'][0]:+.2f}, {100*both['ci'][1]:+.2f}]. Choosing both decisions on two native draws and scoring on a third yielded {100*repeat['mean']:+.2f} points [{100*repeat['ci'][0]:+.2f}, {100*repeat['ci'][1]:+.2f}]. [Physical decisions and all held boards](../{coupled.OUT.name}/held-turns.md)"])
    md.extend(["", "Every displayed frozen score was recounted from individual game records with matching seeds, seats, rosters, and both submitted fours. Each shifted panel used different roster pairs and simulator seeds. The 16 final-reserve teams remained outside these studies.", "",
               f"[Public move-lock control](../{locks.OUT.name}/README.md) · [Original frozen scores and full matchup comparison](../{ppo.study.prior.OUT.name}/league-comparison.md)"])
    md += ["", f"[Why the final chooser retained search](../{coupled.OUT.name}/authority.md) · [Follow-up sampling experiment](joint-sampling.md)"]
    from plot_mb_joint_execution_credit import main as plot_effects
    plot_effects()
    md[2:2] = ["![Paired full-game effects of training each decision](joint-execution-effects.png)", ""]
    (DEST/"onpolicy-search-credit.md").write_text("\n".join(md)+"\n")
    league.write_locked(DEST/"onpolicy-search-credit.json", all_results)
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()

