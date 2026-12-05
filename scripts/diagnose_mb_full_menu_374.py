"""Measure available single-decision gains on the same 374 boards using independent draws."""
import argparse

import numpy as np
import mb_full_menu_374 as tr

full, wide, study, data, league = tr.full, tr.wide, tr.study, tr.data, tr.league


def main():
    assert (tr.RUN/"fit.status").read_text().strip()=="0"
    cfg = data.read(tr.OUT/"inputs.json")
    fit = data.read(tr.OUT/"training.json")
    held = {r["index"]: r for r in fit["rows"]}
    diagnostics = []
    with tr.locations():
        for row in cfg["training"]:
            i = row["index"]
            packet = data.read(wide.menuspath(i))
            subsets = wide.groups(packet)[:3]
            reference = tuple(packet["original"][0][0])
            outcomes = []
            for d in wide.DRAWS:
                old = data.read(study.endpoint(i,packet["frame"],d))
                expanded = data.read(wide.drawpath(i,d))
                assert old["digest"]==expanded["digest"]==packet["digest"]
                v = {tuple(a): y for acts, ys in zip(packet["original"],old["scores"],strict=True)
                     for a,y in zip(acts,ys,strict=True)}
                for a,y in zip(wide.new_orders(packet),expanded["scores"][0],strict=True):
                    assert v.setdefault(a,y)==y
                outcomes.append(v)
            gains=[]
            for options in subsets:
                splits=[]
                for test in range(3):
                    chosen=max(options, key=lambda a: sum(v[a] for j,v in enumerate(outcomes) if j!=test))
                    splits.append(outcomes[test][chosen]-outcomes[test][reference])
                gains.append(float(np.mean(splits)))
            gains.extend(held[i]["gains"][2:])
            gains += [gains[2]-gains[0], gains[2]-gains[1], gains[2]-gains[4]]
            diagnostics.append(dict(index=i,seed=row["seed"],op=row["op"],gains=gains,widths=[len(v) for v in subsets]))
    weights = data.read(league.OUT/"weights.json")["weights"]
    point=np.zeros(8); boot=np.zeros((16000,8));rng=np.random.default_rng(58317046)
    for k in data.SEEDS:
        for op,w in weights.items():
            x=np.array([r["gains"] for r in diagnostics if r["seed"]==k and r["op"]==op])
            point+=w*x.mean(0)/len(data.SEEDS)
            boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)/len(data.SEEDS)
    labels=("narrow","incumbent_eight","both_menus","independent","joint","all_minus_narrow","all_minus_incumbent","all_minus_joint")
    effects={name:dict(delta=float(point[j]),interval=np.quantile(boot[:,j],[.025,.975]).tolist()) for j,name in enumerate(labels)}
    for short,arm in (("independent",full.INDEPENDENT),("joint",full.JOINT)):
        np.testing.assert_allclose(effects[short]["delta"],fit["effects"][arm]["delta"],atol=1e-12,rtol=0)
    league.write_locked(tr.OUT/"opportunity.json",dict(boards=len(diagnostics),effects=effects,rows=diagnostics))
    display=full.primary.ev.display
    md=["# Could a better choice at these positions improve the terminal outcome?", "",
        f"Each of {len(diagnostics)} distinct training-roster games supplied its first disagreement and three matched native outcomes for each distinct physical order. The rollout selector chose using two draws per action and was scored on the unused draw, averaging all three splits. The two fitted policies used only public features on positions whose two rosters had been excluded from fitting.", "",
        "| Rule on the single recorded decision | Terminal score change vs ordinary move, points [95%] |","|---|---:|"]
    for key,title in zip(labels[:5],("Rollout selection among the narrow override routes","Rollout selection among the incumbent menu's orders","Rollout selection among both menus' orders","Independent heads with both rosters excluded","Joint heads with both rosters excluded"),strict=True):
        md.append(f"| {title} | {display(effects[key])} |")
    md+=["",f"Opening both complete menus for rollout selection changed the held-draw gain by {display(effects['all_minus_narrow'])} points relative to the narrow choices, and by {display(effects['all_minus_incumbent'])} over the complete incumbent menu. These measurements use the incumbent for all further turns after the single intervention. The rollout selector receives training-only outcome information. It measures the advantage available at these disagreements and does not measure a deployed player's win rate.", "",
         "[From-preview evaluation](README.md) · [Positions and measured effects](opportunity.json)"]
    (tr.OUT/"opportunity.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


def by_opponent():
    import eval_mb_full_menu_374 as ev

    rows = data.read(tr.OUT/"opportunity.json")["rows"]
    fixtures = data.read(tr.OUT/"selection.json")["fixtures"]
    candidate = ev.ALL.index(ev.IND)
    baseline = ev.ALL.index(ev.BASE)
    rng = np.random.default_rng(884107)
    lines = [
        "# Where the wider chooser gained games", "",
        "Independent training gained six net wins over ordinary search. Both search champions finished with exactly the same aggregate record against the independent heads as against ordinary search. This table also splits the training-only decision diagnostic by opponent to identify where additional simulations might help.", "",
        "| Opponent | Training positions | Full-game results flipped, loss to win / win to loss | Two-rollout choice from both menus, gain [95%] | Independent head, gain [95%] |",
        "|---|---:|---:|---:|---:|",
    ]
    for opponent in sorted({row["op"] for row in rows}):
        boards = [r for r in rows if r["op"] == opponent]
        point = np.zeros(2)
        samples = np.zeros((16000, 2))
        for seed in data.SEEDS:
            gains = np.array([r["gains"][2:4] for r in boards if r["seed"] == seed])
            point += gains.mean(0) / len(data.SEEDS)
            indices = rng.integers(len(gains), size=(len(samples), len(gains)))
            samples += gains[indices].mean(1) / len(data.SEEDS)
        bounds = np.quantile(100 * samples, [.025, .975], axis=0)
        cells = [f"{100 * point[j]:+.2f} [{bounds[0, j]:+.2f}, {bounds[1, j]:+.2f}]" for j in range(2)]
        scores = [r["scores"] for r in fixtures if r["op"] == opponent]
        better = sum(s[candidate] > s[baseline] for s in scores)
        worse = sum(s[candidate] < s[baseline] for s in scores)
        lines.append(f"| {opponent} | {len(boards)} | {better} / {worse} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "These exploratory intervals resample positions within checkpoint seed and weight the four seeds equally. There is one recorded disagreement per training-roster game. The rollout selector chooses using two native terminal outcomes per action and scores on the third. The trained head uses only public inputs with both rosters excluded from fitting. Each estimate measures one decision with the original continuation policy. The full-game flips come from evaluation rosters.", "",
        "[Overall single-decision diagnostic](opportunity.md) · [All underlying single-decision measurements](opportunity.json) · [Full-game results](README.md)",
    ]
    (tr.OUT/"opponent-diagnostic.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--by-opponent", action="store_true")
    args = parser.parse_args()
    data.init()
    if args.by_opponent:
        by_opponent()
    else:
        main()

