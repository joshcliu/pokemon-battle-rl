"""Verify paired full-game scores and audit branch decisions on separate tournament matchups."""
import argparse
import json
from collections import defaultdict

import numpy as np
import mb_benchmark_league as league
import mb_policy_ensemble as ensemble
import mb_joint_search_value as calibration
import mb_tactical_trust as trust
import train_mb_visited_transformer as visited
import train_mb_tactical_effects as tac
from compare_mb_benchmark_league import compare
from eval_mb_seventy import OUT,label
from report_mb_benchmark_league import read_rows
from train_mb_pair_ppo import init


def read(path):
    return json.loads(path.read_text())


def diagnostic(rows):
    weights=read(league.OUT/"weights.json")["weights"]
    by_fixture=defaultdict(list)
    for seed in rows:
        for sim,op,before,after,difference in seed["rows"]:
            by_fixture[op,sim].append(difference)
    assert len(by_fixture)==40 and all(len(v)==4 for v in by_fixture.values())
    rng=np.random.default_rng(79206521)
    boot=np.zeros(20000)
    observed=0.
    for op,weight in weights.items():
        values=[np.mean(v) for (o,_),v in by_fixture.items() if o==op]
        observed+=weight*np.mean(values)
        boot+=weight*rng.choice(values,size=(len(boot),len(values))).mean(1)
    return dict(gain=float(observed),paired_95=np.quantile(boot,[.025,.975]).tolist(),
                changed_per_seed=float(np.mean([x["changed"] for x in rows])))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("study",choices=("ensemble","tactical","calibration","trust","visited"))
    args=ap.parse_args()
    init()
    options={"ensemble":(ensemble,ensemble.ARMS,["fit","score"]),
             "tactical":(tac.data,tac.ARMS,["recharge","collect-v3","fit-v3","score-v3"]),
             "calibration":(calibration,[calibration.ARM],["features-v2","score-v2","audit-v3"]),
             "trust":(trust,trust.ARMS,["calibrate","score"]),
             "visited":(visited.data,visited.ARMS,["smoke","roots","terminal","fit","score"])}
    study,arms,stages=options[args.study]
    status={s:int((study.RUN/(s+".status")).read_text()) for s in stages}
    assert all(v==0 for v in status.values())
    weights=read(league.OUT/"weights.json")["weights"]
    result=dict(status=status,checkpoint_seeds=list(league.SEEDS),weights=weights)
    if args.study=="calibration":
        result.update(selection=read(study.OUT/"selection.json"),diagnostic=read(study.OUT/"diagnostic.json"))
        assert len(read(study.OUT/"fit.json")["fixtures"])==512
        if result["selection"]["scale"]==0:
            result["decision"]="zero correction selected; searched policy reproduces original by construction"
            league.v1.save(study.OUT/"verified.json",result)
            print(result["decision"],flush=True)
            return
    league_summary={}
    for arm in arms:
        spec=read(OUT/"versions"/(arm+".json"))
        assert all(league.v1.filehash(league.ROOT/p)==v for p,v in spec.items())
        summary={}
        for mode in ("actor","heuristic"):
            baseline=read_rows("round2-"+mode,"screen",league.SEEDS)
            scores=read(OUT/f"{arm}-screen.json")[mode]
            candidate=read_rows(label(arm,mode),"screen",league.SEEDS)
            assert len(candidate)==len(baseline)==scores["games"]==640
            if args.study=="calibration" and mode=="actor":
                assert all(a["reward"]==b["reward"] and a["turns"]==b["turns"] for a,b in zip(candidate,baseline,strict=True))
            gain=compare("round2-"+mode,label(arm,mode),"screen",league.SEEDS)
            assert json.loads(json.dumps(gain))==scores["against_parent"]
            counts={op:sum((r["reward"]+1)/2 for r in candidate if r["opponent"]==op) for op in weights}
            score=sum(weights[k]*v/128 for k,v in counts.items())
            assert np.isclose(score,scores["weighted_score"])
            summary[mode]=dict(win_score=score,win_equivalents=counts,paired_change=gain["weighted_delta"],
                               paired_95=gain["paired_95_ci"],seconds_per_decision=scores["median_candidate_decision_s"],
                               champion_wins=sum(r["reward"]==1 and r["opponent"] in league.OLD for r in candidate),
                               champion_draws=sum(r["reward"]==0 and r["opponent"] in league.OLD for r in candidate))
        if summary["heuristic"]["win_score"]>=.7:
            confirmation=read(OUT/f"{arm}-confirmation.json")
            assert confirmation["games"]==1280
            summary["fresh_confirmation"]=confirmation
        league_summary[arm]=summary
    result["league"]=league_summary
    if len(arms)==2:
        result["paired_arms"]={mode:compare(label(arms[0],mode),label(arms[1],mode),"screen",league.SEEDS) for mode in ("actor","heuristic")}
    if args.study=="trust":
        audit=read(study.OUT/"trust.json")
        assert len(audit["fixtures"])==88
        for key in ("tacticalterminal-bounded","tacticaleffects-bounded"):
            assert audit["results"][key]["maximum_kl"]<=.0500001
        result["measured_changes"]=audit["results"]
        result["paired_controls"]={a+"-vs-"+b:{mode:compare(label(b,mode),label(a,mode),"screen",league.SEEDS)
            for mode in ("actor","heuristic")} for a,b in (("tacticaleffects","terminal28"),("trusteffects","trustterminal"),
            ("trusteffects","tacticaleffects"),("terminal28","tacticalterminal"))}
    if args.study=="visited":
        evidence=read(study.OUT/"data.json")
        assert evidence["fit"]==192 and evidence["validation"]==40
        assert evidence["total"]==evidence["new_terminal_games"]+evidence["archived"]+evidence["shared_across_paths"]
        for row in evidence["fixtures"]:
            for source in visited.data.PATHS:
                assert np.asarray(row[source]["outcomes"]).shape==(4,row["width"])
        assert all(read(study.OUT/f"{a}-{s}.json")["block_l2_change"]>0 for a in arms for s in league.SEEDS)
        result.update(branch_comparison=read(study.OUT/"validation.json"),
                      training_data={k:v for k,v in evidence.items() if k!="fixtures"})
    if args.study=="tactical":
        data=read(study.OUT/"data.json")
        assert len(data["fixtures"])==2240 and data["authentic"]==472
        fit=read(study.OUT/"fit.json")
        result.update(training_positions=fit["training"],validation_positions=fit["validation"],rosters=fit["fit_validation_rosters"],
                      fresh_terminal_draws=data["independent_terminal"],diagnostics={})
        for arm,metrics in fit["metrics"].items():
            audit=diagnostic(metrics["heldout"])
            for field in ("eligible_boards","replicated_slot_reversals","parent_got_both","learner_got_both"):
                audit[field]=sum(x.get(field,0) for x in metrics["crossovers"])
            result["diagnostics"][arm]=audit
    elif args.study=="ensemble":
        fit=read(study.OUT/"training.json")
        assert fit["fit"]==384 and fit["validation"]==88
        result.update(training_positions=fit["fit"],validation_positions=fit["validation"])
    league.v1.save(study.OUT/"verified.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()

