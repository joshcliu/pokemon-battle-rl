"""Recount the paired sampling trial and its independent benchmark, if unlocked."""
import eval_mb_interaction_prioritized_heads as trial
import report_mb_onpolicy_search_studies as verify

data, league = trial.data, trial.league
OUT = verify.DEST


def main():
    assert (trial.RUN/"report.status").read_text().strip()=="0"
    pilot=trial.study.pilot
    assert (pilot.RUN/"report.status").read_text().strip()=="0"
    sampled=data.read(pilot.OUT/"sampling.json")
    gate=data.read(trial.OUT/"decision.json")
    d=trial.study
    incumbent=data.read(d.previous.old.prior.OUT/"verified.json")
    original=data.read(d.previous.OUT/"selection.json")
    previous=d.previous
    observations=data.read(previous.OUT/"authority.json")["Fitting"]["records"]
    n=sum(r["signal"] for r in observations)
    md=["# Joint training for the proposer and final move selector", "",
        f"The first jointly trained pair scored {original['scores'][previous.JOINT]:.2%} on 128 full games, versus {original['scores'][previous.SEPARATE]:.2%} for separate training and {original['scores'][previous.BASE]:.2%} for the unchanged player. Only {n} of {len(observations)} training positions gave the conditional selector a nonzero three-draw terminal contrast. [Original factorial](../{previous.NAME}/README.md) · [Decision-level diagnostic](../{previous.NAME}/authority.md)", "",
        f"On the same 64 fitting games, choosing turns where the two decisions could interact found a position in {gate['eligible']} games. The final selector received different terminal return estimates in **{gate['new_signal']} games**, compared with **{gate['old_signal']}** under the proposer-only sampling rule. Selecting the final move from two native endings and scoring on the third changed the opportunity estimate by {100*(sampled['rates'][1]-sampled['rates'][0]):+.2f} points [{100*sampled['paired_interval'][0]:+.2f}, {100*sampled['paired_interval'][1]:+.2f}]. [Pilot and all 64 team pairings](../{pilot.NAME}/README.md)", ""]
    record=dict(pilot=gate)
    if gate["proceed"]:
        w=data.read(league.OUT/"weights.json")["weights"]
        z=verify.recount(trial,w)
        record["validation"]=z
        frozen=verify.official(trial,z["selected"],w)
        record["frozen"]=frozen
        result=data.read(trial.OUT/"selection.json")
        md+=["## Full-game test", "",
             f"Each policy used one training board from each of the same 256 games and three matched native endings per distinct move. We used {data.read(trial.OUT/'inputs.json')['unused_before_lock']} previously unused roster pairings as the selection pool and locked 64 of them in both directions before the pilot finished.", "",
             "| Policy | Weighted full-game score |","|---|---:|"]
        md.extend(f"| {title} | {z['scores'][arm]:.2%} |" for arm,title in zip(trial.ARMS,trial.TITLES,strict=True))
        md+=["","| Effect on the new 128 games | Paired difference [95%] |","|---|---:|"]
        for title,arm in (("Changing the sampler for the jointly trained pair",d.OLD),("Joint versus separate fitting on the new boards",d.SEPARATE),
                          ("Adding the trained final chooser",d.PROPOSE)):
            md.append(f"| {title} | {verify.pp(result['paired'][d.JOINT+'/'+arm])} |")
        md+=["",f"The locked full-game decision was **{z['selected'] or 'no promotion'}**. [Exact teams and submitted lineups](../{trial.OUT.name}/team-matrix.md) · [All paired games and training choices](../{trial.OUT.name}/README.md)"]
        for key,score in frozen.items():
            md.append(f"\nOn {score['games']:,} frozen {key} games the selected pair scored **{score['score']:.2%}** ({score['wins']} wins, {score['draws']} draws, {score['losses']} losses). [Exact fixtures](../{trial.OUT.name}/{key}-team-matrix.md)")
    else:
        md+=["The pilot did not clear its prospectively locked feedback-density threshold. [Decision and training protocol](../"+trial.OUT.name+"/README.md)"]
    md+=["", f"The established reference scored {incumbent['screen']['weighted_score']:.2%} on the 640-game development league and {incumbent['confirmation']['weighted_score']:.2%} on the 1,280 shifted games. The frozen benchmark uses model seeds 2–5, five weighted opponents, the native BC team-preview policy and the same eight-candidate, eight-world, three-turn search throughout. [All on-policy and transformer comparisons](onpolicy-search-credit.md)"]
    league.write_locked(OUT/"joint-sampling.json",record)
    comparison = d.previous.old.prior.OUT
    if (comparison/"shifted-proposer-control.json").exists():
        control = data.read(comparison/"shifted-proposer-control.json")
        sep,joint = control["rates"]
        diff = control["difference"]
        lo,hi = diff["paired_95_ci"]
        md += ["", f"On the 1,280 shifted fixtures, the archived separate proposer scored {sep:.2%} and the archived joint proposer {joint:.2%}. With the same final search selector the joint-training effect was {100*diff['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. This is a secondary control scheduled after both development scores were known. [Full matchup comparison](../{comparison.name}/shifted-proposer-control.md)"]
    (OUT/"joint-sampling.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    main()

