"""Summarize proposal RL, public information checks and verified full-game comparisons."""
from pathlib import Path

import eval_mb_fallen_allies as ko
import mb_pessimistic_proposals as pessimistic
import mb_public_speed_evidence as speed
import mb_public_style_posterior as style

data,league=ko.data,ko.league
coverage=ko.study.parent
OUT=data.ROOT/"results/sketch5-mb-seventy"


def record(folder,file):return data.read(folder/(file+".json"))


def compare(d):
    lo,hi=d["interval"]
    return f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def main():
    arms=[(coverage.OUT,coverage.ARMS,"Two complementary PPO proposals"),
          (pessimistic.OUT,pessimistic.ARMS,"Lower-bound shortlist selection"),(ko.OUT,ko.ARMS,"KO-dependent move power")]
    text=["# Improving the 67.92% PPO/search selector","",
          "Each panel contains 128 full games, with all players in that panel seeing the same seed, native preview, team pair and league opponent. The three panels use different team pairings. Both search champions count for 32.5% each on the frozen league. The score target is 70% on 640 frozen games and on an independent 1,280.","",
          "| Study | Candidate | Panel score | Change vs reference, points [paired 95%] | Frozen 640 | Independent 1,280 |",
          "|---|---|---:|---:|---:|---:|"]
    schedules=[]
    for folder,variants,title in arms:
        r=record(folder,"selection");v=record(folder,"verified");base=variants[0]
        schedules.append({tuple(sorted((q["own"],q["foe"]))) for q in r["fixtures"]})
        for arm in variants:
            d=r["paired"].get(arm+"/"+base)
            frozen="67.92%" if arm==base else "—";confirm="—"
            if arm==r["selected"]:
                assert v["screen"]["games"]==640
                frozen=f"{v['screen']['weighted_score']:.2%}"
                if v["confirmation"]:
                    assert v["confirmation"]["games"]==1280
                    confirm=f"{v['confirmation']['weighted_score']:.2%}"
            text.append(f"| [{title}](../{folder.name}/README.md) | {arm} | {r['scores'][arm]:.2%} | {compare(d) if d else 'Reference'} | {frozen} | {confirm} |")
    assert all(len(p)==64 for p in schedules) and all(schedules[i].isdisjoint(schedules[j]) for i in range(3) for j in range(i))
    pool=record(coverage.OUT,"pool-audit");games=record(coverage.OUT,"returns")["games"];delta=pool["point"][-1]-pool["point"][0]
    lo,hi=pool["paired_ci"][-1]
    text+=["","## What the native branches taught us","",
           f"We played {games:,} matched terminal continuations. On the {len(pool['boards'])} held champion boards, offering all six outsiders changed split-draw gain by {100*delta:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] compared with the incumbent's two. Both learned PPO players still received two slots at deployment. [Paired branch results and actual commands](../{coverage.OUT.name}/pool-audit.md)"]
    for folder,title,metric in ((speed.OUT,"Speed evidence","Brier loss"),(style.OUT,"Opponent style","log loss")):
        r=record(folder,"decision")
        a=r["metrics"]["held"]["all"] if folder==speed.OUT else r["stats"]["held"]
        ds=a["delta"] if folder==speed.OUT else a["delta"][1]
        ci=a["ci"] if folder==speed.OUT else a["ci"][1]
        text+=["",f"{title} changed held-out {metric} by {ds:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]. The locked decision was {'advance' if r['advance'] else 'stop before full games'}. [Public-information diagnostic](../{folder.name}/README.md)"]
    notes=record(ko.OUT,"replays")
    constrained=data.ROOT/"results/sketch5-mb-search-guided-heads"
    if (constrained/"verified.json").exists():
        r=record(constrained,"selection")
        d=r["paired"]["replicatedseparateproposer/nativefallencounter"]
        j=r["paired"]["jointproposerwithsearch/replicatedseparateproposer"]
        text.extend(["","## Independent proposer replication","",
                     f"With search selecting the final move on fresh teams, the separately trained proposer changed score by {compare(d)} points versus the corrected incumbent. Using joint training to set its shortlist changed score by {compare(j)} points compared with separate training. [Guarded and unguarded results with exact teams](../{constrained.name}/README.md)"])
    width=data.ROOT/"results/sketch5-mb-joint-proposal-width"
    if (width/"verified.json").exists():
        r=record(width,"selection")
        rates=r["scores"]
        d=r["paired"]["fourlearnedjointoutsiders/fourjointoutsiders"]
        text.extend(["","## Changing how many move pairs PPO supplies","",
                     f"On 128 new games the original two slots scored {rates['nativefallencounter']:.2%}, four fixed PPO slots {rates['fourjointoutsiders']:.2%}, six slots {rates['sixjointoutsiders']:.2%}, and four learned slots {rates['fourlearnedjointoutsiders']:.2%}. At the same width, learned minus fixed selection was {compare(d)} points. [Actual new commands played and exact teams](../{width.name}/README.md)"])
    learned=data.ROOT/"results/sketch5-mb-coupled-shortlist-choice"
    if (learned/"verified.json").exists():
        r=record(learned,"selection")
        d=r["paired"]["coupledshortlistchoice/independentshortlistchoice"]
        text.extend(["","## Training the proposer and final choice together","",
                     f"On 128 fresh games the jointly trained heads scored {r['scores']['coupledshortlistchoice']:.2%}, the separately trained heads scored {r['scores']['independentshortlistchoice']:.2%}, and corrected search scored {r['scores']['nativefallencounter']:.2%}. The paired change for joint versus separate training was {compare(d)} points. [Training objective, ablations and exact teams](../{learned.name}/README.md)"])
    combined=data.ROOT/"results/sketch5-mb-fallen-ppo-proposals"
    if (combined/"verified.json").exists():
        r=record(combined,"selection")
        schedule={tuple(sorted((q["own"],q["foe"]))) for q in r["fixtures"]}
        assert len(schedule)==64 and all(schedule.isdisjoint(x) for x in schedules)
        d=r["paired"]["fallenchallengerproposals/nativefallencounter"]
        text.extend(["","## Does training the proposer help after repairing search?","",
                     f"The independent selection panels chose {r['proposer']}. On 128 new games, it scored {r['scores']['fallenchallengerproposals']:.2%} with corrected KO counts, versus {r['scores']['nativefallencounter']:.2%} for the corrected player with its original proposer. The paired change was {compare(d)} points. [All four controls and the full team matrix](../{combined.name}/README.md)"])
    text+=["",f"The native KO-state and move-ranking corrections reproduced {notes['identical'][3]} of {notes['no_exposure']} complete control transcripts when neither team sheet included Last Respects or Supreme Overlord. [Matched replays and single-turn interventions](../{ko.OUT.name}/replays.md)","",
           "The exact full-game team and four matrices are available for the [PPO proposal](../"+coverage.OUT.name+"/team-matrix.md), [offline value](../"+pessimistic.OUT.name+"/team-matrix.md), and [KO-state](../"+ko.OUT.name+"/team-matrix.md) experiments. [Verified development leaderboard](joint-training.md)"]
    (OUT/"champion-challengers.md").write_text("\n".join(text)+"\n");print("\n".join(text),flush=True)


if __name__=="__main__":main()

