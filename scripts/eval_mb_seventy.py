"""Compare challengers with the frozen league and verify qualifying policies on fresh pairings."""
import argparse
import functools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mb_benchmark_league as league
import mb_archive_advantage as archive
import mb_deployed_policy_search as deployed
import mb_grounded_joint as grounded
import mb_contextual_credit as contextual
import train_mb_contextual_pair as contextual_ppo
import train_mb_paired_improvement as paired
import train_mb_command_coverage as coverage
import mb_policy_ensemble as ensemble
import train_mb_tactical_effects as tactical
import mb_joint_search_value as joint_value
import mb_tactical_trust as trust
import train_mb_visited_transformer as visited
import mb_reply_conditioned_prior as reply
import mb_rectangle_ppo as rectangle
import train_mb_search_policy_ppo as search_ppo
from compare_mb_benchmark_league import compare
from mb_pair_policy import SEEDS,make_policy
from report_mb_benchmark_league import score
from train_mb_pair_ppo import init

OUT=league.ROOT/"results/sketch5-mb-seventy"
ORIGINAL=league.battle_policy
SEARCH_STEPS={"search4":4096,"search16":16384,"search65":65536}
GROUNDED={"grounded0":0,"grounded4":2,"grounded16":8}
PAIRED=(*paired.ARMS,"pairedadditive","pairedreplay")

@functools.lru_cache(maxsize=8)
def weights(arm,seed):
    if arm in rectangle.ARMS:
        return rectangle.actor(seed,arm,rectangle.trainer.UPDATES).requires_grad_(False)
    if arm=="archive":
        return json.loads((archive.OUT/"scale.json").read_text())["scale"]
    if arm in SEARCH_STEPS:
        return search_ppo.actor(seed,SEARCH_STEPS[arm]//search_ppo.BLOCK).requires_grad_(False)
    return json.loads((deployed.OUT/"policy.json").read_text())["weights"]

def label(arm,mode):
    return f"mb70-{arm}-{mode}"

def checkpoint(arm):
    if arm in visited.ARMS:return str(visited.checkpoint("{seed}",arm))
    if arm in trust.ARMS:return str(trust.checkpoint("{seed}",arm))
    if arm==joint_value.ARM:return str(joint_value.checkpoint("{seed}"))
    if arm in tactical.ARMS:return str(tactical.checkpoint("{seed}",arm))
    if arm in ensemble.ARMS:return str(ensemble.checkpoint("{seed}",arm))
    if arm in coverage.ARMS:return str(coverage.checkpoint("{seed}",arm))
    if arm in PAIRED:return str(paired.checkpoint("{seed}",arm))
    if arm in rectangle.ARMS:
        return str(rectangle.ckpt("{seed}",arm,rectangle.trainer.UPDATES))
    if arm=="archive":return str(archive.checkpoint("{seed}"))
    if arm=="context":return str(contextual.checkpoint("{seed}"))
    if arm=="reply":return str(reply.weights("{seed}"))
    if arm=="context4":return str(contextual_ppo.checkpoint("{seed}",2))
    if arm in GROUNDED:return str(grounded.checkpoint("{seed}",GROUNDED[arm]))
    if arm in SEARCH_STEPS:return str(search_ppo.checkpoint("{seed}",SEARCH_STEPS[arm]//search_ppo.BLOCK))
    return str(deployed.OUT/"policy.json")

def play(job):
    arm,task=job
    def factory(kind,seed,own,foe,role,ck=None):
        if role!="candidate" or arm=="parent":return ORIGINAL(kind,seed,own,foe,role,ck)
        if arm in visited.ARMS:return visited.policy(seed,own,foe,kind,arm)
        if arm in trust.ARMS:return trust.policy(seed,own,foe,kind,arm)
        if arm==joint_value.ARM:return joint_value.policy(seed,own,foe,kind)
        if arm in tactical.ARMS:return tactical.policy(seed,own,foe,kind,arm)
        if arm in ensemble.ARMS:return ensemble.policy(seed,own,foe,kind,arm)
        if arm in coverage.ARMS:return coverage.deployment(seed,own,foe,kind,arm)
        if arm in PAIRED:return paired.deployment(seed,own,foe,kind,arm)
        if arm in rectangle.ARMS or arm in SEARCH_STEPS:return make_policy(weights(arm,seed),seed,own,foe,kind)
        if arm=="archive":return archive.policy(seed,own,foe,kind,weights(arm,seed))
        if arm=="context":return contextual.policy(seed,own,foe,kind)
        if arm=="reply":return reply.policy(seed,own,foe,kind)
        if arm=="context4":return contextual_ppo.policy(seed,own,foe,kind,2)
        if arm in GROUNDED:return grounded.policy(seed,own,foe,kind,GROUNDED[arm])
        return deployed.policy(seed,own,foe,kind,weights(arm,seed))
    with patch.object(league,"battle_policy",factory):
        league.play(task)

def tasks(arm,mode,panel):
    name="round2-"+mode if arm=="parent" else label(arm,mode)
    ck=None if arm=="parent" else checkpoint(arm)
    if ck is not None:
        files={Path(ck.format(seed=s)) for s in SEEDS}
        files.update((league.OUT/"weights.json",league.ROOT/"scripts/mb_pair_policy.py"))
        if arm=="archive":
            files.update((archive.OUT/"scale.json",league.ROOT/"scripts/mb_archive_advantage.py",
                          league.ROOT/"scripts/mb_counterfactual.py"))
        if arm in coverage.ARMS:
            files.update(league.ROOT/"scripts"/name for name in ("train_mb_command_coverage.py","mb_command_coverage.py",
                         "train_mb_paired_improvement.py","mb_contextual_credit.py","mb_grounded_joint.py","train_mb_contextual_pair.py"))
            files.update((coverage.bank.OUT/"fit-inputs.json",coverage.bank.OUT/"decision.json"))
        if arm in ensemble.ARMS:
            files.update((league.ROOT/"scripts/mb_policy_ensemble.py",ensemble.OUT/"ensemble.json",ensemble.OUT/"inputs.json"))
            files.update(ensemble.expert.round_dir(2)/f"policy-{s}.pt" for s in SEEDS)
        if arm in tactical.ARMS:
            files.update(league.ROOT/"scripts"/name for name in ("train_mb_tactical_effects.py","mb_tactical_features.py","mb_tactical_data.py"))
            files.update((tactical.data.OUT/"fit-inputs.json",tactical.data.OUT/"selection.json"))
            files.update(tactical.expert.round_dir(2)/f"policy-{s}.pt" for s in SEEDS)
        if arm==joint_value.ARM:
            files.update((league.ROOT/"scripts/mb_joint_search_value.py",joint_value.OUT/"selection.json",joint_value.OUT/"inputs-v2.json"))
            files.update(joint_value.expert.round_dir(2)/f"policy-{s}.pt" for s in SEEDS)
        if arm in trust.ARMS:
            files.update((league.ROOT/"scripts/mb_tactical_trust.py",league.ROOT/"scripts/train_mb_tactical_effects.py",
                          league.ROOT/"scripts/mb_tactical_features.py",trust.OUT/"inputs.json",tactical.data.OUT/"selection.json"))
            files.update(tactical.expert.round_dir(2)/f"policy-{s}.pt" for s in SEEDS)
        if arm in visited.ARMS:
            files.update(league.ROOT/"scripts"/n for n in ("train_mb_visited_transformer.py","mb_visited_transformer_data.py",
                         "mb_contextual_credit.py","mb_joint_search_value.py","mb_tactical_trust.py"))
            files.update((visited.data.OUT/"data-inputs.json",visited.data.OUT/"fit-inputs.json"))
            files.update(visited.data.probe.expert.round_dir(2)/f"policy-{s}.pt" for s in SEEDS)
        if arm in PAIRED:
            files.update(league.ROOT/"scripts"/name for name in ("train_mb_paired_improvement.py","mb_contextual_credit.py",
                        "mb_grounded_joint.py","train_mb_contextual_pair.py","mb_paired_improvement_bank.py"))
            files.update((paired.bank.OUT/"fit-inputs.json",paired.bank.OUT/"screen-decision.json"))
        if arm=="pairedadditive":
            files.update((paired.bank.OUT/"additive-inputs.json",paired.bank.OUT/"additive-decision.json",
                          league.ROOT/"scripts/train_mb_factored_credit.py"))
        if arm=="pairedreplay":
            folder=league.ROOT/"results/sketch5-mb-credit-replay"
            files.update((folder/"inputs.json",folder/"decision.json",league.ROOT/"scripts/train_mb_change_replay.py"))
        if arm=="deployed":files.add(league.ROOT/"scripts/mb_deployed_policy_search.py")
        if arm=="context":files.add(league.ROOT/"scripts/mb_contextual_credit.py")
        if arm=="reply":
            files.update((league.ROOT/"scripts/mb_reply_conditioned_prior.py",league.ROOT/"scripts/mb_reply_credit.py",league.ROOT/"scripts/mb_contextual_credit.py"))
            files.update(reply.replies.checkpoint(s) for s in SEEDS)
            files.update(contextual.checkpoint(s) for s in SEEDS)
        if arm=="context4":files.update((league.ROOT/"scripts/mb_contextual_credit.py",league.ROOT/"scripts/train_mb_contextual_pair.py",league.ROOT/"scripts/mb_grounded_joint.py"))
        if arm in rectangle.ARMS:files.add(league.ROOT/"scripts/mb_rectangle_ppo.py")
        if arm in SEARCH_STEPS:files.add(league.ROOT/"scripts/train_mb_search_policy_ppo.py")
        if arm in GROUNDED:
            files.update((league.ROOT/"scripts/mb_grounded_joint.py",league.ROOT/"scripts/mb_counterfactual.py"))
        league.write_locked(OUT/"versions"/(arm+".json"),
                            {str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in files})
    _,jobs=league.prepare(SimpleNamespace(mode=mode,label=name,checkpoint=ck,seeds=SEEDS,panel=panel))
    return [(arm,t) for t in jobs]

def evaluate(arms,panel,workers):
    seeds=list(SEEDS)
    modes=("actor","heuristic") if panel=="screen" else ("heuristic",)
    jobs=[job for arm in arms for mode in modes for job in tasks(arm,mode,panel)]
    if panel=="full":jobs.extend(tasks("parent","heuristic",panel))
    jobs.sort(key=lambda x:(-league.OPPONENTS.index(x[1][6]),x[1][4],x[0]))
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for i,_ in enumerate(pool.map(play,jobs),1):
            if i%128==0:print(i,"/",len(jobs),flush=True)
    if panel=="full":score("round2-heuristic","full",seeds)
    promoted=[]
    for arm in arms:
        result={}
        for mode in modes:
            name=label(arm,mode)
            result[mode]=score(name,panel,seeds)
            result[mode]["against_parent"]=compare("round2-"+mode,name,panel,seeds)
            if mode=="heuristic" and result[mode]["weighted_score"]>=.70:promoted.append(arm)
        league.v1.save(OUT/f"{arm}-{panel}.json",result)
    if set(rectangle.ARMS)<=set(arms):
        league.v1.save(OUT/f"four-vs-two-{panel}.json",
              {m:compare(label("two",m),label("four",m),panel,seeds) for m in modes})
    return promoted

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--arms",nargs="+",choices=("two","four","deployed","archive","context","context4","reply",joint_value.ARM,*SEARCH_STEPS,*GROUNDED,*PAIRED,*coverage.ARMS,*ensemble.ARMS,*tactical.ARMS,*trust.ARMS,*visited.ARMS),required=True)
    ap.add_argument("--jobs",type=int,default=32)
    args=ap.parse_args()
    init()
    promoted=evaluate(args.arms,"screen",args.jobs)
    if promoted:
        evaluate(promoted,"full",args.jobs)
        # Only summarize fresh games after play. The benchmark lock records the original panels.
        with patch.dict(league.PANELS,{"confirmation":(5,9)}):
            score("round2-heuristic","confirmation",list(SEEDS))
            for arm in promoted:
                name=label(arm,"heuristic")
                result=score(name,"confirmation",list(SEEDS))
                result["against_parent"]=compare("round2-heuristic",name,"confirmation",list(SEEDS))
                league.v1.save(OUT/f"{arm}-confirmation.json",result)

if __name__=="__main__":main()

