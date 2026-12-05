"""Resume the experiment's dependency chain, preserving completed games, checkpoints and failed logs."""
import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

import mb_natural_actor_ppo as actor

PYTHON=sys.executable
SCRIPT=actor.data.ROOT/"scripts"


def stage(folder,key,script,*args):
    status=folder/(key+".status")
    log=folder/(key+".log")
    with (folder/(key+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if status.exists():
            if int(status.read_text())==0:return
            archive=folder/"first-collection-attempt"
            archive.mkdir(exist_ok=True)
            serial=0
            while (archive/(status.name+("" if serial==0 else f".{serial}"))).exists():serial+=1
            suffix="" if serial==0 else f".{serial}"
            status.rename(archive/(status.name+suffix))
            if log.exists():log.rename(archive/(log.name+suffix))
        print("starting",folder.name,key,flush=True)
        with log.open("w") as dest:
            execution=subprocess.run([PYTHON,"-u",str(SCRIPT/script),*map(str,args)],stdout=dest,stderr=subprocess.STDOUT)
        tmp=status.with_suffix(".pending")
        tmp.write_text(str(execution.returncode)+"\n");tmp.replace(status)
        print("finished",folder.name,key,execution.returncode,flush=True)
        execution.check_returncode()


def training(collector):
    folder=actor.RUN
    for key in ("lock","roots","parity","recovery_plan","recovery_smoke"):
        assert int((folder/f"{key}.status").read_text())==0,key
    existing=actor.OUT/"initial-model-recovery.json"
    if not existing.exists():
        models={}
        for p in sorted((folder/"models").glob("*/?-1.pt")):
            a=p.parent.name;s=int(p.stem.split("-")[0])
            row=actor.data.read(actor.OUT/"updates"/a/f"{s}-1.json")
            assert row["episodes"]==(336 if a==actor.ARMS[0] else 32)
            for k in range(row["episodes"]//actor.SHARD):assert actor.shardfile(s,a,0,k).exists()
            models[str(p.relative_to(folder))]=actor.league.v1.filehash(p)
        actor.league.write_locked(existing,models)
    for u in range(actor.UPDATES):
        stage(folder,"collect"+str(u),collector,"collect","--update",u,"--jobs",44)
        assert not actor.tasks(u)
        stage(folder,"fit"+str(u),"train_mb_natural_actor_ppo.py","--update",u,"--jobs",6)
        assert all(actor.ckpt(s,a,u+1).exists() for s in actor.data.SEEDS for a in actor.ARMS)
    for rel,sha in actor.data.read(existing).items():assert actor.league.v1.filehash(folder/rel)==sha


def evaluator(name, filename, jobs):
    folder=actor.data.ROOT/"runs"/name
    track="primary" if name==actor.NAME else "placement"
    stage(folder,"select","validate_mb_actor_after_recovery.py",track,"--jobs",jobs)
    for key in ("screen","report"):
        stage(folder,key,filename,key,"--jobs",jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("track",choices=("train","validate","horizon","shortlist"))
    p.add_argument("--collector", choices=("resume_mb_natural_actor_ppo.py","resume_mb_actor_targets.py","resume_mb_actor_pass.py"),
                   default="resume_mb_natural_actor_ppo.py")
    args=p.parse_args()
    if args.track=="train":training(args.collector)
    elif args.track=="horizon":
        folder=actor.data.ROOT/"runs"/"sketch5-mb-learned-horizon"
        stage(folder,"recovery_plan","resume_mb_learned_horizon.py","plan")
        stage(folder,"select","resume_mb_learned_horizon.py","select","--jobs",22)
        stage(folder,"screen","resume_mb_learned_horizon.py","screen","--jobs",30)
        stage(folder,"report","mb_learned_horizon.py","report")
    else:
        assert all(actor.ckpt(s,a,actor.UPDATES).exists() for s in actor.data.SEEDS for a in actor.ARMS)
        if args.track=="validate":
            evaluator(actor.NAME,"eval_mb_natural_actor_ppo.py",38)
        else:
            evaluator("sketch5-mb-ppo-shortlist","mb_ppo_shortlist.py",25)

