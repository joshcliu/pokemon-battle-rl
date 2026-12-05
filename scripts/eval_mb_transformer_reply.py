"""Apply the contextual response model only inside the candidate's public search."""
import argparse
import functools
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import eval_mb_joint_response as joint
import train_mb_transformer_reply as train

tokens=train.tokens
data=tokens.data
ev=joint.ev
league=ev.league
BASE_HELPER=data.helper


def helper():
    src=BASE_HELPER().read_text()
    line="const logit=replyFeatures.adjusted(b,side,i,o,token,belief);"
    each='for(const y of ordered(ys,key+"-1")){'
    assert src.count(line)==src.count(each)==1
    lib=data.ROOT/"simulator/league_token_response.cjs"
    src="const contextualReply=require("+json.dumps(str(lib))+");\n"+src
    src=src.replace(line,line[:-1]+"+contextualReply.unary(belief,i,token);")
    src=src.replace(each,'for(const y of ordered(ys.map(y=>contextualReply.conditional(belief,x,y)),key+"-1")){')
    dest=tokens.RUN/"token-helper.cjs"
    temp=dest.with_suffix(f".{os.getpid()}.tmp");temp.write_text(src);temp.replace(dest)
    return dest


@functools.lru_cache(maxsize=1)
def service():
    with patch.object(data,"helper",helper):return data.Service()


@functools.lru_cache(maxsize=8)
def model(seed,arm):return train.fitted(seed,arm)


def adjusted_beliefs(view,pos,prior,n,net):
    tensors=[]
    def capture(inputs,result):
        T,S,M=inputs
        ids=torch.arange(47).reshape(1,1,47).expand(n,2,47)
        u,left,right=net(T.half(),S,M,ids)
        tensors.append((u.tolist(),left.tolist() if net.joint else None,right.tolist() if net.joint else None))
        return result
    beliefs=tokens.intercept(view,pos,prior,n,capture)
    assert len(tensors)==1
    u,l,r=tensors[0]
    for i,h in enumerate(beliefs):
        h["tokenUnary"]=u[i]
        if l is not None:h.update(pairLeft=l[i],pairRight=r[i])
    return beliefs


def policy(seed,own,foe,arm):
    net=model(seed,arm)
    with patch.object(data,"service",service):
        actor=data.policy(seed,own,foe,ev.gate.fitted(seed))
    def choose(m,v,obs):
        with patch.object(data.context.ei,"public_beliefs",lambda *a:adjusted_beliefs(*a,net)):
            return actor(m,v,obs)
    return choose


def versions(arm,seed):
    refs=[Path(__file__),Path(train.__file__),Path(tokens.__file__),Path(joint.__file__),
        train.filename(seed,arm),tokens.OUT/f"{arm}-{seed}.json",tokens.OUT/"protocol.md",
        data.OUT/"versions"/f"learnedreply-{seed}.json",data.ROOT/"simulator/league_token_response.cjs",helper()]
    dest=tokens.OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(r.relative_to(data.ROOT)):league.v1.filehash(r) for r in refs})
    return dest


def play(job):
    arm,task=job
    if arm=="parent":return ev.play(job)
    def make(mode,seed,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
        return policy(seed,own,foe,arm)
    with patch.object(league,"battle_policy",make):league.play(task)


def run(arm,panel,jobs):
    with patch.object(joint,"pair",SimpleNamespace(OUT=tokens.OUT)),patch.object(joint,"play",play),patch.object(joint,"version",versions):
        joint.run(arm,panel,jobs)


def main(arm,jobs):
    data.init();run(arm,"screen",jobs)
    value=ev.evaluation.verify(arm,"screen",640)
    for key,ref in (("context",ev.CONTEXT),("mechanics",ev.evaluation.label("learnedreply"))):
        value["against_"+key]=ev.evaluation.compare(ref,ev.evaluation.label(arm),"screen",list(data.SEEDS))
    confirmation=None
    if value["weighted_score"]>=.70:
        run(arm,"full",jobs);run("parent","full",jobs)
        with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirmation=ev.evaluation.verify(arm,"confirmation",1280)
    league.v1.save(tokens.OUT/f"verified-{arm}.json",dict(screen=value,confirmation=confirmation))
    print(arm,value["weighted_score"],value["against_mechanics"]["paired_95_ci"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("arm",choices=train.ARMS);ap.add_argument("--jobs",type=int,default=24)
    args=ap.parse_args();main(args.arm,args.jobs)

