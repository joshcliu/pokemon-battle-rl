"""Compare sparse training logits with dense public deployment for both seats and all heads."""
import json
import subprocess

import numpy as np
import torch

import eval_mb_transformer_reply as deploy

train=deploy.train
data=deploy.data
tokens=train.tokens


@torch.no_grad()
def check(seed,arm,r,trained):
    m=deploy.model(seed,arm) if trained else train.MovePair(arm=="tokenjoint").eval()
    if not trained:
        torch.nn.init.normal_(m.unary.weight,std=.2);torch.nn.init.normal_(m.right.weight,std=.2)
    old=data.load_gzip(data.filename(r,0))["rows"][0]
    new=data.load_gzip(tokens.path(r,0))["rows"][0]
    T,S,M=[torch.tensor(new[k]) for k in ("tokens","slots","moves")]
    ids=torch.tensor(old["ids"]).long()
    u,l,h=m(T,S,M,ids)
    dense_ids=torch.arange(47).reshape(1,1,47).expand(8,2,47)
    U,L,H=m(T,S,M,dense_ids)
    picked=U.gather(2,ids.clamp_min(0))
    torch.testing.assert_close(picked[ids>=0],u[ids>=0],atol=2e-6,rtol=2e-5)
    controls=[]
    for i in range(8):
        before=0;after=0
        for a in range(ids.shape[-1]):
            if ids[i,0,a]<0:continue
            for b in range(ids.shape[-1]):
                if ids[i,1,b]<0:continue
                ai=int(ids[i,0,a]);bi=int(ids[i,1,b])
                raw=float(l[i,a]@h[i,b])/train.RANK**.5 if m.joint else 0.
                controls.append([i,ai,bi,float(u[i,1,b]+np.clip(raw,-2,2))])
    js="""const fs=require('node:fs'),m=require(process.argv[1]);const [U,L,H,rows]=JSON.parse(fs.readFileSync(0,'utf8'));
    const errors=rows.map(([i,a,b,expected])=>{const v={tokenUnary:U[i],pairLeft:L?L[i]:null,pairRight:H?H[i]:null};
      return Math.abs(m.conditional(v,{token:a},{token:b,logit:m.unary(v,1,b)}).logit-expected);});
    process.stdout.write(JSON.stringify(Math.max(...errors)));"""
    proc=subprocess.run([data.node_binary(),"-e",js,str(data.ROOT/"simulator/league_token_response.cjs")],
        input=json.dumps([U.tolist(),L.tolist() if m.joint else None,H.tolist() if m.joint else None,controls]),
        text=True,capture_output=True,check=True,timeout=20)
    error=json.loads(proc.stdout)
    assert error<3e-5
    b=dict(tokens=T[None],slots=S[None],moves=M[None],ids=ids[None],z=torch.tensor(old["prior"]).float()[None],y=torch.tensor([old["target"]]))
    p,reg=train.predicted(m,b,torch.tensor([0]))
    dense=train.predicted(m,b,torch.tensor([0]),True)
    a,c=old["target"]
    if min(a,c)>=0:torch.testing.assert_close(dense[0,a*47+c],p[0],rtol=5.e-5,atol=2.e-6)
    return dict(seed=seed,arm=arm,seat=r["seat"],joint_orders=len(controls),max_error=error)


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true");args=ap.parse_args()
    data.init();f=data.fixture_bank();rosters=[next(r for r in f if r["seat"]==s) for s in ("p1","p2")]
    results=[check(s,a,r,not args.smoke) for s in ([2] if args.smoke else data.SEEDS) for a in train.ARMS for r in rosters]
    data.league.v1.save(tokens.OUT/("implementation-smoke.json" if args.smoke else "deployment-parity.json"),results)
    print(len(results),"seat/head/seed combinations;",sum(r["joint_orders"] for r in results),"joint scores",flush=True)

