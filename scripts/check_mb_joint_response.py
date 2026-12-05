"""Verify the deployed conditional and marginalized distributions against their training math."""
import json
import subprocess

import torch

import train_mb_joint_response as pair

data=pair.data


def check(seed):
    theta=data.read(pair.checkpoint(seed))["theta"]
    # A real opening from both seats, with original BC token IDs and legal options.
    recordings=[next(r for r in data.fixture_bank() if r["seat"]==s) for s in ("p1","p2")]
    maximum=0.;count=0
    for r in recordings:
        row=data.load_gzip(data.filename(r,0))["rows"][0]
        for ids,feat,prior in zip(row["ids"],row["features"],row["prior"],strict=True):
            choices=[];features=[]
            for t,x,z in zip(ids,feat,prior,strict=True):
                legal=t>=0
                tokens=t[legal].tolist()
                choices.append([dict(cmd=(f"switch {n}" if 1<=n<=6 else f"move {n}"),token=n,mega=n>=27,
                                    logit=float(lp)) for n,lp in zip(tokens,z[legal],strict=True)])
                features.append(x[legal].tolist())
            a,b=map(torch.tensor,features)
            l,rid=[torch.tensor([v["token"] for v in group]) for group in choices]
            lp,rp=[torch.tensor([v["logit"] for v in group]) for group in choices]
            phi=pair.terms(a[:,None,:],b[None,:,:],l[:,None],rid[None,:])
            p=lp.softmax(0)
            q=pair.base.masked_probs(rp[None,:]+phi@torch.tensor(theta),pair.base.compatible(l[:,None],rid[None,:]))
            marginal=(p[:,None]*q).sum(0)
            js="const m=require(process.argv[1]),fs=require('node:fs');process.stdout.write(JSON.stringify(m.probabilities(...JSON.parse(fs.readFileSync(0,'utf8')))));"
            raw=subprocess.run([data.node_binary(),"-e",js,str(data.ROOT/"simulator/league_joint_response.cjs")],
                        input=json.dumps([choices,features,theta]),text=True,capture_output=True,check=True,timeout=10)
            out=json.loads(raw.stdout)
            for expected,key in ((p,"first"),(q,"q"),(marginal,"marginal")):
                actual=torch.tensor(out[key]);torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
                maximum=max(maximum,float((expected-actual).abs().max()))
            count+=q.numel()
    return dict(seed=seed,pairs=count,max_error=maximum)


if __name__=="__main__":
    data.init()
    output=[check(s) for s in data.SEEDS]
    data.league.v1.save(pair.OUT/"parity.json",output)
    print(output,flush=True)

