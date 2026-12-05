"""An attention block over frozen public Pokémon tokens, with opponent and allied action heads."""
import argparse
import functools
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import mb_belief_action_data as exp
import mb_transformer_reply_data as archived

actor,data,league=exp.actor,exp.data,exp.league
WIDTH=64
MECH=len(actor.ctx.previous.FEATURES)


@torch.no_grad()
def boards(seed,raws,infos):
    _,ex=actor.ctx.trained(seed)
    raw=torch.from_numpy(np.stack(raws))
    tokens=actor.ctx.contextual(ex,raw)
    _,slots,_=archived.context_inputs(tokens,raw)
    start=actor.ctx.trained(seed)[0].start
    ids=raw.reshape(len(raw),12,-1)[:,:,start+2:start+6].long()
    return [dict(**info,tokens=t.numpy().astype(np.float32),slots=s.numpy(),moves=m.numpy()) for t,s,m,info in zip(tokens,slots,ids,infos,strict=True)]


def placeholder():
    return dict(actions=np.zeros((1,2),np.int64),mechanics=np.zeros((1,MECH),np.float32),base=np.zeros(1,np.float32))


def batch(rows,include_actions=True):
    b={k:torch.as_tensor(np.stack([r[k] for r in rows])) for k in ("history","allowed","tokens","slots","moves")}
    if include_actions:
        for k in ("actions","mechanics","base"):
            seq=[torch.as_tensor(r[k]) for r in rows]
            b[k]=nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=-torch.inf if k=="base" else 0)
    return b


class BeliefActor(nn.Module):
    def __init__(self,seed):
        super().__init__()
        _,extractor=actor.ctx.trained(seed)
        self.register_buffer("vocab",extractor.move_embed.weight.detach().clone(),persistent=False)
        self.project=nn.Linear(extractor.pokemon_proj.out_features,WIDTH)
        self.history=nn.Embedding(exp.CLASSES+1,8)
        self.memory=nn.Linear(6*8,WIDTH)
        self.attention=nn.TransformerEncoderLayer(WIDTH,4,128,dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        self.move=nn.Linear(self.vocab.shape[1],16)
        self.enemy_choice=nn.Sequential(nn.Linear(4*WIDTH+16+1,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh())
        self.unary=nn.Linear(32,1)
        self.left=nn.Linear(32,8)
        self.right=nn.Linear(32,8)
        self.ally_kind=nn.Embedding(4,8)
        self.individual=nn.Sequential(nn.Linear(2*WIDTH+16+8,48),nn.Tanh())
        self.score=nn.Sequential(nn.Linear(2*48+WIDTH+64+MECH+1,96),nn.Tanh(),nn.Linear(96,1))
        self.value=nn.Sequential(nn.Linear(WIDTH,48),nn.Tanh(),nn.Linear(48,1))
        nn.init.zeros_(self.score[-1].weight);nn.init.zeros_(self.score[-1].bias)
        nn.init.zeros_(self.value[-1].weight);nn.init.zeros_(self.value[-1].bias)
        self.register_buffer("ids",torch.arange(exp.CLASSES),persistent=False)

    def encode(self,b):
        mem=self.memory(self.history(b["history"]).flatten(1))
        h=self.attention(torch.cat([self.project(b["tokens"]),mem[:,None]],1))
        ar=torch.arange(len(h))
        # Missing field slots map to the zero token at index 13, separate from memory.
        mons=torch.cat([h[:,:13],torch.zeros_like(h[:,:1])],1)
        active=mons[ar[:,None],b["slots"]]
        slot_moves=F.pad(b["moves"],(0,0,1,1))[ar[:,None],b["slots"]]
        return h[:,0],mons,active,slot_moves

    def forecast(self,b,state):
        board,_,active,moves=state
        # Public target classes are field / our left / our right / foe left / foe right.
        targets=torch.cat([torch.zeros_like(active[:,:1]),active],1)
        idx=(self.ids-1).clamp_min(0)
        action=int(len(self.ids))
        u=[]
        for j in (0,1):
            def expand(t):return t[:,None].expand(-1,action,-1)
            move=self.move(self.vocab[moves[:,2+j,idx//5]])*(self.ids>0)[None,:,None]
            target=targets[:,idx%5]*(self.ids>0)[None,:,None]
            switch=(self.ids==0).float().expand(len(board),-1)[:,:,None]
            u.append(self.enemy_choice(torch.cat([expand(board),expand(active[:,2+j]),expand(active[:,3-j]),target,move,switch],-1)))
        p=self.unary(u[0]).squeeze(-1).masked_fill(~b["allowed"][:,0],-1e8).log_softmax(-1)
        conditional=(self.unary(u[1]).squeeze(-1)[:,None,:]+self.left(u[0])@self.right(u[1]).transpose(1,2)/8**.5)
        conditional=conditional.masked_fill(~b["allowed"][:,1,None,:],-1e8).log_softmax(-1)
        joint=p[:,:,None]+conditional
        mass=joint.exp()
        expected=torch.cat([torch.einsum("bi,bih->bh",m,u0) for m,u0 in zip((mass.sum(2),mass.sum(1)),u,strict=True)],1)
        return joint,expected

    def forward(self,b,use_belief):
        state=self.encode(b);board,mons,active,moves=state
        joint,belief=self.forecast(b,state)
        if not use_belief:belief=torch.zeros_like(belief)
        pairs=b["actions"].long();ar=torch.arange(len(pairs))[:,None]
        targets=torch.stack([active[:,1],active[:,0],torch.zeros_like(active[:,0]),active[:,2],active[:,3]],1)
        allies=[]
        for j in (0,1):
            token=pairs[:,:,j]
            kind=torch.where(token<7,(token>0).long(),2+(token-7)//20)
            recipient=torch.where((kind==1)[:,:,None],mons[ar,token.clamp(0,6)],targets[ar,(token-7)%5])
            m=self.move(self.vocab[moves[ar,j,(token-7).clamp_min(0).remainder(20)//5]])
            hp=active[:,j,None].expand(-1,token.shape[1],-1)
            allies.append(self.individual(torch.cat([hp,recipient*(kind>0)[:,:,None],m*(kind>=2)[:,:,None],self.ally_kind(kind)],-1)))
        a,c=allies
        base=b["base"]
        shift=(base-base.max(1,keepdim=True).values).clamp(-10,0)
        x=torch.cat([a+c,a*c,board[:,None].expand(-1,a.shape[1],-1),belief[:,None].expand(-1,a.shape[1],-1),
                     b["mechanics"],shift[:,:,None]],-1)
        residual=3.*(self.score(x).squeeze(-1)/3.).tanh()
        return base+residual,self.value(board).flatten(),joint


def likelihood(joint,y):
    # Marginalize the unrevealed command for a turn with just one public move.
    ar=torch.arange(len(y));l,r=y.unbind(1)
    both=(l>=0)&(r>=0)
    logged=torch.where(both,joint[ar,l.clamp_min(0),r.clamp_min(0)],
              torch.where(l>=0,joint.logsumexp(2)[ar,l.clamp_min(0)],joint.logsumexp(1)[ar,r.clamp_min(0)]))
    observed=(l>=0)|(r>=0)
    return -logged[observed].mean() if observed.any() else joint.sum()*0.


def cache_file(s):return exp.RUN/f"public-{s}.pkl.gz"
def initial(s):return exp.RUN/"models"/f"public-{s}.pt"
def ckpt(s,a,u):return initial(s) if not u else exp.RUN/"models"/a/f"{s}-{u}.pt"


def save_model(dest,model,**metadata):
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix(".pending");torch.save(dict(model=model.state_dict(),**metadata),temp);temp.replace(dest)


def load(s,a,u):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6579200+s);m=BeliefActor(s)
    saved=torch.load(ckpt(s,a,u),map_location="cpu",weights_only=True)
    assert saved["seed"]==s and saved["update"]==u
    if u:assert saved["arm"]==a
    m.load_state_dict(saved["model"])
    return m


@functools.lru_cache(maxsize=4)
def frozen(s,a,u):
    return load(s,a,u).eval().requires_grad_(False)


def data_cache(s):
    if cache_file(s).exists():return
    out=[]
    for fixture in data.read(exp.OUT/"public-examples.json"):
        r=data.load_gzip(exp.example_path(fixture))
        for i in range(0,len(r["rows"]),32):
            rows=r["rows"][i:i+32]
            states=boards(s,[x["obs"] for x in rows],[{k:x[k] for k in ("history","allowed")} for x in rows])
            out.extend([dict(**b,y=x["y"],index=r["index"],op=r["op"],validation=r["validation"]) for b,x in zip(states,rows,strict=True)])
    data.save_gzip(cache_file(s),out)


@torch.no_grad()
def metrics(model,rows,frequencies):
    results=[]
    for i in range(0,len(rows),64):
        take=rows[i:i+64];b=batch(take,False);joint,_=model.forecast(b,model.encode(b));y=torch.as_tensor(np.stack([r["y"] for r in take]))
        # A public-mask frequency control, fitted on training labels.
        outer=torch.from_numpy(frequencies).log()[None].expand(len(take),-1,-1)
        outer=outer.masked_fill(~(b["allowed"][:,0,:,None]&b["allowed"][:,1,None,:]),-1e8)
        counts=outer.flatten(1).log_softmax(1).reshape_as(joint)
        for j,r in enumerate(take):
            results.append(dict(op=r["op"],index=r["index"],both=bool((y[j]>=0).all()),y=y[j].tolist(),
                neural_loss=float(likelihood(joint[j:j+1],y[j:j+1])),frequency_loss=float(likelihood(counts[j:j+1],y[j:j+1])),
                pick=int(joint[j].argmax()),frequency_pick=int(counts[j].argmax())))
    return results


def pretrain(s):
    if initial(s).exists():return
    rows=data.load_gzip(cache_file(s));fit=[r for r in rows if not r["validation"]];held=[r for r in rows if r["validation"]]
    counts=np.ones((exp.CLASSES,exp.CLASSES),np.float32)
    for r in fit:
        a,b=r["y"]
        if min(a,b)>=0:counts[a,b]+=1
    torch.manual_seed(6579200+s);model=BeliefActor(s).eval()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.005)
    idx=torch.Generator().manual_seed(489351+s)
    logs=[]
    for epoch in range(12):
        losses=[]
        for block in torch.randperm(len(fit),generator=idx).split(48):
            rs=[fit[k] for k in block.tolist()];b=batch(rs,False);joint,_=model.forecast(b,model.encode(b))
            y=torch.as_tensor(np.stack([r["y"] for r in rs]));loss=likelihood(joint,y)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            losses.append(float(loss.detach()))
        logs.append(float(np.mean(losses)))
    results=metrics(model,held,counts)
    league.write_locked(exp.OUT/"forecast"/f"seed-{s}.json",dict(seed=s,train=len(fit),validation=len(held),train_loss=logs,held=results))
    save_model(initial(s),model,seed=s,update=0)
    print("pretrained",s,len(fit),len(held),logs[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("cache","pretrain"));p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args();data.init()
    exp.pool(data_cache if args.stage=="cache" else pretrain,list(data.SEEDS),args.jobs)

