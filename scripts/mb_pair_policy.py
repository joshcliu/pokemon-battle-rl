"""Policy and deployment adapter for the paired-command PPO experiment."""
import copy
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.data import GenData
from poke_env.environment import DoublesEnv
from torch import nn
from torch.distributions import Categorical

import mb_benchmark_league as league
import mb_expert_iteration as ei
from mb_joint_mechanics_ppo import joint, options
from mb_mechanics_es import fitted, mechanics

OUT = league.ROOT/"results/sketch5-mb-pair-ppo"
RUN = league.ROOT/"runs/sketch5-mb-pair-ppo"
ARMS = ("control","pair")
SEEDS = (2,3,4,5)
BLOCK = 2048
TEMPERATURE = .70
ARCHIVED_DISTRIBUTION = ei.distribution

@functools.lru_cache(maxsize=1)
def move_table():
    return {move:i+3 for i,move in enumerate(sorted(GenData.from_gen(9).moves))}

def semantics(view,pairs):
    # Keep the command slot/target code as well as move identity. Species share move embeddings.
    table = move_table()
    names = np.zeros((2,107),dtype=np.int32)
    for slot in (0,1):
        for action in np.unique(pairs[:,slot].numpy()):
            if action<=6:
                names[slot,action] = int(action!=0)
            else:
                order=DoublesEnv._action_to_order_individual(action,view,True,slot).order
                names[slot,action]=table.get(order.id,2)
    return names

class PairScore(nn.Module):
    """State-dependent low-rank interaction between the two legal commands."""
    def __init__(self,rank=24):
        super().__init__()
        self.slot = nn.ModuleList([nn.Embedding(107,rank) for _ in range(2)])
        self.move = nn.Embedding(len(move_table())+3,rank)
        self.context = nn.Linear(214,rank)
        nn.init.zeros_(self.context.weight)
        nn.init.zeros_(self.context.bias)

    def forward(self,prob,pairs,semantic):
        marginals=[]; commands=[]
        for slot in (0,1):
            ids=pairs[:,:,slot]
            marginals.append(prob.new_zeros((len(prob),107)).scatter_add(1,ids,prob))
            names=semantic[:,slot].gather(1,ids)
            commands.append(self.slot[slot](ids)+self.move(names))
        context=self.context(torch.cat(marginals,dim=-1)).tanh()
        return (commands[0]*commands[1]*context[:,None,:]).sum(-1)/context.shape[1]**.5

class Actor(nn.Module):
    def __init__(self,seed,arm):
        super().__init__()
        self.backbone=copy.deepcopy(ei.policy(seed,2)).eval().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17290+seed)
            self.pair=PairScore() if arm=="pair" else None
        base=self.backbone.base
        for extractor in (base.pi_features_extractor,base.vf_features_extractor):
            extractor.pokemon_encoder.layers[-1].requires_grad_(True)
        for layer in [base.action_net,base.value_net,*[e[-1] for e in self.backbone.experts]]:
            layer.requires_grad_(True)
        self.eval()

def frame(model,raw,view,seed):
    obs,ids,bias=options(model.backbone.base,raw,view,seed)
    return obs,ids,bias,semantics(view,ids) if model.pair is not None else None

def probabilities(model,frames,temperature=TEMPERATURE):
    base,value,ids=joint(model.backbone,[f[:3] for f in frames],1.)
    logits=base.logits
    if model.pair is not None:
        semantic=torch.from_numpy(np.stack([f[3] for f in frames])).long()
        logits=logits+model.pair(base.probs,ids,semantic)
    return Categorical(logits=logits/temperature),value,ids

def checkpoint(seed,arm,update):
    return RUN/"models"/f"{arm}-{seed}"/f"update-{update}.pt"

def load(seed,arm,update):
    model=Actor(seed,arm)
    if update:
        state=torch.load(checkpoint(seed,arm,update),map_location="cpu",weights_only=True)
        assert (state["seed"],state["arm"],state["update"])==(seed,arm,update)
        model.load_state_dict(state["model"],strict=True)
    return model

def adjusted(model,obs,view,seed):
    pairs,logp=ARCHIVED_DISTRIBUTION(model.backbone,obs)
    if model.pair is None:
        return pairs,logp
    bias=torch.tensor(mechanics(view,pairs)@fitted(seed),dtype=logp.dtype)
    prior=(logp+bias).softmax(0)[None]
    semantic=torch.from_numpy(semantics(view,pairs)).long()[None]
    return pairs,logp+model.pair(prior,pairs[None],semantic)[0]

def make_policy(model,seed,own,foe,mode):
    if mode=="heuristic":
        _,prior=ei.public_info(own,foe,seed)
        beta=ei.leaf_value(seed,2)
        service=league.backend("heuristic","candidate")
    def choose(match,view,obs):
        def distribution(_,raw):
            return adjusted(model,raw,view,seed)
        with patch.object(ei,"distribution",distribution):
            if mode=="actor":
                pairs,scores=ei.prior_scores(model.backbone,obs,view,seed)
                return pairs[int(scores.argmax())].tolist()
            with patch.object(ei,"engine",lambda:service):
                return ei.plan(model.backbone,obs,view,seed,prior,beta)["action"]
    return choose

