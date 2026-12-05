"""Recover legal joint replies in a hypothetical BC forecast used during training."""
import functools
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.distributions import Categorical
import mb_pair_forecast_compat as compat
from mb_continuation_ablation import Hybrid
from vgc_posttrain import players

def install(logdir):
    compat.install()
    original_forecast=Hybrid.forecast
    cls=type(players()[0].policy)
    original_forward=cls.forward
    def forward(policy,obs,deterministic=False):
        try:return original_forward(policy,obs,deterministic=deterministic)
        except ValueError as error:
            if "Expected parameter logits" not in str(error) or "nan" not in str(error):raise
            mask=obs["action_mask"]
            if mask.shape!=(1,214):raise
            logits,value=policy.get_logits(obs,actor_grad=True)
            if not torch.isfinite(logits).all():raise
            first=mask[0,:107].nonzero().flatten()
            if not len(first):raise
            second=policy._update_mask(mask.expand(len(first),-1),first[:,None])[:,107:].bool()
            viable=second.any(1)
            if viable.all():raise
            with (logdir/"training-forecast-mask.jsonl").open("a") as f:
                f.write(json.dumps(dict(pid=os.getpid(),first=first.tolist(),
                   viable=first[viable].tolist(),opponent="champion-bc-reply"))+"\n")
            if not viable.any():
                raise compat.UnknownDummy("simulated reply has no complete legal joint order") from error
            eligible=first[viable]
            marginal=Categorical(logits=logits[0,eligible])
            j=marginal.logits.argmax() if deterministic else marginal.sample()
            partners=second[viable][j].nonzero().flatten()
            cond=Categorical(logits=logits[0,107+partners])
            k=cond.logits.argmax() if deterministic else cond.sample()
            return torch.stack((eligible[j],partners[k]))[None],value,(marginal.log_prob(j)+cond.log_prob(k))[None]
    def forecast(service,*args,**kwargs):
        with patch.object(cls,"forward",forward):
            return original_forecast(service,*args,**kwargs)
    Hybrid.forecast=forecast

