"""Resume search-conditioned PPO after a hypothetical opponent proposed an invalid double pass."""
import json
import os
from unittest.mock import patch
import mb_pair_forecast_compat as compat
import mb_training_forecast_mask as repaired
import train_mb_search_policy_ppo as train
from mb_continuation_ablation import Hybrid

base_init=train.base.init

def init():
    base_init();repaired.install(train.RUN)
    forecast=Hybrid.forecast
    original=compat.continuation.text_choice
    def text_choice(view,action):
        try:return original(view,action)
        except ValueError as exc:
            if list(action)!=[0,0] or "pass and /choose pass are incompatible" not in str(exc):raise
            with (train.RUN/"forecast-double-pass.jsonl").open("a") as log:
                log.write(json.dumps(dict(pid=os.getpid(),turn=view.turn,action=[0,0]))+"\n")
            raise compat.UnknownDummy("simulated BC reply proposed an incompatible double pass") from exc
    def checked(service,*args,**kwargs):
        with patch.object(compat.continuation,"text_choice",text_choice):
            return forecast(service,*args,**kwargs)
    Hybrid.forecast=checked

if __name__=="__main__":
    train.base.init=init
    train.main()

