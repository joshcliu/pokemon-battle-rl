"""Replay both seats and compare cached learning features with the deployed candidate's inputs."""
import gzip
import pickle
from unittest.mock import patch

import numpy as np
import torch

import train_mb_joint_iql as trainer
from vgc_posttrain import Match, batch_obs

data = trainer.data


class Capture(torch.nn.Module):
    def forward(self, *inputs):
        self.received = [x.clone() for x in inputs]
        return inputs[-1][:, :, 0] * 0.


def main():
    data.logged.base.init()
    checked = []
    for k in (0, 1, 3, 4):
        seed = 2
        with gzip.open(data.logged.shard(seed, 0, k), "rb") as stream:
            shard = pickle.load(stream)
        own, foe, side, op, sim = data.logged.fixture(seed, 0, k, 0)
        original = trainer.ORIGINAL("heuristic",seed,own,foe,"candidate")
        recorder = Capture()
        with patch.object(trainer, "learner", return_value=recorder):
            candidate = trainer.policy(seed,own,foe,"heuristic","jointiql")
        match = Match()
        data.league.league_opponent(match,op,own,foe)
        match.reset(own,foe,sim,side,preview="native")
        actions_checked = 0
        for t in range(min(4,len(shard["fs"]))):
            frame = shard["fs"][t]
            raw = match.obs()
            np.testing.assert_array_equal(raw["observation"],frame[0]["observation"])
            old = original(match,match.view,batch_obs(raw))
            new = candidate(match,match.view,batch_obs(raw))
            assert old == new
            if np.isfinite(shard["means"][t]):
                rows = data.encode(seed,[frame],[shard["choices"][t]],[shard["q"][t]],[shard["means"][t]],[shard["a"][t]])
                width = len(shard["choices"][t])
                for key, seen in zip(trainer.INPUTS,recorder.received,strict=True):
                    expected = rows[key]
                    if key not in ("slots","tokens"):
                        expected=expected[:,:width]
                    torch.testing.assert_close(seen.float(),expected.float(),atol=.001,rtol=.001)
                actions_checked += 1
            logged = frame[1][shard["choices"][t][shard["a"][t]]].tolist()
            if match.step(logged)[0]:
                break
        assert actions_checked
        checked.append(dict(own=shard["episodes"][0]["own"],foe=shard["episodes"][0]["foe"],
                            sim=sim,side=side,op=op,searches=actions_checked))
    assert {r["side"] for r in checked}=={"p1","p2"}
    data.league.v1.save(data.OUT/"replay-check.json",dict(fixtures=checked,zero_update="matches archived searched policy"))
    print(checked,flush=True)


if __name__=="__main__":
    main()

