"""Check deployed response logits against independent PyTorch evaluation on two live boards."""
import hashlib
import json
import subprocess
from unittest.mock import patch

import torch
import torch.nn.functional as F

import train_mb_contextual_replies as train

data = train.data


class Captured(Exception):
    pass


def packet(fixture):
    r = fixture
    play = data.policy(r["seed"], r["own"], r["foe"])
    m = data.Match()
    data.league.league_opponent(m, r["op"], r["own"], r["foe"])
    m.reset(r["own"], r["foe"], 1855100000 + 23*r["index"], r["seat"], preview="native")
    record = {}
    def capture(position, orders, beliefs, depth):
        key = hashlib.sha256(json.dumps(position, sort_keys=True, separators=(",",":")).encode()).hexdigest()
        record.update(position=position, key=key, beliefs=beliefs)
        raise Captured()
    with patch.object(data.service(), "forecast", capture):
        try:
            while True:
                move = play(m, m.view, data.batch_obs(m.obs()))
                if m.step(move)[0]:
                    raise ValueError("No forecastable decision")
        except Captured:
            return record


def layer(x, spec):
    return F.linear(x, torch.tensor(spec["weight"]), torch.tensor(spec["bias"]))


def main():
    data.init()
    fixtures = data.fixture_bank()
    reports = []
    for seat in ("p1", "p2"):
        r = next(g for g in fixtures if g["seat"] == seat)
        p = packet(r)
        for seed in data.SEEDS:
            model = data.read(train.checkpoint(seed))
            cmd = [data.node_binary(), str(data.ROOT/"simulator/check_league_reply_model.cjs"),
                   str(data.CACHE/"showdown"), str(data.helper())]
            raw = subprocess.run(cmd, input=json.dumps(dict(**p, model=model)), text=True,
                                 capture_output=True, check=True, timeout=60)
            rows = json.loads(raw.stdout)
            x, prior, actual = [torch.tensor(col) for col in zip(*rows)]
            residual = layer(layer(x, model["hidden"]).tanh(), model["output"]).flatten().clamp(-8, 8)
            expected = model["temperature"] * prior + residual
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=4e-6)
            reports.append(dict(seed=seed, seat=seat, team=r["own"], opponent_team=r["foe"], options=len(rows),
                                max_absolute_error=float((expected-actual).abs().max())))
    data.league.v1.save(data.OUT/"deployment-parity.json", dict(boards=reports))
    print("Two seats, four checkpoints:", sum(r["options"] for r in reports), "logits", flush=True)


if __name__ == "__main__":
    main()

