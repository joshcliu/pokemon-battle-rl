"""Replay the frozen reward on validation prefixes and check discounted return telescoping."""
import numpy as np
import torch
from mb_disagreement_ppo import game_path
from mb_policy_iteration_eval import SEEDS
from mb_potential import OUT, json_file, potential


def audit():
    torch.set_num_threads(1)
    nonterminal=[]
    max_error=0.
    terminal_nonzero=0
    total=0
    for seed in SEEDS:
        for game in range(256,288):
            g=torch.load(game_path(seed,game),weights_only=False)
            phi=potential([frame[0] for frame in g["frames"]]).double().numpy()
            shaping=.99*np.r_[phi[1:],0.]-phi
            weights=.99**np.arange(len(phi))
            max_error=max(max_error,abs(weights@shaping+phi[0]))
            nonterminal.extend(shaping[:-1])
            total+=len(phi)
            terminal_nonzero+=g["reward"]!=0
    assert max_error<1e-8
    a=np.abs(nonterminal)
    json_file(OUT/"reward-audit.json",dict(validation_games=128,decisions=total,
              nonterminal_decisions=len(a),raw_nonzero=terminal_nonzero,
              nonterminal_above_1e_6=int((a>1e-6).sum()),nonterminal_above_0_01=int((a>.01).sum()),
              median_abs_nonterminal=float(np.median(a)),max_telescope_error=float(max_error)))

if __name__=="__main__":
    audit()
