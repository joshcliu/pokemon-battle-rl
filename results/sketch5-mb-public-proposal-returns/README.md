# Train on the two public proposals the policy can actually play

From fresh games played by the incumbent and unrestricted actor, we sampled one disagreement per matchup, yielding 128 fitting and 32 held-out positions. Both commands were publicly proposed before the opponent moved. We completed 1,920 matched continuations. Four of six draws on fitting matchups trained the chooser. Two further fitting draws and all six held-out draws measured transfer.

| Policy | Weighted score on 128 fresh full games | Accepted / offered changes |
|---|---:|---:|
| Frozen policy | 64.10% | — |
| Forecast update alone | 63.29% | — |
| Public chooser with frozen forecast | 62.08% | 47/273 |
| Public chooser with updated forecast | 59.56% | 50/263 |
| Unrestricted actor with updated forecast | 57.21% | — |
| Random acceptance with updated forecast | 61.10% | 48/258 |

Training the chooser with the frozen forecast changed the full-game score by -2.02 [-6.08, +2.04] points.

Training the chooser with the updated forecast changed the full-game score by -3.73 [-8.27, +0.81] points.

Learned versus random acceptance with the updated forecast changed the full-game score by -1.54 [-5.52, +2.44] points.

Learned versus unrestricted acceptance with the updated forecast changed the full-game score by +2.35 [-4.06, +9.00] points.

On separate held-out boards, always accepting the proposal changed natural terminal score by -5.74 [-15.81, +2.93] points. The trained chooser changed it by +0.17 [-2.43, +3.90] points and accepted 18.50% of proposed changes. The intervals resample matchups within the five opponents.

| Seed | Training-only cutoff | Cross-validated acceptance | Gain on two unused fitting draws |
|---:|---|---:|---:|
| 2 | never | 0.00% | +0.00 points |
| 3 | 0.0 | 62.51% | +1.58 points |
| 4 | 0.1 | 1.59% | +0.00 points |
| 5 | never | 0.00% | +0.00 points |

Neither chooser met the promotion criterion for the 640-game league.

[Protocol](protocol.md) · [Exact full-game rosters, lineups and seeds](team-matrix.md) · [Training boards, both commands and fours](boards.json) · [Full-game outcomes](selection.json) · [Frozen league verification](verified.json)
