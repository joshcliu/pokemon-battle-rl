# Can the training signal survive fresh battles?

Each position has four legal allied orders and four terminal draws per order. First we chose the winningest order on two draws and evaluated it on the other two. We averaged all six ways to split the four draws, breaking ties in favor of the incumbent or the earliest tied alternative. Then we fitted the deployment critic with one quarter of matchup pairs withheld and tested its choice on all four draws of the withheld pairs. All repetitions for a matchup stayed in one fold. A Pokémon roster could recur in another fitting matchup.

| Position collection | Apparent gain on selection draws | Gain on fresh draws [95%] | Critic gain on withheld matchups [95%] | Critic overrides |
|---|---:|---:|---:|---:|
| Incumbent positions | +15.28 | +4.50 [+1.97, +7.23] | +1.13 [-0.54, +3.00] | 32/192 |
| Half incumbent, half challenger positions | +14.45 | +4.48 [+2.00, +7.17] | +1.35 [-0.56, +3.38] | 34/192 |

Values are percentage-point changes in terminal branch win score relative to keeping the incumbent’s order. Intervals resample whole matchup pairs within each opposing policy with league weights. These positions are drawn from the fitting roster pool. The frozen full-game league evaluates the deployed policy separately.

[Position-level predictions, draws and folds](transfer.json) · [Full-game study](README.md)
