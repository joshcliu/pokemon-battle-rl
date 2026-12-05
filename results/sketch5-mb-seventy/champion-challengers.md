# Improving the 67.92% PPO/search selector

Each panel contains 128 full games, with all players in that panel seeing the same seed, native preview, team pair and league opponent. The three panels use different team pairings. Both search champions count for 32.5% each on the frozen league. The score target is 70% on 640 frozen games and on an independent 1,280.

| Study | Candidate | Panel score | Change vs reference, points [paired 95%] | Frozen 640 | Independent 1,280 |
|---|---|---:|---:|---:|---:|
| [Two complementary PPO proposals](../sketch5-mb-champion-proposal-coverage/README.md) | jointterminaloverride | 63.46% | Reference | 67.92% | — |
| [Two complementary PPO proposals](../sketch5-mb-champion-proposal-coverage/README.md) | tacticaldiverseproposal | 62.56% | -0.90 [-8.12, +6.42] | — | — |
| [Two complementary PPO proposals](../sketch5-mb-champion-proposal-coverage/README.md) | meanpairproposal | 60.85% | -2.60 [-8.12, +2.75] | — | — |
| [Two complementary PPO proposals](../sketch5-mb-champion-proposal-coverage/README.md) | coveredpairproposal | 64.19% | +0.73 [-3.98, +5.44] | — | — |
| [Lower-bound shortlist selection](../sketch5-mb-pessimistic-proposals/README.md) | jointterminaloverride | 68.17% | Reference | 67.92% | — |
| [Lower-bound shortlist selection](../sketch5-mb-pessimistic-proposals/README.md) | coveredpairproposal | 67.52% | -0.65 [-7.15, +5.77] | — | — |
| [Lower-bound shortlist selection](../sketch5-mb-pessimistic-proposals/README.md) | bootstrappedpairmean | 66.54% | -1.63 [-9.75, +6.33] | — | — |
| [Lower-bound shortlist selection](../sketch5-mb-pessimistic-proposals/README.md) | pessimisticpairvalue | 61.10% | -7.06 [-14.46, +0.08] | — | — |
| [KO-dependent move power](../sketch5-mb-fallen-allies/README.md) | jointterminaloverride | 69.79% | Reference | 67.92% | — |
| [KO-dependent move power](../sketch5-mb-fallen-allies/README.md) | nativefallencounter | 71.33% | +1.54 [+0.00, +3.90] | 69.60% | — |
| [KO-dependent move power](../sketch5-mb-fallen-allies/README.md) | rankfallenpower | 70.52% | +0.73 [-1.71, +3.17] | — | — |
| [KO-dependent move power](../sketch5-mb-fallen-allies/README.md) | nativeandrankfallen | 70.60% | +0.81 [-2.35, +4.06] | — | — |

## What the native branches taught us

We played 6,112 matched terminal continuations. On the 64 held champion boards, offering all six outsiders changed split-draw gain by +7.79 points [+2.32, +14.01] compared with the incumbent's two. Both learned PPO players still received two slots at deployment. [Paired branch results and actual commands](../sketch5-mb-champion-proposal-coverage/pool-audit.md)

Speed evidence changed held-out Brier loss by +0.0000 [+0.0000, +0.0000]. The locked decision was stop before full games. [Public-information diagnostic](../sketch5-mb-public-speed-evidence/README.md)

Opponent style changed held-out log loss by -0.0031 [-0.0049, -0.0015]. The locked decision was stop before full games. [Public-information diagnostic](../sketch5-mb-public-style-posterior/README.md)

## Independent proposer replication

With search selecting the final move on fresh teams, the separately trained proposer changed score by +1.54 [-4.79, +7.79] points versus the corrected incumbent. Using joint training to set its shortlist changed score by +0.81 [-2.44, +4.06] points compared with separate training. [Guarded and unguarded results with exact teams](../sketch5-mb-search-guided-heads/README.md)

## Changing how many move pairs PPO supplies

On 128 new games the original two slots scored 68.90%, four fixed PPO slots 65.98%, six slots 63.88%, and four learned slots 62.73%. At the same width, learned minus fixed selection was -3.25 [-10.56, +3.98] points. [Actual new commands played and exact teams](../sketch5-mb-joint-proposal-width/README.md)

## Training the proposer and final choice together

On 128 fresh games the jointly trained heads scored 46.90%, the separately trained heads scored 50.40%, and corrected search scored 66.15%. The paired change for joint versus separate training was -3.50 [-12.19, +5.10] points. [Training objective, ablations and exact teams](../sketch5-mb-coupled-shortlist-choice/README.md)

## Does training the proposer help after repairing search?

The independent selection panels chose coveredpairproposal. On 128 new games, it scored 69.15% with corrected KO counts, versus 69.88% for the corrected player with its original proposer. The paired change was -0.73 [-5.44, +4.15] points. [All four controls and the full team matrix](../sketch5-mb-fallen-ppo-proposals/README.md)

The native KO-state and move-ranking corrections reproduced 66 of 66 complete control transcripts when neither team sheet included Last Respects or Supreme Overlord. [Matched replays and single-turn interventions](../sketch5-mb-fallen-allies/replays.md)

The exact full-game team and four matrices are available for the [PPO proposal](../sketch5-mb-champion-proposal-coverage/team-matrix.md), [offline value](../sketch5-mb-pessimistic-proposals/team-matrix.md), and [KO-state](../sketch5-mb-fallen-allies/team-matrix.md) experiments. [Verified development leaderboard](joint-training.md)
