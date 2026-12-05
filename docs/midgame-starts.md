# Can practicing from midgame positions improve full battles?

I would change where training episodes begin. Carol’s round-2 actor already wins often enough to see terminal rewards. Our frozen potential supplied feedback on all 1,313 nonterminal decisions in the validation battles. At 65,536 decisions the shaped actor still split its direct matchup with terminal-only PPO 512–512. Starting some games a few decisions in lets us test whether finishing more battles per training budget helps PPO. [Reward study, calibration and learning curves](../results/sketch5-mb-potential-ppo/README.md)

## What other games tried

| Environment | What the researchers trained | What transfers to doubles |
| --- | --- | --- |
| Pommerman | **Backplay** initialized episodes from states in a demonstration. Training began near the end and gradually expanded toward the opening. It improved sample efficiency in their sparse-reward, four-player setting. | A replay can put our learner one switch or targeting decision away from a decisive outcome. Pokémon doubles battles in our training set averaged only 9.82 learner decisions, so the benefit of shortening them could be smaller. [Backplay](https://arxiv.org/abs/1807.06919) |
| Connect Four and 9×9 Go | **Go-Exploit** mixed ordinary initial states with positions from an archive during AlphaZero self-play. The authors reported stronger play at the same training sample budget in both games. | This is the closest design for our first test. Keep some ordinary openings and revisit later positions. Those games have perfect information. In doubles, reconstruct the underlying battle internally and give the learner only its own observation. [Go-Exploit](https://arxiv.org/abs/2302.12359) |
| Competitive Pokémon singles | **Metamon** reconstructed a player’s perspective from spectator logs, trained trajectory models on human games, and later used self-play data for offline fine-tuning. Its strongest agents reached the top 10% of active ladder players in the studied setting. | Replay provenance matters. A public log may omit the opponent’s reserves or private stats. Our own simulator seeds and recorded commands give us a stronger reconstruction check. Singles ladder performance is a separate benchmark. [Metamon](https://ut-austin-rpl.github.io/publications/2025/08/05/grigsby-rlc25-metamon/) |
| Competitive Pokémon doubles | **VGC-Bench** trains PPO with legal joint actions. Its fictitious-play implementation samples an opponent uniformly from historical policies for each episode. Its double-oracle implementation samples using an empirical payoff matrix. | This is a second experiment if opponent variety is the bottleneck. Our earlier rolling opponent kept only the latest checkpoint. A historical pool tests whether retaining earlier strategies improves robustness. Keep the opponent frozen for the start-position test so we can interpret the result. [VGC-Bench, §4.2 and §5](https://arxiv.org/abs/2506.10326) |
| Heads-up no-limit poker | **ReBeL** combined self-play and search over a distribution of private hands consistent with public play. This let the agent reason about decisions when the full state was hidden. | A later search experiment could carry several plausible opposing back pairs through the same public turns and update their probabilities as Pokémon appear. For the reset pilot, the simulator reconstructs one actual deal and the policy acts from its own view. [ReBeL](https://arxiv.org/abs/2007.13544) |

## Prepared pilot

**The only treatment is the starting position.** Both arms start from Carol’s round-2 actor and critic, sample legal joint actions, and train against released BC using terminal win/draw/loss rewards of +1/0/−1. Both sides use native BC preview. The policy receives its player-perspective observation and legal-action mask. PPO sees only decisions it actually sampled after reset. [Pilot implementation](../scripts/mb_midgame_starts.py)

| Setting | Opening-only control | Mixed starts |
| --- | --- | --- |
| Source fixtures | Same 256 archived training battles per seed, shuffled without replacement each epoch | Same fixtures and shuffle order |
| Requested starting point per epoch | 256 openings | 128 openings, 64 after two learner decisions, 64 after four |
| Additional training per seed | 16,384 live decisions | 16,384 live decisions |
| Evaluation | Full battles from preview against released BC, greedy actor alone | Identical rosters, seeds, seats, previews and opponent |

Depth counts the learner’s decision requests. A forced replacement can count as a decision within a turn. The assignment is independent of who won and how large the planner’s forecast gap was. If the recorded battle already ended before the requested decision, use its opening. The same source order controls which deals are available. The mixed arm can finish more episodes and advance further through that order at the same live-decision budget.

**Replay audit.** Reset Showdown with the recorded rosters, seat, simulator seed and native preview. Replay the recorded joint commands against the original frozen BC opponent. Verify the learner’s observation, including the legal-action mask, against the archive at the handoff. This preserves the opponent’s hidden selection and the RNG state implied by the prefix. The prefix commands only reconstruct the environment. Log actual reset depths, fallbacks, wall time, completed episodes and replayed environment steps separately from the learner’s budget.

**Matchups.** Seeds 2, 3, 4 and 5 each use archive games 0–255. Each training fixture crosses one team from the established 28-team pool with one of the 20 opposing teams, in its recorded assignment. For evaluation, every team in A plays every team in B, with both roster assignments.

| Evaluation pool | Roster IDs |
| --- | --- |
| A | MB566, MB482, MB561, MB296 |
| B | MB252, MB475, MB380, MB140, MB330, MB291, MB549, MB463 |

The primary readout is the paired change in full-game win rate. Each arm plays 2,048 games (4 model seeds × 4 A teams × 8 B teams × 2 directions × 8 simulator replicates). Report the paired 95% bootstrap interval across model seeds, both roster pools and seat-stratified game replicates, plus the four seed effects. These 12 teams are held out of PPO training and have been used in earlier development evaluations. A positive result here would warrant confirmation on another prospectively chosen roster pool. [Training pools and roster paths](../results/sketch5-mb-policy-iteration/protocol.json)

**Reading the result.** More completed episodes would show that the reset mechanism changed the learner’s experience. Higher win rate from normal openings would show that the practice transferred. If win rate improves per learner decision and replaying prefixes takes substantially longer, report both the sample-efficiency result and its wall-time cost. A near-zero estimate with a wide interval leaves the transfer question open.

## Running on Sketch5 after review

The driver is prepared in the local planner-feedback checkout. It requires the matching Sketch5 checkout with the four round-2 weights and the disagreement-study training archive. The following commands assume the driver has been copied into its `scripts/` directory. Outputs use a dedicated `sketch5-mb-midgame-starts` directory in each of `runs/` and `results/`.

```sh
cd /mnt/md0/jcliu/pokemon-battle-rl/planner-ppo-feedback-20261203
export PATH="$PWD/.cache/node-runtime/node_modules/.bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/.cache/vgcbench-external/packages:$PWD/.cache/vgcbench-external/source:$PWD/scripts"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/mb_midgame_starts.py audit
.venv/bin/python scripts/mb_midgame_starts.py train --workers 8
.venv/bin/python scripts/mb_midgame_starts.py evaluate --workers 16
.venv/bin/python scripts/mb_midgame_starts.py report
```
