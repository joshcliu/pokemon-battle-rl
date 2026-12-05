# PPO on the actor that proposes both allied commands

Start all arms from the 63.29% modal-opponent planner's proposal distribution. Copy its joint-command head and the actor transformer that produces its Pokémon tokens. Update the joint-command head, the last transformer block and a learned value baseline. Preserve the released base action logits, mechanics bias, native BC preview, opponent forecast, eight-candidate/eight-world/three-turn search and frozen leaf.

Train four seeds in four PPO updates. In each update, all arms play the same 32 opening fixtures from preview using their own stochastic proposal policy without candidate-side search. Terminal win/draw/loss is +1/0/−1. Use GAE (gamma 1, lambda .95), temperature .75, PPO clipping .2, two passes and eight minibatches per pass. All arms take the same number of optimizer steps. The logged number of real decisions and the number of completed games distinguish interaction and optimizer budgets.

* Short PPO uses the 128 ordinary full games per seed.
* Equal-budget terminal PPO plays 304 additional full games per update. Their teams, opponents and seats match the corresponding archived branch roots. Each is a fresh game from preview with its own seed.
* PPO with paired returns uses the 128 ordinary games plus 1,216 archived natural terminal continuations per seed. The 152 fitting positions receive two draws per each of four legal allied commands. Each update uses a new group of 38 positions. Optimize the conditional distribution over those four commands toward the incumbent proposal logits tilted by measured win advantage at temperature .20. The auxiliary cross-entropy has coefficient .30. The archived continuations used the incumbent after the measured action. No data from held-out rosters enters an update.

The last two arms each use 1,344 terminal outcomes per seed. The short control matches the amount of new on-policy training in the auxiliary arm. Counterfactual branches start in midgame, so equal outcome counts need not imply equal simulator decision counts. Shared initial-rollout files may be read by more than one arm.

Check initial action and search parity. Evaluate final checkpoints on the same 128 validation games against all five opponents and four seeds 2–5, with paired matchup bootstrap intervals. Also evaluate proposal-only play with the frozen initial actor as control. Only searched play selects a candidate: advance the strongest final arm if it gains at least one weighted point over the matched incumbent; ties favor equal-budget terminal PPO. Require 70% on the unchanged 640-game development league before opening the 1,280-game independent confirmation, which must also reach 70%. The final 16-team reserve stays sealed.

