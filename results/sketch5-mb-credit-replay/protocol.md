# Replay weighting for decisions that the terminal teacher would change

Use the same 96 fit boards, 48 roster-held-out validation boards, four deployed continuations per command, warm policy, transformer and eight optimizer epochs as the paired deployed-return experiment. Only the weighting of the four-command teaching loss changes. For each seed, mark a fit board when reweighting the warm policy by its four observed win scores changes its preferred order. Within each opponent, boards marked for change and boards retaining the warm choice receive half the total teaching weight each if both types exist. Preserve the original opponent weights, all positions, the whole-policy KL penalty, initialization, minibatch order and optimizer budget.

The motivation comes from the previous comparison on this same validation panel. Treat this as a development follow-up. Advance only if the final checkpoint improves deployed validation branch wins by at least one weighted point over the warm policy and changes at least four of 48 orders on average across seeds. The frozen 640-game league and the separate confirmation pairings remain the full-game tests.

