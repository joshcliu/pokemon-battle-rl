# Three-turn continuation-policy pilot

We compare two ways of playing out turns two and three of a simulated battle. The primary outcome is the paired difference in full-game score against the released VGC-Bench BC opponent, starting at native BC preview for both players. A win counts as one point, a tie as half. Each completed game also records raw W/D/L and wall time per live decision.

## Fixtures

The roster lock excludes 180 earlier rosters and limits overlap to three species. Pair the two lists in the manifest by index. For each of the eight roster pairs use both team directions and checkpoint seeds 2, 3, 4 and 5, for 64 games per arm. Each fixture has one common simulator seed, seat, and preview RNG for all arms. This pilot covers eight roster pairs; the 56 other cross-pairings are outside the pilot. Development/debugging uses MB449 and MB168 from the previous gap study.

## Arms

- **Original planner** uses the shipped round-2 implementation.
- **Heuristic continuations** use the original heuristic for subsequent moves and default replacements, with immutable simulated stat-boost snapshots.
- **Neural continuations** use the identical immutable snapshots. Carol’s frozen round-2 actor plus its usual mechanics prior chooses our later joint commands. The released stochastic BC network chooses the other side’s later commands. This includes forced replacements. All pending sides are observed before submitting either command.

All arms use Carol’s frozen round-2 root policy, up to eight identical proposed joint actions, eight deterministically sampled hidden worlds, the incumbent first opponent reply, three turns of lookahead, the same seed-specific 23-feature leaf model, blending weights and policy tie-break term. With fewer than two usable worlds the unchanged root planner uses its fallback. The opponent’s simulated private sets and brings come from the frozen public belief model. The modeled opponent observes the public game history and its own sampled request. Actual hidden opponent state and submitted commands are unavailable to either decision network. Random opponent draws in continuations are keyed by the root, world, turn and replacement phase, shared across candidates.

Compare matched fixtures and run a paired 20,000-resample interval over the eight roster pairs with both directions and four seeds kept together. This interval is conditional on the four checkpoints. Report the rate of win reversals and per-seed outcomes. Record live decision latency for searched requests after game opening and separately for paired openings. Timings include observation encoding, inference, search and interprocess communication. Treat the result as preliminary given the small number of independent roster pairs.

During development a matched-root check found that the original simulator retained a reference to the Pokémon’s boosts. Subsequent moves could therefore change an earlier leaf. The two primary arms copy boosts at snapshot creation. The original planner supplies a separate control to quantify the effect of that correction. On both development directions, compare each neural forecast’s first ply against the original depth-one engine. On held-out games verify identical lineups, root inputs and immediate opening leaves between the two primary arms. The new arms do not change PPO, its reward, or any trained weights.

