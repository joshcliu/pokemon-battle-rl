"""Style bots: PPO opponents trained with different rewards, so they play differently.

Each bot starts from the independent PPO (shared seed 2, 262k decisions; the same start as
the exploiter) and trains against the released BC bot on the 48 expert-iteration training
rosters (reserved rosters asserted absent). Its reward is the +1/-1 outcome plus a style term
added at every decision (`pokemon_rl.opponent_panel.style_bonus`):
  offense   + opposing HP removed (team fraction) + 0.25 per opposing KO; own losses ignored
  preserve  - own HP lost - 0.25 per own faint (keep every Pokemon healthy and alive)
  guard     + 0.1 when one Pokemon uses Protect while its partner attacks; - 0.1 double Protect
  tempo     + 0.3 for setting Tailwind / Trick Room, + 0.1 Icy Wind / Electroweb,
            + 0.15 more when the partner uses Fake Out the same turn. Trained only on the 40
            training rosters that carry one of those moves.
The bots do not need to win. They need to play differently, which `report` checks with a
behavior profile (how often each bot protects, sets speed control, uses Fake Out, switches).

The final checkpoint is fixed in advance. `score` plays the frozen expert-iteration round-2
planner (tournament preview) against `start` and every trained style bot (BC preview kept)
on the 16 reserved rosters: 4 games per direction per cell per pilot seed, 2,048 per arm,
simulation base 999M. Measurement only; nothing is selected from these games.

Stages:
  check    one training game per style, then a tiny PPO update (Engaging smoke test)
  train    --style offense|preserve|guard|tempo [--seed 2] [--variant base|hard]
  sweep    --style guard : apply the fixed learning-rate choice rule to the lr* runs
  score    --arms start style-offense-2 ... : reserved-roster games, resumable shards
  report   --arms ... : planner win rate, paired change vs start, behavior profiles
"""

import argparse
import collections
import copy
import csv
import functools
import gzip
import io
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import confirm_mb_expert_iteration as confirm
import exploit_planner_mb as xp
import mb_expert_iteration as ei
import numpy as np
import torch
from mb_policy_iteration_eval import SEEDS
from poke_env.battle import Field, Move, SideCondition
from poke_env.environment import DoublesEnv
from report_mb_policy_iteration import interval
from vgc_posttrain import atomic_rows, batch_obs, team_text

from pokemon_rl import move_log
from pokemon_rl.opponent_panel import (
    SPEED_MOVES,
    STYLE_EVAL_BASE,
    STYLES,
    checkpoints_crossed,
    episode_advantages,
    style_bonus,
    style_game,
)
from pokemon_rl.rewards import health_deficit

OUT = ei.OUT / "style-bots"
RUN = ei.RUN / "style-bots"
# base: the exploiter's settings, too gentle to change a 262k-decision policy (Dec 4 run).
# hard: 4x the decisions, about 3x the learning rate, 3x the style bonus.
VARIANTS = {
    "base": dict(steps=65_536, lr=3e-5, weight=1.0),
    "hard": dict(steps=262_144, lr=1e-4, weight=3.0),
}
# Learning-rate sweep on one bot (guard), same budget and bonus as "hard". The rate for all
# four bots is chosen by `sweep` from training games vs BC only, never from reserved games.
SWEEP_RATES = ("3e-5", "1e-4", "3e-4", "1e-3")
VARIANTS |= {f"lr{r}": dict(steps=262_144, lr=float(r), weight=3.0) for r in SWEEP_RATES}
# Fixed before the sweep runs: pick the LOWEST rate whose last 16 updates (1,024 games) show
#   style   the bot's target behavior at >= 1.5x its start rate, and
#   play    a win rate vs BC no more than 10 points below its start rate.
# "Start" pools the first update of every sweep run (same starting weights, 256 games).
TARGET = {
    "offense": "attack_rate",
    "preserve": "switch_rate",
    "guard": "protect_and_attack_rate",
    "tempo": "speed-set_rate",
}
STYLE_GAIN, WIN_DROP, LAST = 1.5, 0.10, 16
# Chosen by Carol after the guard sweep (Dec 4), from training games vs BC only: the rule above
# picked lr 3e-5 at 262k by 0.4 points; at 131k the guard bot already paired Protect with an
# attack 2.3x as often as at the start with no drop in win rate, so all four bots stop there.
VARIANTS["final"] = dict(steps=131_072, lr=3e-5, weight=3.0)
EVAL_GAMES = 4
PROTECT = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap"}
CATEGORIES = (
    "pass",
    "switch",
    "protect",
    "speed-set",
    "speed-hit",
    "fakeout",
    "attack",
    "setup",
    "status",
)


def tag(style, seed, variant="base"):
    return f"style-{style}-{seed}" + ("" if variant == "base" else f"-{variant}")


@functools.lru_cache(maxsize=1)
def speed_rosters():
    return tuple(
        t for t in xp.rosters() if any(f"- {m}\n" in team_text(t) + "\n" for m in SPEED_MOVES)
    )


def learner_rosters(style):
    return speed_rosters() if style == "tempo" else xp.rosters()


# ---------------------------------------------------------------- what a chosen order does


def category(view, action, slot):
    o = int(action[slot])
    if o <= 0:  # 0 pass; negative indices are default/forfeit, never sampled
        return "pass"
    if o <= 6:
        return "switch"
    move = DoublesEnv._action_to_order_individual(np.int64(o), view, True, slot).order
    if not isinstance(move, Move):
        return "status"
    target = (o - 7) % 5 - 2
    mon = view.active_pokemon[slot]
    if move.id in PROTECT:
        return "protect"
    if move.id == "tailwind":
        return "status" if SideCondition.TAILWIND in view.side_conditions else "speed-set"
    if move.id == "trickroom":
        return "status" if Field.TRICK_ROOM in view.fields else "speed-set"
    if move.id in ("icywind", "electroweb"):
        return "speed-hit"
    if move.id == "fakeout":
        return "fakeout" if mon is not None and mon.first_turn else "status"
    if move.base_power and target >= 0:
        return "attack"
    boosts = move.boosts or {}
    if getattr(move.target, "name", "") == "SELF" and any(v > 0 for v in boosts.values()):
        return "setup"
    return "status"


def categories(view, action):
    return tuple(category(view, action, s) for s in range(2))


def board(view):
    own, foe = list(view.team.values()), list(view.opponent_team.values())
    return dict(
        own_deficit=sum(map(health_deficit, own)),
        foe_deficit=sum(map(health_deficit, foe)),
        own_fainted=sum(m.fainted for m in own),
        foe_fainted=sum(m.fainted for m in foe),
    )


def profile(counts, decisions):
    """Share of decisions with each order kind (either slot), plus the guard/tempo combos."""
    row = {f"{k}_rate": counts[k] / max(1, decisions) for k in CATEGORIES}
    row["protect_and_attack_rate"] = counts["protect+attack"] / max(1, decisions)
    row["fakeout_and_speed_rate"] = counts["fakeout+speed-set"] / max(1, decisions)
    return row


def tally(counts, cats):
    for c in set(cats):
        counts[c] += 1
    if set(cats) == {"protect", "attack"}:
        counts["protect+attack"] += 1
    if set(cats) == {"fakeout", "speed-set"}:
        counts["fakeout+speed-set"] += 1


# ---------------------------------------------------------------- training (vs BC)


@torch.no_grad()
def play_training_game(job):
    style, seed, game, weights, weight = job
    model = xp.worker_model(weights)
    g = style_game(style, seed, game, learner_rosters(style), xp.rosters())
    match, bc = xp.worker_match()
    match.opponent = bc  # the released BC bot, its own learned preview
    match.reset(g["learner_team"], g["bc_team"], g["sim"], g["side"], preview="native")
    torch.manual_seed(g["sim"] + 700_000_000)
    obs, actions, logp, values, bonus = [], [], [], [], []
    counts = collections.Counter()
    done = False
    while not done:
        ob = match.obs()
        a, v, lp = model(batch_obs(ob))
        cats = categories(match.view, a[0].tolist())
        before = board(match.view)
        obs.append(ob)
        actions.append(a[0].numpy())
        logp.append(float(lp))
        values.append(float(v))
        done, reward = match.step(a[0].tolist())
        bonus.append(weight * style_bonus(style, before, board(match.view), cats))
        tally(counts, cats)
    record = dict(
        style=style,
        style_seed=seed,
        game=game,
        learner_team=Path(g["learner_team"]).stem,
        bc_team=Path(g["bc_team"]).stem,
        sim=g["sim"],
        side=g["side"],
        lineup=match.lineup,
        opp_lineup=match.opponent.lineup,
        reward=reward,
        style_return=float(sum(bonus)),
        turns=match.battle.turn,
        decisions=len(obs),
    ) | {k: counts[k] for k in (*CATEGORIES, "protect+attack", "fakeout+speed-set")}
    rewards = np.asarray(bonus)
    rewards[-1] += reward
    return record, dict(obs=obs, actions=actions, logp=logp, values=values, rewards=rewards)


def ppo_update(model, optimizer, gen, episodes):
    """`exploit_planner_mb.ppo_update` with a reward at every decision instead of only the end."""
    obs, acts, old, adv, ret = [], [], [], [], []
    for ep in episodes:
        a, r = episode_advantages(ep["rewards"], ep["values"], xp.GAMMA, xp.LAM)
        obs += ep["obs"]
        acts += ep["actions"]
        old += ep["logp"]
        adv.append(a)
        ret.append(r)
    batch = {k: torch.as_tensor(np.stack([o[k] for o in obs])) for k in obs[0]}
    acts = torch.as_tensor(np.stack(acts))
    old = torch.tensor(old)
    adv = torch.as_tensor(np.concatenate(adv), dtype=torch.float32)
    ret = torch.as_tensor(np.concatenate(ret), dtype=torch.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = []
    for _ in range(xp.EPOCHS):
        for idx in torch.randperm(len(old), generator=gen).split(xp.MINIBATCH):
            _, pred, lp, entropy = model.decision(
                {k: v[idx] for k, v in batch.items()}, action=acts[idx]
            )
            ratio = (lp - old[idx]).exp()
            clip = ratio.clamp(1 - xp.CLIP, 1 + xp.CLIP)
            pg = torch.minimum(adv[idx] * ratio, adv[idx] * clip)
            loss = -pg.mean() + xp.VF * (pred - ret[idx]).square().mean()
            loss = loss - xp.ENT * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            stats.append(((ratio - 1).abs() > xp.CLIP).float().mean().item())
    return loss.item(), float(np.mean(stats))


def batch_log(records):
    counts = collections.Counter()
    for r in records:
        for k in (*CATEGORIES, "protect+attack", "fakeout+speed-set"):
            counts[k] += r[k]
    decisions = sum(r["decisions"] for r in records)
    return dict(
        wins=sum(r["reward"] == 1 for r in records),
        batch_games=len(records),
        style_return=float(np.mean([r["style_return"] for r in records])),
    ) | profile(counts, decisions)


def train(style, seed, variant, jobs):
    v = VARIANTS[variant]
    steps = v["steps"]
    dest = RUN / tag(style, seed, variant)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "policy.pt").exists():
        print("already trained", dest, flush=True)
        return
    torch.set_num_threads(4)
    torch.manual_seed(5500 + 10 * STYLES.index(style) + seed)
    model = copy.deepcopy(xp.start_model()).requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=v["lr"], eps=1e-5)
    gen = torch.Generator().manual_seed(6600 + 10 * STYLES.index(style) + seed)
    logs, games, decisions = [], [], 0
    if (dest / "progress.pt").exists():
        ck = torch.load(dest / "progress.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        gen.set_state(ck["generator"])
        logs, games, decisions = ck["logs"], ck["games"], ck["decisions"]
        print(f"resuming at {decisions} decisions, {len(games)} games", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
        while decisions < steps:
            weights = (str(dest / "rollout.pt"), len(logs))
            xp.save_atomic(dict(state=model.state_dict(), update=len(logs)), dest / "rollout.pt")
            first = len(games)
            batch = [
                (style, seed, first + k, weights, v["weight"]) for k in range(xp.GAMES_PER_UPDATE)
            ]
            results = list(pool.map(play_training_game, batch, chunksize=1))
            records = [r for r, _ in results]
            loss, clipped = ppo_update(model, optimizer, gen, [e for _, e in results])
            before, decisions = decisions, decisions + sum(r["decisions"] for r in records)
            games.extend(records)
            logs.append(
                dict(update=len(logs) + 1, decisions=decisions, games=len(games))
                | batch_log(records)
                | dict(loss=loss, clipped=clipped)
            )
            print(style, seed, logs[-1], flush=True)
            for mark in checkpoints_crossed(before, decisions, xp.MARKS):
                xp.save_atomic(
                    dict(state=model.state_dict(), decisions=decisions), dest / f"{mark}.pt"
                )
            xp.save_atomic(
                dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    generator=gen.get_state(),
                    logs=logs,
                    games=games,
                    decisions=decisions,
                ),
                dest / "progress.pt",
            )
            atomic_rows(dest / "training.csv", logs)
    atomic_rows(dest / "episodes.csv", games)
    final = dict(
        state=model.state_dict(),
        style=style,
        seed=seed,
        decisions=decisions,
        budget=steps,
        variant=variant,
        lr=v["lr"],
        weight=v["weight"],
        start=xp.START,
        games=len(games),
    )
    xp.save_atomic(final, dest / "policy.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_rows(OUT / f"training-{tag(style, seed, variant)}.csv", logs)


def sweep(style, seed):
    """Apply the fixed choice rule to the learning-rate sweep's training logs."""
    col = TARGET[style]
    logs = {}
    for r in SWEEP_RATES:
        file = RUN / tag(style, seed, f"lr{r}") / "training.csv"
        with file.open() as h:
            logs[r] = list(csv.DictReader(h))

    def rates(rows):
        games = sum(int(x["batch_games"]) for x in rows)
        wins = sum(int(x["wins"]) for x in rows) / games
        return wins, float(np.mean([float(x[col]) for x in rows]))

    start_win, start_style = rates([logs[r][0] for r in SWEEP_RATES])
    print(f"start: win {start_win:.3f}, {col} {start_style:.3f}")
    out, chosen = [], None
    for r in SWEEP_RATES:
        assert int(logs[r][-1]["decisions"]) >= VARIANTS[f"lr{r}"]["steps"], f"lr {r} unfinished"
        win, rate = rates(logs[r][-LAST:])
        style_ok = rate >= STYLE_GAIN * start_style
        play_ok = win >= start_win - WIN_DROP
        if chosen is None and style_ok and play_ok:
            chosen = r
        out.append(
            dict(
                lr=r,
                last_win=win,
                **{f"last_{col}": rate},
                style_ok=style_ok,
                play_ok=play_ok,
                start_win=start_win,
                **{f"start_{col}": start_style},
            )
        )
        print(out[-1], flush=True)
    for row in out:
        row["chosen"] = row["lr"] == chosen
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_rows(OUT / f"sweep-{style}-{seed}.csv", out)
    print(f"chosen learning rate: {chosen or 'none passed both checks'}", flush=True)


def check():
    """Smoke test on training rosters only: one game per style, one tiny PPO update."""
    model = copy.deepcopy(xp.start_model()).requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=xp.LR, eps=1e-5)
    gen = torch.Generator().manual_seed(1)
    print(f"{len(xp.rosters())} training rosters, {len(speed_rosters())} with speed control")
    episodes = []
    for style in STYLES:
        record, ep = play_training_game((style, 2, 99_990, None, 1.0))
        print(record, flush=True)
        assert record["decisions"] == len(ep["obs"]) == len(ep["rewards"]) > 0
        assert record["opp_lineup"] and len(set(record["opp_lineup"])) == 4
        again, _ = play_training_game((style, 2, 99_990, None, 1.0))
        if again != record:
            print("WARNING: replaying the same training game gave a different result", flush=True)
        episodes.append(ep)
    loss, clipped = ppo_update(model, optimizer, gen, episodes)
    print(f"update ok: loss {loss:.4f}, clipped {clipped:.3f}", flush=True)


# ---------------------------------------------------------------- reserved-roster measurement

_COUNTS = collections.Counter()


@functools.lru_cache(maxsize=2)
def load_bot(arm):
    model = copy.deepcopy(xp.start_model())
    if arm != "start":
        ck = torch.load(RUN / arm / "policy.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state"])
    return model.eval().requires_grad_(False)


def installer(arm):
    """Replacement for `ei.transfer_rival`: the opponent samples from `arm` (BC preview kept)."""

    def install(match):
        match.opponent = copy.copy(match.opponent)
        match.opponent.generator = torch.Generator()
        bot = load_bot(arm)

        def rival(view):
            raw = match.player.embed_battle(view, fake_rating=2000)
            mask = np.asarray(DoublesEnv.get_action_mask(view), dtype=np.int8)
            chosen = match.opponent.sample(bot, batch_obs(dict(observation=raw, action_mask=mask)))
            action = chosen[0][0].numpy()
            tally(_COUNTS, categories(view, action.tolist()))
            _COUNTS["decisions"] += 1
            order = DoublesEnv.action_to_order(action, view, strict=True)
            return order.message.removeprefix("/choose ")

        match.opponent.order = rival

    return install


def cells(s):
    for i, j, d, own, foe, _ in confirm.cells("primary", s):
        yield i, j, d, own, foe, STYLE_EVAL_BASE + 10000 * i + 100 * j + 20 * d


def shard(arm, seed, i, j, d, folder="reserved"):
    return RUN / folder / arm / f"s{seed}-{i}-{j}-{d}.csv"


def eval_task(job):
    arm, seed, rnd, cell, games, folder = job
    dest = shard(arm, seed, *cell[:3], folder)
    if dest.exists():
        return
    ei.transfer_rival = installer(arm)
    _COUNTS.clear()
    with move_log.capture(ei) as logs:
        rows = ei.play_games(seed, rnd, "planner", cell, games, transfer=True)
    for r in rows:
        r["opponent"] = arm
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.with_suffix(".json").write_text(json.dumps(dict(_COUNTS)))
    move_log.save(move_log.sidecar(dest), rows, logs)
    atomic_rows(dest, rows)  # written last: its presence marks the shard finished


def score(arms, jobs, games, limit=None, folder="reserved"):
    lock = confirm.frozen()
    for a in arms:
        assert a == "start" or (RUN / a / "policy.pt").exists(), f"train {a} first"
    s = confirm.spec()
    todo = [
        (a, p, lock["round"], c, games, folder)
        for a in arms
        for p in SEEDS
        for c in list(cells(s))[:limit]
        if not shard(a, p, *c[:3], folder).exists()
    ]
    print(f"{len(todo)} shards to play", flush=True)
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for k, _ in enumerate(pool.map(eval_task, todo, chunksize=1), 1):
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} shards", flush=True)


def report(arms, games, variant):
    name = "reserved" + ("" if variant == "base" else f"-{variant}")
    confirm.frozen()
    s = confirm.spec()
    a, b = s["confirmation_a"], s["confirmation_b"]
    data, behavior, rows = {}, {}, []
    for arm in arms:
        x = np.full((len(SEEDS), len(a), len(b), 2, games), np.nan)
        counts = collections.Counter()
        for si, p in enumerate(SEEDS):
            for i, j, d, *_ in cells(s):
                dest = shard(arm, p, i, j, d)
                with dest.open() as h:
                    part = list(csv.DictReader(h))
                assert len(part) == games
                counts.update(json.loads(dest.with_suffix(".json").read_text()))
                for k, r in enumerate(part):
                    x[si, i, j, d, k] = r["reward"] == "1"
                    rows.append(r)
        assert np.isfinite(x).all()
        data[arm], behavior[arm] = x, profile(counts, counts["decisions"])
    out = []
    start = data.get("start")
    for arm, x in data.items():
        # Win rate of the PLANNER against this opponent.
        lo, hi = interval(x.mean(3))
        row = dict(opponent=arm, planner_wins=int(x.sum()), games=x.size)
        row |= dict(planner_win_pct=100 * x.mean(), low=lo, high=hi)
        if start is not None and arm != "start":
            dlo, dhi = interval((x - start).mean(3))
            row |= dict(change_vs_start=100 * (x - start).mean(), change_low=dlo, change_high=dhi)
        out.append(row | behavior[arm])
        print(out[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # The reference arm has no change columns; give every row the same columns.
    out = [{k: r.get(k, "") for k in dict.fromkeys(k for r in out for k in r)} for r in out]
    atomic_rows(OUT / f"{name}.csv", out)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (OUT / f"{name}-games.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=("check", "train", "sweep", "score", "report"))
    p.add_argument("--style", choices=STYLES, default="offense")
    p.add_argument("--seed", type=int, default=2, choices=(2, 3, 4, 5))
    p.add_argument("--variant", choices=tuple(VARIANTS), default="base")
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--arms", nargs="+", help="default: start + the four bots of --variant")
    p.add_argument("--games", type=int, default=EVAL_GAMES)
    p.add_argument("--limit", type=int, help="smoke test: only the first N reserved cells")
    p.add_argument(
        "--folder",
        default="reserved",
        help="score into RUN/<folder> instead of RUN/reserved (a fresh folder replays games "
        "that already have shards, e.g. to collect move logs); report reads only 'reserved'",
    )
    a = p.parse_args()
    a.arms = a.arms or ["start", *(tag(x, 2, a.variant) for x in STYLES)]
    xp.rosters()  # asserts the training rosters exclude every reserved roster
    if a.stage == "check":
        check()
    elif a.stage == "sweep":
        sweep(a.style, a.seed)
    elif a.stage == "train":
        train(a.style, a.seed, a.variant, a.jobs)
    elif a.stage == "score":
        score(a.arms, a.jobs, a.games, a.limit, a.folder)
    else:
        report(a.arms, a.games, a.variant)


if __name__ == "__main__":
    main()
