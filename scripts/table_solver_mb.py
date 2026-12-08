"""Opponent #6: a table-solving bot that anticipates our reply and plays a mixed strategy.

Plan and fairness rules: experimental/strategy-notes/table-solver-opponent-plan.md (approved by Carol, Dec 5).

The bot sits in the opponent's seat and keeps BC's learned team preview. At each searched
decision it
  1. projects its own board (its own sets exactly, ours only from the open sheet);
  2. samples our hidden spreads and reserves with the planner's own belief code, run from
     its side (`private_prior`, `public_beliefs`), W = 4 worlds;
  3. shortlists 8 of its own joint orders (rows): BC's top orders (table-bc), or BC's and each
     style bot's top order (table-styles), filled for diversity like the planner;
  4. shortlists 8 likely replies from us (columns) from generic player types run on the
     imagined observation of our side: BC (+ the four style bots), plus the heuristic reply;
  5. simulates each (row, column) pair for one turn in every world and scores it with a
     23-feature win-chance value refit on BC-vs-BC games;
  6. solves the averaged table by regret matching+ and samples its order from the row mix.
It never loads our PPO policy, an expert-iteration checkpoint, the ES mechanics weights or our
true sets; `check` asserts this. On forced switches or when search is not possible it plays
BC's sampled order.

Arms: bc (plain BC), mirror-bc (the planner's own reply-deep search from the opponent's seat
with BC as prior: same rows, beliefs and value, argmax, no table), table-bc, table-styles.

Stages (run on Engaging only, scripts/engaging/table.sbatch):
  check         BC-vs-bot game per arm with planner checkpoints blocked; simulator equivalence;
                one planner game per arm with seconds per move
  value         560 BC-vs-BC training-roster games (base 987M), refit the leaf value
  train-score   planner vs every arm on 32 training cells, 512 games per arm (base 988M)
  train-report  win rates, bot behavior, and the fixed pick rule -> table-solver/train-pick.json
  score         reserved rosters, bc + mirror-bc + the picked table bot, 2,048 games each (989M)
  report        planner win rate, crossed-bootstrap interval, change vs mirror-bc and vs bc
"""

import argparse
import atexit
import collections
import contextlib
import copy
import csv
import functools
import gzip
import hashlib
import io
import json
import multiprocessing
import selectors
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import confirm_mb_expert_iteration as confirm
import mb_expert_iteration as ei
import mb_opponent_belief as belief_mod
import mb_opponent_search as search_mod
import numpy as np
import style_bots_mb as sb
import torch
from mb_endgame_value import regress
from mb_midgame_plan import backed_up_values, features, projection, valid
from mb_opening_planner import text_choice
from mb_opponent_belief import public_beliefs
from mb_policy_iteration_eval import SEEDS, distribution
from poke_env.environment import DoublesEnv
from report_mb_policy_iteration import interval
from vgc_posttrain import Match, atomic_rows, batch_obs, players

from pokemon_rl import move_log
from pokemon_rl.battle import node_binary
from pokemon_rl.opponent_panel import STYLES
from pokemon_rl.regret import entropy, solve
from pokemon_rl.vgcbench import CACHE

ROOT = ei.ROOT
OUT = ei.OUT / "table-solver"
RUN = ei.RUN / "table-solver"

# Simulator seed bases. 990M-992M belong to the confirmation (992M = its transfer games),
# 993M-999M to the earlier opponent tests; 987M-989M were unused (checked Dec 5).
VALUE_BASE = 987_000_000  # BC-vs-BC games for the leaf-value refit, training rosters
TRAIN_BASE = 988_000_000  # planner vs each arm, training rosters
EVAL_BASE = 989_000_000  # planner vs the chosen arms, reserved rosters (measurement only)

ARMS = ("bc", "mirror-bc", "table-bc", "table-styles", "table-bc-d3", "table-styles-d3")
# -d3 arms (added Dec 5 at Carol's request): 8 worlds and the mirror's 3-step lookahead with
# its weights, so the table bots search as deep as the mirror. The 1-step arms stay recorded.
DEEP = ("table-bc-d3", "table-styles-d3")
WORLDS = 4  # sampled worlds per table
ROWS = 8
COLUMNS = 8
ITERATIONS = 2000  # regret-matching+ iterations
MIRROR = search_mod.CONFIGS["reply-deep"]  # (width 8, 8 worlds, 3-step weights)
VALUE_GAMES, VALUE_BLOCK = 560, 14
TRAIN_CELLS, TRAIN_GAMES = 32, 2  # x 2 directions x 4 pilot seeds = 512 games per arm
EVAL_GAMES = 4  # per direction per cell per pilot seed = 2,048 games per arm
TIE = 1.0  # pick rule: table-bc unless table-styles is more than 1 point harder


# ---------------------------------------------------------------- models (generic players only)


@contextlib.contextmanager
def quiet_rng():
    """Loading or running the bot must not move the global torch RNG the planner game uses."""
    with torch.random.fork_rng(devices=[]):
        yield


@functools.lru_cache(maxsize=1)
def bc_model():
    from mb_policy import FineTune

    with quiet_rng():
        return FineTune("native").eval().requires_grad_(False)


@functools.lru_cache(maxsize=1)
def style_models():
    with quiet_rng():
        return tuple(sb.load_bot(sb.tag(s, 2, "final")) for s in STYLES)


@functools.lru_cache(maxsize=1)
def beta():
    return np.load(RUN / "value.npy")


def pwin(leaf):
    if isinstance(leaf, (int, float)):
        return float(leaf)
    return float(1 / (1 + np.exp(-np.clip(features(leaf) @ beta(), -25, 25))))


class TableEngine(search_mod.ReplyForecaster):
    """Same protocol as the planner's forecaster, on the versioned copy with a table operation."""

    def __init__(self):
        self.process = subprocess.Popen(
            [node_binary(), str(ROOT / "simulator/table_search.cjs"), str(CACHE / "showdown")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        atexit.register(self.close)

    def table(self, pos, orders, beliefs, columns=COLUMNS, depth=1):
        key = hashlib.sha256(
            ("table" + json.dumps(pos, sort_keys=True, separators=(",", ":"))).encode()
        ).hexdigest()
        packet = dict(
            position=pos,
            orders=orders,
            beliefs=beliefs,
            samples=len(beliefs),
            columns=columns,
            depth=depth,
            key=key,
            operation="table",
        )
        self.process.stdin.write(json.dumps(packet) + "\n")
        self.process.stdin.flush()
        if not self.selector.select(90):
            raise TimeoutError("Table simulator did not return")
        result = json.loads(self.process.stdout.readline())
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["worlds"]


@functools.lru_cache(maxsize=1)
def table_engine():
    return TableEngine()


class _Spy:
    """Stands in for BC inside `public_beliefs` and keeps the imagined observations it built."""

    def __init__(self, player):
        self._player, self.policy, self.inputs = player, self, None

    def __getattr__(self, name):
        return getattr(self._player, name)

    def get_logits(self, inputs, actor_grad):
        self.inputs = inputs
        return self._player.policy.get_logits(inputs, actor_grad=actor_grad)


# ---------------------------------------------------------------- the bot

DECISIONS = []  # per-decision records of the current shard


class TableBot:
    def __init__(self, arm, seed):
        assert arm in ARMS[1:], arm
        self.arm, self.seed = arm, seed
        self.styles = style_models() if arm.startswith("table-styles") else ()
        deep = arm in DEEP
        self.worlds = MIRROR[1] if deep else WORLDS
        self.weights = np.asarray(MIRROR[2]) if deep else np.ones(1)
        bc_model()
        self.prior, self.sim, self.calls = None, None, 0
        self.compare = False  # check: also replay the mirror forecast on the table simulator

    def new_game(self, own, foe, sim):
        # The bot's roster is `foe`; it sees ours only through the open sheet.
        self.prior = ei.public_info(foe, own, self.seed)[1]
        self.sim, self.calls = sim, 0

    def rows(self, view, obs):
        pairs, logp = distribution(bc_model(), obs)
        logp = logp.numpy()
        ranked = logp.argsort()[::-1].tolist()
        lead = [ranked[0]]
        for model in self.styles:
            other, other_logp = distribution(model, obs)
            assert torch.equal(other, pairs), "style bot saw a different legal action set"
            lead.append(int(other_logp.argmax()))
        lead = list(dict.fromkeys(lead))
        ids = list(dict.fromkeys([*lead, *ranked]))[: max(4, len(lead))]
        acts = pairs.numpy()
        while len(ids) < min(ROWS, len(ranked)):
            distance = (acts[:, None, :] != acts[ids][None, :, :]).sum(2).min(1)
            diverse = logp + 0.8 * distance
            diverse[ids] = -np.inf
            ids.append(int(diverse.argmax()))
        orders = [text_choice(view, acts[j].tolist()).removeprefix("/choose ") for j in ids]
        return pairs, logp, ids, orders, len(lead)

    def imagined(self, view, pos, count):
        real = players()
        spy = _Spy(real[0])
        original = belief_mod.players
        belief_mod.players = lambda: (spy, real[1])
        try:
            records = public_beliefs(view, pos, self.prior, count)
        finally:
            belief_mod.players = original
        per = [np.asarray([r["logits"] for r in records])]
        for model in self.styles:
            logits, _ = model.battle_logits(spy.inputs)
            logits = logits.reshape(count, 2, 107).numpy()
            assert np.isfinite(logits).all()
            per.append(logits)
        for k, r in enumerate(records):
            r["models"] = [p[k].tolist() for p in per]
        return records

    @torch.no_grad()
    def decide(self, view, obs):
        """Return an order string, or None to fall back to BC's sampled order."""
        start = time.perf_counter()
        self.calls += 1
        record = dict(arm=self.arm, sim=self.sim, turn=view.turn, searched=False)
        DECISIONS.append(record)
        mask = obs["action_mask"]
        if any(view.force_switch) or int(mask[0, :107].sum()) * int(mask[0, 107:].sum()) < 2:
            return None
        pos = projection(view)
        if not valid(pos):
            return None
        with quiet_rng():
            pairs, logp, ids, orders, leads = self.rows(view, obs)
            if len(ids) < 2:
                return None
            if self.arm == "mirror-bc":
                choice = self.mirror(view, pos, logp, ids, orders, record)
            else:
                choice = self.table(view, pos, orders, record)
        if choice is None:
            return None
        record |= dict(searched=True, seconds=time.perf_counter() - start, style_rows=leads - 1)
        return choice

    def mirror(self, view, pos, logp, ids, orders, record):
        _, n, weights = MIRROR
        beliefs = public_beliefs(view, pos, self.prior, n)
        worlds = search_mod.engine().forecast(pos, orders, beliefs, len(weights))
        if self.compare:
            again = table_engine().forecast(pos, orders, beliefs, len(weights))
            assert again == worlds, "table_search.cjs differs from the frozen simulator"
        if len(worlds) < 2:
            return None
        values = backed_up_values(worlds, beta(), len(weights)) @ np.asarray(weights)
        best = int((values + 0.025 * (logp[ids] - logp[ids[0]])).argmax())
        record |= dict(rows=len(ids), columns=0, chosen=best, entropy=0.0, top=1.0, mixed=False)
        return orders[best]

    def table(self, view, pos, orders, record):
        beliefs = self.imagined(view, pos, self.worlds)
        depth = len(self.weights)
        out = table_engine().table(pos, orders, beliefs, COLUMNS, depth)

        def cell(leaf):
            if leaf is None:
                return np.nan
            trace = [leaf] if depth == 1 else leaf
            return float(np.dot(self.weights, [pwin(x) for x in trace]))

        vals = np.array(
            [[[cell(leaf) for leaf in row] for row in w] for w in out["leaves"]], dtype=float
        ).reshape(len(out["leaves"]), len(orders), len(out["columns"]))
        with np.errstate(all="ignore"):
            payoff = np.nanmean(vals, 0)
        cols = ~np.isnan(payoff).all(0)
        payoff = payoff[:, cols]
        rows = ~np.isnan(payoff).any(1)
        payoff = payoff[rows]
        if payoff.shape[0] < 2 or payoff.shape[1] < 1:
            return None
        x, y, value, gap = solve(payoff, ITERATIONS)
        rng = np.random.default_rng([6203, self.sim, view.turn, self.calls])
        k = int(rng.choice(len(x), p=x / x.sum()))
        chosen = int(np.flatnonzero(rows)[k])
        record |= dict(
            rows=int(rows.sum()),
            columns=int(cols.sum()),
            chosen=chosen,
            entropy=entropy(x),
            top=float(x.max()),
            mixed=bool((x >= 0.1).sum() > 1),
            value=value,
            gap=gap,
        )
        return orders[chosen]


def installer(arm, seed, compare=False):
    """Replacement for `ei.transfer_rival`: put `arm` in the opponent's seat (BC preview kept)."""

    def install(match):
        if arm == "bc":
            return
        match.opponent = copy.copy(match.opponent)
        match.opponent.generator = torch.Generator()
        fallback = match.opponent.order  # BC's sampled order, the opponent's own stream
        bot = TableBot(arm, seed)
        bot.compare = compare
        reset = match.reset

        def new_reset(own, foe, sim, side, *args, **kwargs):
            bot.new_game(own, foe, sim)  # before the reset: it may reuse the shared simulator
            reset(own, foe, sim, side, *args, **kwargs)

        def rival(view):
            raw = match.player.embed_battle(view, fake_rating=2000)
            mask = np.asarray(DoublesEnv.get_action_mask(view), dtype=np.int8)
            choice = bot.decide(view, batch_obs(dict(observation=raw, action_mask=mask)))
            return fallback(view) if choice is None else choice

        match.reset = new_reset
        match.opponent.order = rival

    return install


# ---------------------------------------------------------------- schedules


def train_cells():
    s = confirm.spec()
    a, b = s["own_train"], s["foe_train"]
    picks = np.random.default_rng(988).choice(len(a) * len(b), size=TRAIN_CELLS, replace=False)
    for n in sorted(int(p) for p in picks):
        i, j = divmod(n, len(b))
        for d in range(2):
            own, foe = (b[j], a[i]) if d else (a[i], b[j])
            yield i, j, d, own, foe, TRAIN_BASE + 10000 * i + 100 * j + 20 * d


def eval_cells():
    for i, j, d, own, foe, _ in confirm.cells("primary", confirm.spec()):
        yield i, j, d, own, foe, EVAL_BASE + 10000 * i + 100 * j + 20 * d


def shard(folder, arm, seed, i, j, d):
    return RUN / folder / arm / f"s{seed}-{i}-{j}-{d}.csv"


def eval_task(job):
    arm, seed, rnd, cell, games, folder = job
    dest = shard(folder, arm, seed, *cell[:3])
    if dest.exists():
        return
    ei.transfer_rival = installer(arm, seed)
    DECISIONS.clear()
    with move_log.capture(ei) as logs:
        rows = ei.play_games(seed, rnd, "planner", cell, games, transfer=True)
    for r in rows:
        r["opponent"] = arm
    dest.parent.mkdir(parents=True, exist_ok=True)
    side = dest.with_name(dest.stem + ".decisions.json.gz")
    side.write_bytes(gzip.compress(json.dumps(DECISIONS).encode(), mtime=0))
    move_log.save(move_log.sidecar(dest), rows, logs)
    atomic_rows(dest, rows)  # written last: its presence marks the shard finished


def play(arms, folder, cells, games, jobs, limit=None):
    lock = confirm.frozen()
    cells = list(cells)[:limit]  # a generator would be used up by the first arm and seed
    if any(a.startswith("table") or a == "mirror-bc" for a in arms):
        assert (RUN / "value.npy").exists(), "run the value stage first"
    todo = [
        (a, p, lock["round"], c, games, folder)
        for a in arms
        for p in SEEDS
        for c in cells
        if not shard(folder, a, p, *c[:3]).exists()
    ]
    print(f"{len(todo)} shards to play", flush=True)
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for k, _ in enumerate(pool.map(eval_task, todo, chunksize=1), 1):
            if k % 25 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} shards", flush=True)


# ---------------------------------------------------------------- leaf value (BC vs BC)


@torch.no_grad()
def value_block(block):
    dest = RUN / "value" / f"{block:03}.npz"
    if dest.exists():
        return
    s = confirm.spec()
    match, model = Match(), bc_model()
    xs, ys, gs = [], [], []
    for g in range(block * VALUE_BLOCK, (block + 1) * VALUE_BLOCK):
        rng = np.random.default_rng([987, g])
        own, foe = str(rng.choice(s["own_train"])), str(rng.choice(s["foe_train"]))
        if g % 2:
            own, foe = foe, own
        sim = VALUE_BASE + g
        match.reset(own, foe, sim, ("p1", "p2")[g % 2], preview="native")
        frames, done = [], False
        while not done:
            pos = projection(match.view)
            if valid(pos):
                frames.append(features(pos))
            pairs, logp = distribution(model, batch_obs(match.obs()))
            p = np.exp(logp.numpy() - logp.numpy().max())
            done, r = match.step(pairs[int(rng.choice(len(p), p=p / p.sum()))].tolist())
        xs.extend(frames)
        ys.extend([(r + 1) / 2] * len(frames))
        gs.extend([g] * len(frames))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, x=np.asarray(xs, dtype=float), y=ys, g=gs)
    tmp.replace(dest)


def fit_value(jobs):
    from mb_midgame_plan import value as midgame_value

    blocks = range(VALUE_GAMES // VALUE_BLOCK)
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(value_block, blocks))
    parts = [np.load(RUN / "value" / f"{b:03}.npz") for b in blocks]
    x, y, g = (np.concatenate([p[k] for p in parts]) for k in ("x", "y", "g"))
    assert len(set(g.tolist())) == VALUE_GAMES and x.shape[1] == 23
    w = 1 / np.bincount(g)[g]
    test = g % 5 == 0

    def brier(b):
        pred = 1 / (1 + np.exp(-np.clip(x[test] @ b, -25, 25)))
        return float(np.average((pred - y[test]) ** 2, weights=w[test]))

    new = brier(regress(x[~test], y[~test], w[~test]))
    old = {s: brier(midgame_value(s)) for s in SEEDS}
    row = dict(games=VALUE_GAMES, positions=len(y), refit_brier=new)
    row |= {f"midgame_seed{s}_brier": v for s, v in old.items()}
    row["refit_not_worse"] = new <= min(old.values())
    atomic_rows(OUT / "value-fit.csv", [row])
    np.save(RUN / "value.npy", regress(x, y, w))
    print(row, flush=True)
    if not row["refit_not_worse"]:
        raise SystemExit("Refit value is worse than the midgame value on held-out games: ask Carol")


# ---------------------------------------------------------------- reports


def decisions(folder, arm, seed, cell):
    path = shard(folder, arm, seed, *cell[:3])
    return json.loads(gzip.decompress(path.with_name(path.stem + ".decisions.json.gz").read_bytes()))


def behavior(records):
    n = len(records)
    done = [r for r in records if r["searched"]]
    mean = lambda k: float(np.mean([r[k] for r in done])) if done else ""  # noqa: E731
    return dict(
        bot_decisions=n,
        searched_share=len(done) / n if n else "",
        seconds_per_search=mean("seconds"),
        mean_entropy=mean("entropy"),
        mean_top_prob=mean("top"),
        mixed_share=mean("mixed"),
        mean_columns=mean("columns"),
        chose_style_lead=(
            float(np.mean([r["chosen"] < 1 + r["style_rows"] and r["chosen"] > 0 for r in done]))
            if done
            else ""
        ),
    )


def load(folder, arm, cells, games):
    rows, recs, x = [], [], {}
    for p in SEEDS:
        for c in cells:
            with shard(folder, arm, p, *c[:3]).open() as h:
                part = list(csv.DictReader(h))
            assert len(part) == games, (arm, p, c[:3])
            rows.extend(part)
            if arm != "bc":
                recs.extend(decisions(folder, arm, p, c))
            for k, r in enumerate(part):
                x[(p, *c[:3], k)] = r["reward"] == "1"
    return rows, recs, x


def write_games(name, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (OUT / f"{name}-games.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))


def train_report(arms):
    cells = list(train_cells())
    data, out, every = {}, [], []
    for arm in arms:
        rows, recs, x = load("train", arm, cells, TRAIN_GAMES)
        every.extend(rows)
        keys = sorted(x)
        data[arm] = (keys, np.array([x[k] for k in keys], dtype=float))
        out.append(dict(opponent=arm, games=len(keys), planner_win_pct=100 * data[arm][1].mean())
                   | (behavior(recs) if recs else {}))
    ref = data.get("mirror-bc")
    if ref:
        cell_of = np.array([k[1:3] for k in ref[0]])
        uniq, idx = np.unique(cell_of, axis=0, return_inverse=True)
        idx = idx.reshape(-1)
        rng = np.random.default_rng(988)
        for row in out:
            keys, v = data[row["opponent"]]
            assert keys == ref[0]
            diff = v - ref[1]
            # Paired bootstrap over training cells (both directions, all seeds, kept together).
            per_cell = np.array([diff[idx == u].mean() for u in range(len(uniq))])
            boots = [per_cell[rng.integers(len(uniq), size=len(uniq))].mean()
                     for _ in range(2000)]
            row |= dict(change_vs_mirror=100 * diff.mean(),
                        change_low=100 * np.percentile(boots, 2.5),
                        change_high=100 * np.percentile(boots, 97.5))
    for row in out:
        print(row, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = [{k: r.get(k, "") for k in dict.fromkeys(k for r in out for k in r)} for r in out]
    atomic_rows(OUT / "train.csv", out)
    write_games("train", every)
    rate = {r["opponent"]: r["planner_win_pct"] for r in out}
    if set(DEEP) <= rate.keys():
        # Carol (Dec 5): the pick is between the deep table bots, same rule as planned.
        simple, styles = DEEP
        pick = styles if rate[styles] < rate[simple] - TIE else simple
        (OUT / "train-pick.json").write_text(
            json.dumps(dict(pick=pick, rule=f"lower planner win rate; {simple} unless "
                            f"{styles} is more than {TIE} point lower", rates=rate),
                       indent=1)
        )
        print("picked", pick, flush=True)


def report(arms):
    confirm.frozen()
    s = confirm.spec()
    a, b = s["confirmation_a"], s["confirmation_b"]
    cells = list(eval_cells())
    data, out, every = {}, [], []
    for arm in arms:
        rows, recs, flat = load("reserved", arm, cells, EVAL_GAMES)
        every.extend(rows)
        x = np.full((len(SEEDS), len(a), len(b), 2, EVAL_GAMES), np.nan)
        for (p, i, j, d, k), won in flat.items():
            x[SEEDS.index(p), i, j, d, k] = won
        assert np.isfinite(x).all()
        data[arm] = x
        lo, hi = interval(x.mean(3))
        row = dict(opponent=arm, planner_wins=int(x.sum()), games=x.size,
                   planner_win_pct=100 * x.mean(), low=lo, high=hi)
        for ref in ("mirror-bc", "bc"):
            if ref in data and arm != ref:
                dlo, dhi = interval((x - data[ref]).mean(3))
                row |= {f"change_vs_{ref}": 100 * (x - data[ref]).mean(),
                        f"change_vs_{ref}_low": dlo, f"change_vs_{ref}_high": dhi}
        out.append(row | (behavior(recs) if recs else {}))
        print(out[-1], flush=True)
    out = [{k: r.get(k, "") for k in dict.fromkeys(k for r in out for k in r)} for r in out]
    atomic_rows(OUT / "reserved.csv", out)
    write_games("reserved", every)


# ---------------------------------------------------------------- check


BLOCKED = [
    (ei, "policy"), (ei, "leaf_value"), (ei, "fitted"), (ei, "plan"),
    (search_mod, "fitted"), (search_mod, "pilot"), (search_mod, "act"),
]


@contextlib.contextmanager
def planner_blocked():
    """Make every planner checkpoint, prior and value loader raise while the bot plays."""
    import mb_mechanics_es
    import mb_midgame_plan
    import mb_residual_preview

    targets = [*BLOCKED, (mb_mechanics_es, "fitted"), (mb_residual_preview, "pilot"),
               (mb_midgame_plan, "value")]
    saved = [(m, n, getattr(m, n)) for m, n in targets]

    def guard(name):
        def blocked(*_, **__):
            raise AssertionError(f"the table bot touched the planner's {name}")
        return blocked

    load = torch.load

    def guarded_load(f, *args, **kwargs):
        name = str(f)
        if "/moe-" in name or "expert-iteration/round-" in name:
            raise AssertionError(f"the table bot loaded a planner checkpoint: {name}")
        return load(f, *args, **kwargs)

    for m, n, _ in saved:
        setattr(m, n, guard(n))
    torch.load = guarded_load
    try:
        yield
    finally:
        torch.load = load
        for m, n, f in saved:
            setattr(m, n, f)


@torch.no_grad()
def check():
    s = confirm.spec()
    own, foe = s["own_train"][0], s["foe_train"][0]
    model = bc_model()
    print("training rosters only:", Path(own).stem, "vs", Path(foe).stem, flush=True)
    for n, arm in enumerate(ARMS[1:]):
        match = Match()
        DECISIONS.clear()
        with planner_blocked():
            installer(arm, 2, compare=(arm == "mirror-bc"))(match)
            match.reset(own, foe, TRAIN_BASE + 900_000 + n, "p1", preview="native")
            done = False
            while not done:
                pairs, logp = distribution(model, batch_obs(match.obs()))
                done, r = match.step(pairs[int(logp.argmax())].tolist())
        print(arm, "vs BC: reward", r, behavior(DECISIONS), flush=True)
        assert any(d["searched"] for d in DECISIONS), f"{arm} never searched"
    print("bot never touched planner checkpoints; table_search.cjs == frozen simulator", flush=True)
    rnd = confirm.frozen()["round"]
    cell = next(iter(train_cells()))
    timed = ei.plan
    clock = collections.Counter()

    def plan(*args, **kwargs):
        t = time.perf_counter()
        try:
            return timed(*args, **kwargs)
        finally:
            clock["planner_s"] += time.perf_counter() - t
            clock["planner_n"] += 1

    ei.plan = plan
    for arm in ARMS:
        clock.clear()
        ei.transfer_rival = installer(arm, 2)
        DECISIONS.clear()
        rows = ei.play_games(2, rnd, "planner", cell, 1, transfer=True)
        print(arm, "planner reward", rows[0]["reward"], "turns", rows[0]["turns"],
              f"planner {clock['planner_s'] / max(1, clock['planner_n']):.2f} s/move",
              behavior(DECISIONS) if DECISIONS else "", flush=True)
    ei.plan = timed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=("check", "value", "train-score", "train-report", "score",
                                     "report"))
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--limit", type=int, help="smoke test: only the first N cells")
    a = p.parse_args()
    ei.verify()
    ei.assert_disjoint(confirm.spec()["own_train"] + confirm.spec()["foe_train"],
                       ei.reserved_rosters())
    if a.stage == "check":
        check()
    elif a.stage == "value":
        fit_value(a.jobs)
    elif a.stage == "train-score":
        play(a.arms or ARMS, "train", train_cells(), TRAIN_GAMES, a.jobs, a.limit)
    elif a.stage == "train-report":
        train_report(a.arms or ARMS)
    else:
        if a.arms is None:
            pick = json.loads((OUT / "train-pick.json").read_text())["pick"]
            a.arms = ["bc", "mirror-bc", pick]
        if a.stage == "score":
            play(a.arms, "reserved", eval_cells(), EVAL_GAMES, a.jobs, a.limit)
        else:
            report(a.arms)


if __name__ == "__main__":
    main()
