"""Score identical reply-search leaves with the original value fit and the PPO critic."""

import atexit
import functools
import hashlib
import json
import pickle
import re
import selectors
import subprocess

import mb_opponent_search as search
import numpy as np
import torch
from eval_mb_bc_planner import released
from mb_residual_preview import pilot
from poke_env.player import Player
from vgc_posttrain import ROOT, players

from pokemon_rl.battle import node_binary
from pokemon_rl.vgcbench import CACHE

IGNORED = {"", "init", "title"} | Player.MESSAGES_TO_IGNORE
ROLE = re.compile(r"\bp([12])(?=[ab]?:|\b)")
HORIZON = np.array(search.CONFIGS["reply-deep"][2])


class Observer(search.Forecaster):
    def __init__(self):
        self.process = subprocess.Popen(
            [node_binary(), str(ROOT / "simulator/critic_observer.cjs"), str(CACHE / "showdown")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        atexit.register(self.close)

    def forecasts(self, pos, orders, beliefs):
        key = hashlib.sha256(
            json.dumps(pos, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.process.stdin.write(
            json.dumps(
                dict(
                    position=pos,
                    orders=orders,
                    beliefs=beliefs,
                    samples=len(beliefs),
                    depth=3,
                    key=key,
                    partial=False,
                    operation="values",
                )
            )
            + "\n"
        )
        self.process.stdin.flush()
        if not self.selector.select(120):
            raise TimeoutError("Critic observation simulator did not reply")
        result = json.loads(self.process.stdout.readline())
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["worlds"], result["frames"]


@functools.lru_cache(maxsize=1)
def observer():
    return Observer()


def advance(view, events, req):
    for line in events:
        parts = line.split("|")
        if len(parts) > 1 and parts[1] not in IGNORED:
            view.parse_message(parts)
    if not req or "side" not in req:
        return
    # The frozen world builder represents a vacant active position by a fainted
    # Magikarp. Give the observer its own already-fainted roster member for that
    # request slot. Never append an invented seventh Pokémon to the six slots.
    mons = req["side"]["pokemon"]
    missing = [i for i, entry in enumerate(mons) if entry["ident"] not in view.team]
    if missing:
        claimed = {entry["ident"] for entry in mons}
        spares = [
            m
            for name, m in view.team.items()
            if name not in claimed and m.fainted and m.selected_in_teampreview
        ]
        for idx in missing:
            entry = mons[idx]
            if (
                "Magikarp" not in entry["ident"]
                or not entry["condition"].endswith("fnt")
                or not spares
            ):
                raise ValueError(f"Unexpected hypothetical request member: {entry['ident']}")
            former = view._active_pokemon.get(f"{view.player_role}{'ab'[idx]}") if idx < 2 else None
            mon = former if former in spares else spares[0]
            spares.remove(mon)
            mons[idx] = {**mon._last_request, "condition": "0 fnt", "active": entry["active"]}
    view.parse_request(req)
    if len(view.team) != 6 or len(view.opponent_team) != 6:
        raise ValueError("Leaf replay changed the number of roster slots")


class LeafEncoder:
    def __init__(self):
        self.player = players()[0]
        self.tokens = {}

    def encode(self, view):
        glob = self.player.embed_global(view)
        blocks = []
        for opp, mons, active in (
            (False, view.team, view.active_pokemon),
            (True, view.opponent_team, view.opponent_active_pokemon),
        ):
            side = self.player.embed_side(view, 0 if opp else 2000, opp=opp)
            for i, m in enumerate(mons.values()):
                a, b = (p is not None and p.name == m.name for p in active)
                key = (i, opp, a, b, pickle.dumps(m, protocol=5))
                if key not in self.tokens:
                    self.tokens[key] = self.player.embed_pokemon(m, i, opp, a, b)
                blocks.append(np.concatenate((glob, side, self.tokens[key])))
        return np.concatenate(blocks, dtype=np.float32)


@torch.inference_mode()
def neural_values(model, observations):
    base = model.base
    x = torch.from_numpy(np.stack(observations))
    # predict_values preprocesses the observation, then calls the independent
    # vf extractor, critic MLP and scalar head. Our input is already float32.
    latent = base.vf_features_extractor({"observation": x})
    v = base.value_net(base.mlp_extractor.forward_critic(latent))
    return (v.flatten().double().numpy() + 1) / 2


def leaf_scores(worlds, frames, view, seed, audit):
    original = [
        [[leaf["state"] if isinstance(leaf, dict) else leaf for leaf in trace] for trace in world]
        for world in worlds
    ]
    small = search.backed_up_values(original, search.value(seed), 3) @ HORIZON
    needed = {
        leaf["frame"]
        for world in worlds
        for trace in world
        for leaf in trace
        if isinstance(leaf, dict)
    }
    # Only valid, matched worlds were returned. Additional interned events can
    # belong to a candidate that the frozen simulator discarded.
    parsed = {}

    def visit(index):
        if index and index not in parsed:
            text = frames[index - 1]
            if view.player_role == "p2":
                text = ROLE.sub(lambda m: "p2" if m[1] == "1" else "p1", text)
            parsed[index] = json.loads(text)
            visit(parsed[index][0])

    for index in needed:
        visit(index)
    encoder = LeafEncoder()
    root = pickle.dumps(view, protocol=5)
    forks = {0: root}
    observations, indices = [], []
    for index in sorted(parsed):
        parent, events, req = parsed[index]
        branch = pickle.loads(forks[parent])
        advance(branch, events, req)
        forks[index] = pickle.dumps(branch, protocol=5)
        if index in needed:
            obs = encoder.encode(branch)
            if audit:
                np.testing.assert_array_equal(
                    obs, encoder.player.embed_battle(branch, fake_rating=2000)
                )
            observations.append(obs)
            indices.append(index)
    values = {}
    if observations:
        predictions = neural_values(pilot(seed), observations)
        assert np.isfinite(predictions).all()
        values = dict(zip(indices, predictions, strict=True))
    new = np.array(
        [
            [
                [values[leaf["frame"]] if isinstance(leaf, dict) else leaf for leaf in trace]
                for trace in world
            ]
            for world in worlds
        ]
    )
    return original, small, new.mean(axis=0) @ HORIZON


@torch.inference_mode()
def choices(obs, view, seed, prior, *, audit=False):
    pairs, lp = search.distribution(released(), obs)
    logp = lp.numpy()
    phi = search.mechanics(view, pairs)
    scores = logp + phi @ search.fitted(seed)
    ranked = scores.argsort()[::-1].tolist()
    base = pairs[ranked[0]].tolist()
    if len(pairs) < 2 or any(view.force_switch):
        return base, base, 0
    pos = search.projection(view)
    if not search.valid(pos):
        return base, base, 0
    ids = list(dict.fromkeys([ranked[0], int(logp.argmax()), int(phi[:, 0].argmax()), *ranked]))[:4]
    actions = pairs.numpy()
    while len(ids) < min(8, len(ranked)):
        distance = (actions[:, None, :] != actions[ids][None, :, :]).sum(2).min(1)
        diverse = scores + 0.8 * distance
        diverse[ids] = -np.inf
        ids.append(int(diverse.argmax()))
    orders = [search.text_choice(view, actions[i].tolist()).removeprefix("/choose ") for i in ids]
    beliefs = search.public_beliefs(view, pos, prior, 8)
    worlds, frames = observer().forecasts(pos, orders, beliefs)
    if len(worlds) < 2:
        return base, base, len(worlds)
    old, small, critic = leaf_scores(worlds, frames, view, seed, audit)
    prior_score = 0.025 * (scores[ids] - scores[ids[0]])
    first, second = (
        actions[ids[int(np.argmax(v + prior_score))]].tolist() for v in (small, critic)
    )
    if audit:
        assert old == search.engine().forecast(pos, orders, beliefs, 3)
        assert (first, len(worlds)) == search.act(released(), obs, view, seed, prior, "reply-deep")
    return first, second, len(worlds)
