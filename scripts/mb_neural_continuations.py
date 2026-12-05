"""Paired full battles with the frozen round-2 actor and released BC inside search."""
import argparse
import atexit
import functools
import hashlib
import json
import logging
import multiprocessing
import os
import pickle
import re
import selectors
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.battle import DoubleBattle
from poke_env.environment import DoublesEnv
from poke_env.player import Player
from poke_env.teambuilder import Teambuilder

import mb_expert_iteration as ei
from mb_opponent_belief import estimated_stats, public_seed
from mb_opening_planner import text_choice
from pokemon_rl.battle import node_binary
from pokemon_rl.vgcbench import CACHE
from vgc_posttrain import Match, ROOT, batch_obs, players

NAME = "sketch5-mb-neural-continuations"
RUN = ROOT / "runs" / NAME
OUT = ROOT / "results" / NAME
PIN = "19991553cc2596e70abb3480cbbf57b8312e6b0a4f71ef8234444d99e2d40dd9"

def helper():
    src = (ROOT / "simulator/public_reply_search.cjs").read_bytes()
    assert hashlib.sha256(src).hexdigest() == PIN
    defs, separator, _ = src.partition(b"const input=readline.createInterface")
    assert separator
    output = RUN / "frozen_forecast_helpers.cjs"
    tmp = output.with_suffix(f".{os.getpid()}.tmp")
    assert defs.count(b"boosts:p.boosts,baseSpeed:") == 1
    defs = defs.replace(b"boosts:p.boosts,baseSpeed:", b"boosts:{...p.boosts},baseSpeed:")
    tmp.write_bytes(defs + b"module.exports={world,words,learnedReply,chooseModeledMove,snapshot,forecast};\n")
    tmp.replace(output)
    return output

def known_name(view, role, name):
    team = view.team if role == view.player_role else view.opponent_team
    if f"{role}: {name}" in team:
        return name
    matches = [key[4:] for key, mon in team.items() if key.startswith(role + ": ") and mon.identifies_as(name)]
    return matches[0] if len(matches) == 1 else name

def events(view, lines, *, public_root=False):
    for line in lines:
        p = line.split("|")
        if len(p) < 2 or p[1] in {"", "init", "title"}:
            continue
        if p[1] == "showteam" and public_root:
            for entry in Teambuilder.parse_packed_team("|".join(p[3:])):
                name = entry.nickname or entry.species
                mon = view.get_pokemon(f"{p[2]}: {name}", details=entry.species or name)
                mon._update_from_teambuilder(entry)
        elif p[1] not in Player.MESSAGES_TO_IGNORE and p[1] != "showteam":
            for i, field in enumerate(p[2:], start=2):
                ident = re.fullmatch(r"(\[of\] )?(p[12])([ab]?): (.+)", field)
                if ident:
                    prefix, role, slot, label = ident.groups()
                    p[i] = f"{prefix or ''}{role}{slot}: {known_name(view,role,label)}"
            view.parse_message(p)

def public_peer(log, role):
    name = {"p1": "Learner", "p2": "Opponent"}[role]
    view = DoubleBattle("battle-model", name, logging.getLogger("forecast"), gen=9)
    view._player_role = role
    events(view, log, public_root=True)
    assert view.player_role == role and len(view.team) == len(view.opponent_team) == 6
    # Use the same canonical ordering as the fixed root reply model.
    for attr in ("_team", "_opponent_team"):
        setattr(view, attr, dict(sorted(getattr(view, attr).items(), key=lambda x: x[1].name.lower())))
    return view

def remap(lines, req, flip):
    if not flip:
        return lines, req
    def swap(text):
        return re.sub(r"\bp([12])(?=[ab]?(?:\b|:))", lambda m: "p" + ("2" if m[1] == "1" else "1"), text)
    return [swap(line) for line in lines], json.loads(swap(json.dumps(req))) if req else None

def parse_frame(view, frame, flip):
    lines, req = remap(frame["events"], frame["request"], flip)
    events(view, lines)
    slots = {}
    if req:
        # The incumbent models empty active slots as fainted Magikarp. Restore the
        # public identity of the fainted Pokémon before giving the model its request.
        for i, mon in enumerate(req["side"]["pokemon"]):
            role, label = mon["ident"].split(": ", 1)
            canonical = known_name(view, role, label)
            mon["ident"] = f"{role}: {canonical}"
            slots[canonical] = i+1
            if mon["ident"] in view.team:
                continue
            if not (mon["condition"] == "0 fnt" and mon["ident"].endswith(": Magikarp")):
                raise ValueError(f"Unmapped simulated identity {mon['ident']!r} ({mon['details']}, {mon['condition']}) in {list(view.team)}")
            slot = view.player_role + "ab"[i]
            fainted = view._active_pokemon.get(slot)
            if fainted is None or not fainted.fainted:
                fainted = next(p for name, p in view.team.items() if p.fainted and
                               name not in {m["ident"] for m in req["side"]["pokemon"]})
            ident = f"{view.player_role}: {fainted.name}"
            mon.update(ident=ident, details=fainted._last_details, moves=list(fainted.moves))
        view.parse_request(req)
    assert len(view.team) == len(view.opponent_team) == 6
    return slots

class Continuations:
    def __init__(self):
        self.proc = subprocess.Popen(
            [node_binary(), str(ROOT / "simulator/neural_continuations.cjs"), str(CACHE / "showdown"), str(helper())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.proc.stdout, selectors.EVENT_READ)
        atexit.register(self.close)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()
        self.selector.close()

    def call(self, data):
        self.proc.stdin.write(json.dumps(data) + "\n")
        self.proc.stdin.flush()
        if not self.selector.select(90):
            raise TimeoutError("Learned-continuation simulator timed out")
        response = json.loads(self.proc.stdout.readline())
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def forecast(self, pos, orders, beliefs, depth):
        assert depth == 3 and len(beliefs) == 8
        key = hashlib.sha256(json.dumps(pos, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        packet = dict(position=pos, orders=orders, beliefs=beliefs, key=key, samples=len(beliefs), depth=depth)
        if self.mode == "heuristic":
            return self.call(dict(packet, heuristic=True))["worlds"]
        if self.audit:
            incumbent = BASELINE().forecast(pos, orders, beliefs, 1)
        result = self.call(packet)
        self_view = pickle.dumps(self.match.view)
        peer = public_peer(self.match.battle.log, self.match.foe)
        peer_views = []
        for belief in beliefs:
            for mon in peer.team.values():
                label = mon.name if mon.name in belief["spreads"] else next(name for name in belief["spreads"] if mon.identifies_as(name))
                mon.stats = estimated_stats(mon, belief["spreads"][label])
                mon._selected_in_teampreview = mon.revealed or label in belief["bench"]
            peer_views.append(pickle.dumps(peer))
        views = {}
        turn_cache = {}
        while "requests" in result:
            actions = {}
            for r in result["requests"]:
                commands = {}
                for side, frame in r["frames"].items():
                    index = (r["id"], side)
                    if index not in views:
                        views[index] = pickle.loads(self_view if side == "p1" else peer_views[r["world"]])
                    view = views[index]
                    slots = parse_frame(view, frame, self.match.side == "p2")
                    if not slots:
                        continue
                    sample = public_seed(f'{key}:{r["world"]}:{r["step"]}:{r["phase"]}') % (2**63)
                    actor = players()[0]
                    obs = actor.embed_battle(view, fake_rating=2000)
                    mask = np.asarray(DoublesEnv.get_action_mask(view), dtype=np.int8)
                    obskey = (side, obs.tobytes(), mask.tobytes(), sample if side == "p2" else 0,
                              tuple(tuple(m.id for m in ms) for ms in view.available_moves),
                              tuple(tuple(m.name for m in ms) for ms in view.available_switches))
                    command = turn_cache.get(obskey)
                    if command is None:
                        tensors = batch_obs(dict(observation=obs, action_mask=mask))
                        if side == "p1":
                            pairs, scores = ei.prior_scores(self.model, tensors, view, self.seed)
                            command = text_choice(view, pairs[int(scores.argmax())].tolist())
                        else:
                            with torch.random.fork_rng(devices=[]):
                                torch.manual_seed(sample)
                                action = actor.policy.forward(tensors, deterministic=False)[0][0].numpy()
                            command = text_choice(view, action)
                        command = command.removeprefix("/choose ")
                        turn_cache[obskey] = command
                    # Bind each switch to the simulated private request's own roster position.
                    parts = [p.strip() for p in command.split(",")]
                    commands[side] = ",".join(f"switch {slots[p[7:]]}" if p.startswith("switch ") else p for p in parts)
                    self.counts[side] += 1
                actions[r["id"]] = commands
            result = self.call({"actions": actions})
        worlds = result["worlds"]
        if self.audit:
            old = incumbent
            new = [[t[0] for t in w] for w in worlds]
            if old != new:
                (RUN/f"audit-diff-{self.match.side}.json").write_text(json.dumps(dict(old=old,new=new,turn=pos["turn"])))
                raise ValueError(f"First-ply mismatch on turn {pos['turn']}, {len(old)} vs {len(new)} worlds")
            self.audited += 1
        return worlds

@functools.lru_cache(maxsize=1)
def worker():
    return Continuations()

BASELINE = ei.engine

class OpeningAudit:
    def __init__(self, engine):
        self.engine = engine
        self.opening = None

    def forecast(self, pos, orders, beliefs, depth):
        worlds = self.engine.forecast(pos, orders, beliefs, depth)
        if self.opening is None:
            def digest(packet):
                return hashlib.sha256(json.dumps(packet, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            self.opening = dict(inputs=digest([pos, orders, beliefs, depth]),
                                first_ply=digest([[trace[0] for trace in w] for w in worlds]))
        return worlds

@torch.no_grad()
def game(task):
    mode, seed, i, d, a, b, smoke = task
    path = RUN / ("smoke" if smoke else "games") / f"{seed}-{i}-{d}-{mode}.json"
    if path.exists():
        return
    own, foe = (a,b) if d == 0 else (b,a)
    sim = 1_034_000_000 + (seed-2)*100_000 + i*100 + d
    side = ("p1","p2")[(seed+i+d)%2]
    _, prior = ei.public_info(own, foe, seed)
    model, beta = ei.policy(seed, 2), ei.leaf_value(seed, 2)
    match = Match()
    match.reset(own, foe, sim, side, preview="native")
    torch.manual_seed(sim+700_000_000)
    net = worker() if mode != "incumbent" else None
    if net:
        net.mode = mode
        net.match, net.model, net.seed = match, model, seed
        net.audit, net.audited, net.counts = smoke, 0, {"p1":0, "p2":0}
    times, searched, first, done = [], [], None, False
    forecaster = OpeningAudit(net or BASELINE())
    with patch.object(ei, "engine", lambda: forecaster):
        while not done:
            t = time.perf_counter()
            res = ei.plan(model, batch_obs(match.obs()), match.view, seed, prior, beta)
            times.append(time.perf_counter()-t)
            searched.append(res["worlds"])
            if first is None:
                first = res["action"]
            done, reward = match.step(res["action"])
    row = dict(mode=mode, seed=seed, pair=i, direction=d, side=side, sim=sim,
               own=Path(own).stem, foe=Path(foe).stem, lineup=match.lineup, opp_lineup=match.opponent.lineup,
               reward=reward, turns=match.battle.turn, seconds=times, worlds=searched, first=first,
               continuation_counts=net.counts if net else {}, audited=net.audited if net else 0,
               opening_audit=forecaster.opening)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(path)
    print(path.stem, reward, round(sum(times),2), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    spec = json.loads((OUT / "rosters.json").read_text())
    for path, digest in spec["sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    pairs = list(zip(spec["test_a"], spec["test_b"], strict=True))
    if args.smoke:
        # Development rosters only. Exercise both real seats before scoring fresh teams.
        old = json.loads((ROOT/"results/sketch5-mb-gap-ppo/rosters.json").read_text())
        pairs = [(old["test_a"][0], old["test_b"][0])]
    tasks = [(mode, s, i, d, a, b, args.smoke) for s in ([2] if args.smoke else ei.SEEDS)
             for i,(a,b) in enumerate(pairs) for d in (0,1) for mode in ("incumbent","heuristic","neural")]
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        failures = [name for name in pool.map(checked_game, tasks) if name]
    if failures:
        raise RuntimeError(f"Failed fixtures: {failures}")

def checked_game(task):
    try:
        game(task)
    except Exception:
        mode, seed, i, d, _, _, smoke = task
        name = f"{'smoke' if smoke else 'game'}-{seed}-{i}-{d}-{mode}"
        (RUN/f"{name}.error").write_text(traceback.format_exc())
        if mode != "incumbent":
            worker().close()
            worker.cache_clear()
        print(f"Failed {name}", flush=True)
        return name

if __name__ == "__main__":
    main()
