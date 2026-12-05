"""Turn-by-turn move logs for evaluation games.

The simulator already keeps every game's public battle log (`LocalBattle.log`, the
Showdown protocol the spectator sees: moves, switches, damage as %, abilities, Protect
blocks, Tailwind / Trick Room start and end, faints). Before this module it was discarded
when the next game started. Here it is saved next to each results shard, one JSON line per
game, carrying the same keys as the game's row in the results CSV so the two can be joined.

`events` turns a saved log into plain rows (one per action or effect) with each side labelled
"planner" or "opponent", which is what an analysis needs. Saving never changes how a game is
played; it only copies a list that already exists.
"""

import contextlib
import gzip
import json
from pathlib import Path

# Protocol lines worth keeping. Everything else (chat, timestamps, team preview, request
# bookkeeping) is dropped to keep files small.
KEEP = {
    "turn", "move", "switch", "drag", "faint", "cant", "win", "tie", "detailschange",
    "-damage", "-heal", "-ability", "-activate", "-singleturn", "-singlemove",
    "-sidestart", "-sideend", "-fieldstart", "-fieldend", "-weather", "-terrain",
    "-boost", "-unboost", "-clearallboost", "-status", "-curestatus", "-fail", "-miss",
    "-immune", "-crit", "-supereffective", "-resisted", "-mega", "-item", "-enditem",
    "-start", "-end", "-prepare",
}  # fmt: skip


def compact(lines):
    """Keep only the protocol lines that describe what happened in the battle."""
    out = []
    for line in lines:
        parts = line.split("|")
        if len(parts) > 1 and parts[1] in KEEP:
            out.append(line)
    return out


def logged(match_cls, sink):
    """Subclass of a Match class that appends (seed, side, compact log) to `sink` per game."""

    class Logged(match_cls):
        def step(self, action):
            done, reward = super().step(action)
            if done:
                sink.append((self.seed, self.side, compact(self.battle.log)))
            return done, reward

    return Logged


@contextlib.contextmanager
def capture(module):
    """Record move logs of every game `module` plays inside the block, without editing it.

    The planner's own code is frozen (its file hashes are checked before scoring), so the
    hook swaps `module.Match` for a logging subclass and restores it afterwards:

        with move_log.capture(ei) as logs:
            rows = ei.play_games(...)
        move_log.save(move_log.sidecar(dest), rows, logs)
    """
    original, logs = module.Match, []
    module.Match = logged(original, logs)
    try:
        yield logs
    finally:
        module.Match = original


def save(path, rows, logs):
    """Write one JSON line per game to `path` (gzip). `logs[k]` belongs to `rows[k]`.

    Each log entry is (sim, side, lines) as recorded by the game loop, and must match the
    row's simulator seed and seat, so a stale or misordered log can never be saved.
    """
    assert len(rows) == len(logs), (len(rows), len(logs))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt") as handle:
        for row, (sim, side, lines) in zip(rows, logs, strict=True):
            assert (int(row["sim"]), row["side"]) == (int(sim), side), (row, sim, side)
            record = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            handle.write(json.dumps({**record, "planner_side": side, "log": lines}) + "\n")
    tmp.replace(path)


def sidecar(shard):
    """Move-log file that sits next to a results shard: s2-0-1-0.csv -> s2-0-1-0.moves.jsonl.gz"""
    shard = Path(shard)
    return shard.with_name(shard.stem + ".moves.jsonl.gz")


def load(paths):
    for p in paths:
        with gzip.open(p, "rt") as handle:
            for line in handle:
                yield json.loads(line)


def _who(token, planner):
    """'p1a: Incineroar' -> ('planner', 'a', 'Incineroar'); 'p2: Opponent' -> ('opponent', '', '')."""
    if len(token) < 2 or token[0] != "p" or token[1] not in "12":
        return "", "", ""
    side = "planner" if token[:2] == planner else "opponent"
    head, _, name = token.partition(": ")
    slot = head[2:3] if len(head) > 2 else ""
    return side, slot, name if slot else ""


def _clean(text):
    for prefix in ("move: ", "ability: ", "item: "):
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def events(record):
    """Plain event rows from one saved game.

    Each row: turn, kind (protocol tag without '-'), side / slot / pokemon of the Pokémon
    acting or affected, name (move, ability, condition, weather...), target_side /
    target_slot / target, hp (e.g. '61/100' after damage or on switch-in, '0 fnt' when it
    faints), note (bracketed tags such as '[miss]', '[from] ability: Intimidate').
    Field-wide effects (Trick Room, weather) have an empty side unless the log names a source.
    """
    planner = record["planner_side"]
    turn, rows = 0, []
    for line in record["log"]:
        parts = line.split("|")[1:]
        tag, args = parts[0], parts[1:]
        if tag == "turn":
            turn = int(args[0])
            continue
        notes = [a for a in args if a.startswith("[")]
        args = [a for a in args if not a.startswith("[")]
        row = dict(
            turn=turn, kind=tag.lstrip("-"), side="", slot="", pokemon="", name="",
            target_side="", target_slot="", target="", hp="", note=" ".join(notes),
        )  # fmt: skip
        first = args[0] if args else ""
        side, slot, mon = _who(first, planner)
        if side:
            row.update(side=side, slot=slot, pokemon=mon)
            rest = args[1:]
        else:
            rest = args
        if tag in ("fieldstart", "-fieldstart", "-fieldend", "-weather", "-terrain"):
            row["name"] = _clean(first)
            source = next((n for n in notes if n.startswith("[of] ")), "")
            if source:
                s, sl, m = _who(source[5:], planner)
                row.update(side=s, slot=sl, pokemon=m)
        elif tag in ("switch", "drag", "detailschange"):
            row["name"] = rest[0].split(",")[0] if rest else ""
            row["hp"] = rest[1] if len(rest) > 1 else ""
        elif tag in ("-damage", "-heal"):
            row["hp"] = rest[0] if rest else ""
        elif tag == "faint":
            row["hp"] = "0 fnt"
        elif tag in ("win", "tie"):
            row["name"] = first
        else:
            row["name"] = _clean(rest[0]) if rest else ""
            if tag == "move" and len(rest) > 1:
                ts, tsl, tm = _who(rest[1], planner)
                row.update(target_side=ts, target_slot=tsl, target=tm)
            elif len(rest) > 1:
                row["note"] = " ".join([*rest[1:], *notes]).strip()
        rows.append(row)
    return rows
