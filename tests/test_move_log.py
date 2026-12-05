import pytest

from pokemon_rl import move_log

# A short hand-written public log in Showdown protocol (the planner is p2 here).
LOG = [
    "|j|☆Learner",
    "|t:|1733300000",
    "|switch|p1a: Incineroar|Incineroar, L50, M|100/100",
    "|switch|p2a: Garchomp|Garchomp, L50, F|100/100",
    "|-ability|p1a: Incineroar|Intimidate|boost",
    "|-unboost|p2a: Garchomp|atk|1",
    "|turn|1",
    "|move|p2a: Garchomp|Protect|p2a: Garchomp",
    "|-singleturn|p2a: Garchomp|Protect",
    "|move|p1a: Incineroar|Fake Out|p2a: Garchomp",
    "|-activate|p2a: Garchomp|move: Protect",
    "|-sidestart|p2: Opponent|move: Tailwind",
    "|-fieldstart|move: Trick Room|[of] p1a: Incineroar",
    "|-weather|SunnyDay|[from] ability: Drought|[of] p2b: Charizard",
    "|turn|2",
    "|move|p2a: Garchomp|Earthquake|p1a: Incineroar|[spread] p1a,p2b",
    "|-damage|p1a: Incineroar|0 fnt",
    "|faint|p1a: Incineroar",
    "|switch|p1a: Amoonguss|Amoonguss, L50, M|100/100",
    "|win|Opponent",
]


def record(side="p2"):
    return dict(sim=7, side=side, own="MB1", foe="MB2", reward=1, turns=2,
                planner_side=side, log=move_log.compact(LOG))  # fmt: skip


def test_compact_drops_bookkeeping_lines():
    kept = move_log.compact(LOG)
    assert not any(line.startswith(("|j|", "|t:|")) for line in kept)
    assert len(kept) == len(LOG) - 2


def test_events_label_sides_and_targets():
    rows = move_log.events(record("p2"))
    fake = next(r for r in rows if r["name"] == "Fake Out")
    assert (fake["turn"], fake["side"], fake["slot"], fake["pokemon"]) == (
        1, "opponent", "a", "Incineroar"
    )  # fmt: skip
    assert (fake["target_side"], fake["target"]) == ("planner", "Garchomp")
    block = next(r for r in rows if r["kind"] == "activate")
    assert (block["side"], block["name"]) == ("planner", "Protect")
    tail = next(r for r in rows if r["kind"] == "sidestart")
    assert (tail["side"], tail["slot"], tail["name"]) == ("planner", "", "Tailwind")
    room = next(r for r in rows if r["kind"] == "fieldstart")
    assert (room["name"], room["side"], room["pokemon"]) == ("Trick Room", "opponent", "Incineroar")
    sun = next(r for r in rows if r["kind"] == "weather")
    assert (sun["name"], sun["side"], sun["pokemon"]) == ("SunnyDay", "planner", "Charizard")
    intim = next(r for r in rows if r["kind"] == "ability")
    assert (intim["turn"], intim["side"], intim["name"]) == (0, "opponent", "Intimidate")
    faint = next(r for r in rows if r["kind"] == "faint")
    assert (faint["turn"], faint["side"], faint["hp"]) == (2, "opponent", "0 fnt")
    switch = [r for r in rows if r["kind"] == "switch"][-1]
    assert (switch["turn"], switch["name"], switch["hp"]) == (2, "Amoonguss", "100/100")
    # Swapping the planner's seat swaps every label.
    flipped = move_log.events(record("p1"))
    assert next(r for r in flipped if r["name"] == "Fake Out")["side"] == "planner"


def test_save_and_load_round_trip(tmp_path):
    shard = tmp_path / "s2-0-1-0.csv"
    path = move_log.sidecar(shard)
    assert path.name == "s2-0-1-0.moves.jsonl.gz"
    rows = [dict(sim=7, side="p2", reward=1, opponent="guard"),
            dict(sim=8, side="p1", reward=-1, opponent="guard")]  # fmt: skip
    logs = [(7, "p2", move_log.compact(LOG)), (8, "p1", [])]
    move_log.save(path, rows, logs)
    loaded = list(move_log.load([path]))
    assert [r["sim"] for r in loaded] == [7, 8]
    assert loaded[0]["planner_side"] == "p2" and loaded[0]["opponent"] == "guard"
    assert loaded[0]["log"] == move_log.compact(LOG)


def test_save_refuses_mismatched_logs(tmp_path):
    rows = [dict(sim=7, side="p2", reward=1)]
    with pytest.raises(AssertionError):
        move_log.save(tmp_path / "x.moves.jsonl.gz", rows, [(8, "p2", [])])
    with pytest.raises(AssertionError):
        move_log.save(tmp_path / "x.moves.jsonl.gz", rows, [])


def test_capture_records_finished_games_and_restores_module():
    class FakeBattle:
        log = ["|j|x", "|turn|1", "|move|p1a: A|Tackle|p2a: B"]

    class FakeMatch:
        def __init__(self):
            self.battle = FakeBattle()

        def reset(self, seed, side):
            self.seed, self.side, self.turns = seed, side, 0

        def step(self, action):
            self.turns += 1
            return self.turns == 2, 1

    class Module:
        Match = FakeMatch

    with move_log.capture(Module) as logs:
        match = Module.Match()
        for sim, side in ((5, "p1"), (6, "p2")):
            match.reset(sim, side)
            while not match.step(None)[0]:
                pass
    assert Module.Match is FakeMatch
    assert logs == [
        (s, side, ["|turn|1", "|move|p1a: A|Tackle|p2a: B"]) for s, side in ((5, "p1"), (6, "p2"))
    ]
