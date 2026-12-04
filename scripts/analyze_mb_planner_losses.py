"""Describe where the frozen expert-iteration round-2 planner loses on the 16 reserved rosters.

Reads only game logs that already exist (no simulator, no training) and writes tables,
figures and nothing else to results/sketch5-mb-expert-iteration/loss-analysis/.
Everything here is descriptive: the reserved rosters are a held-out test set, so nothing
in this script selects or tunes anything.

Run: .venv/bin/python scripts/analyze_mb_planner_losses.py
"""

import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "sketch5-mb-expert-iteration"
OUT = RES / "loss-analysis"
METHOD = "ei-planner-round-2"
RNG = np.random.default_rng(20261204)
BOOT = 2000

# (file, filter on the raw row, label, family). "learned" opponents are pooled below.
SOURCES = [
    (
        "confirmation/games.csv.gz",
        lambda r: r["split"] == "primary",
        "BC (confirmation)",
        "learned",
    ),
    (
        "confirmation/games.csv.gz",
        lambda r: r["split"] == "transfer",
        "Independent PPO (confirmation)",
        "learned",
    ),
    (
        "preview-panel/games.csv.gz",
        lambda r: r["opponent"] == "bc-preview-bc-native",
        "BC (native preview)",
        "learned",
    ),
    (
        "preview-panel/games.csv.gz",
        lambda r: r["opponent"] == "bc-preview-random",
        "BC (random preview)",
        "learned",
    ),
    (
        "preview-panel/games.csv.gz",
        lambda r: r["opponent"] == "bc-preview-listed",
        "BC (listed preview)",
        "learned",
    ),
    (
        "exploiter/reserved-games-planner-2.csv.gz",
        lambda r: r["opponent"] == "start",
        "Independent PPO (rerun A)",
        "learned",
    ),
    (
        "exploiter/reserved-games-planner-2.csv.gz",
        lambda r: r["opponent"] == "exploiter-planner-2",
        "Exploiter (trained vs planner)",
        "learned",
    ),
    (
        "exploiter/reserved-games-prior-2.csv.gz",
        lambda r: r["opponent"] == "exploiter-prior-2",
        "Exploiter (trained vs prior)",
        "learned",
    ),
    (
        "style-bots/reserved-final-games.csv.gz",
        lambda r: r["opponent"] == "start",
        "Independent PPO (rerun B)",
        "learned",
    ),
    (
        "style-bots/reserved-final-games.csv.gz",
        lambda r: r["opponent"] == "style-offense-2-final",
        "Style bot: offense",
        "learned",
    ),
    (
        "style-bots/reserved-final-games.csv.gz",
        lambda r: r["opponent"] == "style-preserve-2-final",
        "Style bot: preserve",
        "learned",
    ),
    (
        "style-bots/reserved-final-games.csv.gz",
        lambda r: r["opponent"] == "style-guard-2-final",
        "Style bot: guard",
        "learned",
    ),
    (
        "style-bots/reserved-final-games.csv.gz",
        lambda r: r["opponent"] == "style-tempo-2-final",
        "Style bot: tempo",
        "learned",
    ),
    (
        "broad-opponents/games.csv.gz",
        lambda r: r["opponent"] == "random",
        "Heuristic: random",
        "heuristic",
    ),
    (
        "broad-opponents/games.csv.gz",
        lambda r: r["opponent"] == "max-base-power",
        "Heuristic: max base power",
        "heuristic",
    ),
    (
        "broad-opponents/games.csv.gz",
        lambda r: r["opponent"] == "simple-heuristics",
        "Heuristic: simple heuristics",
        "heuristic",
    ),
]
# The "start" games in reserved-games-prior-2 are byte-identical to those in reserved-games-planner-2
# (same simulator seeds), so they are read once (rerun A). Rerun B uses a different seed base.

SETUP = {
    "Swords Dance",
    "Nasty Plot",
    "Dragon Dance",
    "Calm Mind",
    "Bulk Up",
    "Coil",
    "Quiver Dance",
    "Belly Drum",
    "Shell Smash",
    "Iron Defense",
    "Shift Gear",
    "Agility",
    "Rock Polish",
    "Victory Dance",
    "Tidy Up",
    "Curse",
    "Growth",
    "Work Up",
    "Howl",
    "Cosmic Power",
    "Geomancy",
    "Tail Glow",
    "Autotomize",
    "Hone Claws",
    "Stockpile",
    "Minimize",
    "Acid Armor",
    "Amnesia",
    "Cotton Guard",
    "Clangorous Soul",
    "No Retreat",
    "Fillet Away",
    "Bulk Up",
}
WEATHER_AB = {"Drizzle", "Drought", "Sand Stream", "Snow Warning", "Orichalcum Pulse", "Mega Sol"}
WEATHER_MV = {"Rain Dance", "Sunny Day", "Sandstorm", "Snowscape", "Chilly Reception", "Hail"}
TERRAIN_AB = {
    "Electric Surge",
    "Psychic Surge",
    "Grassy Surge",
    "Misty Surge",
    "Hadron Engine",
    "Seed Sower",
}
TERRAIN_MV = {"Electric Terrain", "Psychic Terrain", "Grassy Terrain", "Misty Terrain"}
NOT_MEGA = {"Eviolite", "White Herb"}

TRAITS = {
    "trick_room": lambda m: "Trick Room" in m["moves"],
    "tailwind": lambda m: "Tailwind" in m["moves"],
    "icy_wind_or_electroweb": lambda m: bool({"Icy Wind", "Electroweb"} & m["moves"]),
    "fake_out": lambda m: "Fake Out" in m["moves"],
    "setup_move": lambda m: bool(SETUP & m["moves"]),
    "weather_setter": lambda m: m["ability"] in WEATHER_AB or bool(WEATHER_MV & m["moves"]),
    "terrain_setter": lambda m: m["ability"] in TERRAIN_AB or bool(TERRAIN_MV & m["moves"]),
    "intimidate": lambda m: m["ability"] == "Intimidate",
    "redirection": lambda m: bool({"Follow Me", "Rage Powder"} & m["moves"]),
    "mega_stone": lambda m: m["item"].endswith("ite") and m["item"] not in NOT_MEGA,
    "last_respects": lambda m: "Last Respects" in m["moves"],
}
TRAIT_NAMES = {
    "trick_room": "Trick Room",
    "tailwind": "Tailwind",
    "icy_wind_or_electroweb": "Icy Wind / Electroweb",
    "fake_out": "Fake Out",
    "setup_move": "Setup move (Swords Dance etc.)",
    "weather_setter": "Weather setter",
    "terrain_setter": "Terrain setter",
    "intimidate": "Intimidate",
    "redirection": "Follow Me / Rage Powder",
    "mega_stone": "Mega Stone",
    "last_respects": "Last Respects",
}

INK, INK2, MUTED, GRID, BLUE, ORANGE = (
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#2a78d6",
    "#eb6834",
)


# ---------------------------------------------------------------- loading


def parse_team(text):
    mons = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        head = lines[0]
        name, _, item = head.partition(" @ ")
        name = re.sub(r"\s*\((M|F)\)\s*$", "", name.strip())
        m = re.match(r"^.*\(([^)]+)\)$", name)  # "Nickname (Species)"
        species = m.group(1) if m else name
        ability = next((x.split(":", 1)[1].strip() for x in lines if x.startswith("Ability:")), "")
        moves = {x[1:].strip() for x in lines if x.startswith("-")}
        mons.append({"species": species, "item": item.strip(), "ability": ability, "moves": moves})
    assert len(mons) == 6, (len(mons), text[:80])
    return mons


def load_teams():
    proto = json.loads((RES / "protocol.json").read_text())
    teams = {}
    for path in proto["confirmation_a"] + proto["confirmation_b"]:
        teams[Path(path).stem] = parse_team((ROOT / path).read_text())
    group = {Path(p).stem: "A" for p in proto["confirmation_a"]}
    group |= {Path(p).stem: "B" for p in proto["confirmation_b"]}
    order = [Path(p).stem for p in proto["confirmation_a"] + proto["confirmation_b"]]
    return teams, group, order


def load_games():
    games, cache = [], {}
    for rel, keep, label, family in SOURCES:
        if rel not in cache:
            with gzip.open(RES / rel, "rt") as f:
                cache[rel] = list(csv.DictReader(f))
        for r in cache[rel]:
            if r["method"] != METHOD or not keep(r):
                continue
            games.append(
                {
                    "opponent": label,
                    "family": family,
                    "own": r["own"],
                    "foe": r["foe"],
                    "side": r["side"],
                    "seed": int(r["training_seed"]),
                    "lineup": r["lineup"],
                    "opp_lineup": r["opp_lineup"],
                    "reward": int(float(r["reward"])),
                    "turns": int(float(r["turns"])),
                }
            )
    return games


# ---------------------------------------------------------------- stats helpers


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rate_row(games, **key):
    n = len(games)
    k = sum(g["reward"] == -1 for g in games)
    ties = sum(g["reward"] == 0 for g in games)
    lo, hi = wilson(k, n)
    return key | {
        "games": n,
        "losses": k,
        "ties": ties,
        "loss_rate": round(k / n, 4) if n else "",
        "wilson_lo": round(lo, 4),
        "wilson_hi": round(hi, 4),
    }


def lost(g):
    return g["reward"] == -1


def stratified_rd(games, exposed, stratum):
    """Cell-stratified risk difference in loss rate (exposed minus not), with a bootstrap over strata.

    Only strata holding both exposed and unexposed games count; weights n1*n0/(n1+n0)
    (Mantel-Haenszel). This compares games inside the same team matchup, so team strength
    cancels out; it is still descriptive (the exposure is a choice, not randomized)."""
    agg = defaultdict(lambda: [0, 0, 0, 0])  # n1, k1, n0, k0
    for g in games:
        a = agg[stratum(g)]
        if exposed(g):
            a[0] += 1
            a[1] += lost(g)
        else:
            a[2] += 1
            a[3] += lost(g)
    arr = np.array([v for v in agg.values() if v[0] and v[2]], dtype=float)
    if len(arr) == 0:
        return None
    n1, k1, n0, k0 = arr.T
    w = n1 * n0 / (n1 + n0)
    d = k1 / n1 - k0 / n0
    est = (w * d).sum() / w.sum()
    idx = RNG.integers(0, len(arr), size=(BOOT, len(arr)))
    bs = (w[idx] * d[idx]).sum(1) / w[idx].sum(1)
    return {
        "strata": len(arr),
        "exposed_games": int(n1.sum()),
        "exposed_losses": int(k1.sum()),
        "other_games": int(n0.sum()),
        "other_losses": int(k0.sum()),
        "exposed_loss_rate": round(k1.sum() / n1.sum(), 4),
        "other_loss_rate": round(k0.sum() / n0.sum(), 4),
        "within_cell_diff": round(est, 4),
        "boot_lo": round(np.percentile(bs, 2.5), 4),
        "boot_hi": round(np.percentile(bs, 97.5), 4),
    }


def write(name, rows):
    if not rows:
        return
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def picks(lineup, team):
    return [team[int(c) - 1] for c in lineup]


# ---------------------------------------------------------------- analyses


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    teams, group, order = load_teams()
    games = load_games()
    learned = [g for g in games if g["family"] == "learned"]
    opponents = list(dict.fromkeys(g["opponent"] for g in games))
    learned_opps = [o for o in opponents if not o.startswith("Heuristic")]
    by_opp = defaultdict(list)
    for g in games:
        by_opp[g["opponent"]].append(g)
    for o, gs in by_opp.items():
        assert len(gs) in (2048, 8192), (o, len(gs))
        assert {g["own"] for g in gs} == set(order) and {g["foe"] for g in gs} == set(order)

    # ---- teams and traits
    trait_rows = []
    for t in order:
        row = {"roster": t, "pool": group[t], "species": " / ".join(m["species"] for m in teams[t])}
        for tr, fn in TRAITS.items():
            holders = [m["species"] for m in teams[t] if fn(m)]
            row[tr] = " / ".join(holders)
        trait_rows.append(row)
    write("team_traits.csv", trait_rows)
    has = {t: {tr: any(fn(m) for m in teams[t]) for tr, fn in TRAITS.items()} for t in order}

    # ---- Q1: per opponent
    q1 = [rate_row(by_opp[o], opponent=o, family=by_opp[o][0]["family"]) for o in opponents]
    q1.append(rate_row(learned, opponent="All learned opponents (pooled)", family="learned"))
    write("loss_by_opponent.csv", q1)

    # per side and per pilot seed
    rows = []
    for o in opponents + ["All learned opponents (pooled)"]:
        gs = learned if o.startswith("All") else by_opp[o]
        for s in ("p1", "p2"):
            rows.append(
                rate_row([g for g in gs if g["side"] == s], opponent=o, split="side", value=s)
            )
        for sd in sorted({g["seed"] for g in gs}):
            rows.append(
                rate_row(
                    [g for g in gs if g["seed"] == sd], opponent=o, split="pilot_seed", value=sd
                )
            )
    write("loss_by_side_and_seed.csv", rows)

    # per cell (own team vs foe team), pooled over learned opponents and per opponent
    cell = defaultdict(list)
    for g in learned:
        cell[(g["own"], g["foe"])].append(g)
    cell_rows = []
    for (own, foe), gs in cell.items():
        r = rate_row(gs, own=own, foe=foe)
        per = {o: [g for g in gs if g["opponent"] == o] for o in learned_opps}
        r["opponents_with_loss_rate_ge_50pct"] = sum(
            np.mean([lost(g) for g in v]) >= 0.5 for v in per.values()
        )
        r["opponents_with_loss_rate_ge_25pct"] = sum(
            np.mean([lost(g) for g in v]) >= 0.25 for v in per.values()
        )
        for o, v in per.items():
            r[o] = round(np.mean([lost(g) for g in v]), 4)
        h = [
            g for g in by_opp["Heuristic: simple heuristics"] if g["own"] == own and g["foe"] == foe
        ]
        r["Heuristic: simple heuristics"] = round(np.mean([lost(g) for g in h]), 4)
        cell_rows.append(r)
    cell_rows.sort(key=lambda r: -r["losses"])
    total_losses = sum(r["losses"] for r in cell_rows)
    cum = 0
    for i, r in enumerate(cell_rows, 1):
        cum += r["losses"]
        r["rank"] = i
        r["cumulative_share_of_losses"] = round(cum / total_losses, 4)
    write("loss_by_matchup_cell.csv", cell_rows)

    # rosters as the planner's own team and as the opponent's team
    roster_rows = []
    for t in order:
        roster_rows.append(
            rate_row(
                [g for g in learned if g["own"] == t], roster=t, pool=group[t], role="planner_team"
            )
        )
        roster_rows.append(
            rate_row(
                [g for g in learned if g["foe"] == t], roster=t, pool=group[t], role="opponent_team"
            )
        )
    write("loss_by_roster.csv", roster_rows)

    # reliability: does a cell's loss rate replicate across independent pilot seeds and across opponents?
    keys = sorted(cell)

    def cell_rates(gs):
        acc = defaultdict(lambda: [0, 0])
        for g in gs:
            acc[(g["own"], g["foe"])][0] += 1
            acc[(g["own"], g["foe"])][1] += lost(g)
        return np.array([acc[k][1] / acc[k][0] if acc[k][0] else np.nan for k in keys])

    half_a = cell_rates([g for g in learned if g["seed"] in (2, 3)])
    half_b = cell_rates([g for g in learned if g["seed"] in (4, 5)])
    side1 = cell_rates([g for g in learned if g["side"] == "p1"])
    side2 = cell_rates([g for g in learned if g["side"] == "p2"])
    per_opp = {o: cell_rates(by_opp[o]) for o in learned_opps}
    loo = []
    for o in learned_opps:
        rest = cell_rates([g for g in learned if g["opponent"] != o])
        loo.append(
            {
                "opponent": o,
                "corr_with_other_learned_opponents": round(np.corrcoef(per_opp[o], rest)[0, 1], 3),
            }
        )
    simple = cell_rates(by_opp["Heuristic: simple heuristics"])
    pooled = cell_rates(learned)
    lookup = {k: i for i, k in enumerate(keys)}
    swapped = np.array([pooled[lookup[(f, o)]] for (o, f) in keys])
    rel = [
        {
            "comparison": "pilot seeds 2+3 vs 4+5 (pooled learned opponents)",
            "pearson_r_over_128_cells": round(np.corrcoef(half_a, half_b)[0, 1], 3),
        },
        {
            "comparison": "planner seat p1 vs p2 (pooled learned opponents)",
            "pearson_r_over_128_cells": round(np.corrcoef(side1, side2)[0, 1], 3),
        },
        {
            "comparison": "pooled learned vs heuristic simple-heuristics",
            "pearson_r_over_128_cells": round(np.corrcoef(pooled, simple)[0, 1], 3),
        },
        {
            "comparison": "loss with team X vs team Y  against  loss with team Y vs team X (swapped seats of the same pairing)",
            "pearson_r_over_128_cells": round(np.corrcoef(pooled, swapped)[0, 1], 3),
        },
        {
            "comparison": "median pairwise correlation between the 13 learned opponents",
            "pearson_r_over_128_cells": round(
                float(
                    np.median(
                        [
                            np.corrcoef(per_opp[a], per_opp[b])[0, 1]
                            for i, a in enumerate(learned_opps)
                            for b in learned_opps[i + 1 :]
                        ]
                    )
                ),
                3,
            ),
        },
    ]
    write(
        "cell_consistency.csv",
        rel
        + [
            {
                "comparison": f"{r['opponent']} vs all other learned opponents",
                "pearson_r_over_128_cells": r["corr_with_other_learned_opponents"],
            }
            for r in loo
        ],
    )

    # ---- Q2: team traits. Unit = roster (16), so the bootstrap resamples rosters, not games.
    per_roster = {
        (t, role): np.mean([lost(g) for g in learned if g[key] == t])
        for t in order
        for role, key in (("opponent_team", "foe"), ("planner_team", "own"))
    }
    trait_cmp = []
    for tr in TRAITS:
        for role, key in (("opponent_team", "foe"), ("planner_team", "own")):
            yes = [t for t in order if has[t][tr]]
            no = [t for t in order if not has[t][tr]]
            gy = [g for g in learned if has[g[key]][tr]]
            gn = [g for g in learned if not has[g[key]][tr]]
            row = {
                "trait": TRAIT_NAMES[tr],
                "team": role,
                "rosters_with": len(yes),
                "rosters_without": len(no),
                "games_with": len(gy),
                "loss_rate_with": round(np.mean([lost(g) for g in gy]), 4) if gy else "",
                "games_without": len(gn),
                "loss_rate_without": round(np.mean([lost(g) for g in gn]), 4) if gn else "",
            }
            if len(yes) >= 2 and len(no) >= 2:
                a = np.array([per_roster[(t, role)] for t in yes])
                b = np.array([per_roster[(t, role)] for t in no])
                bs = a[RNG.integers(0, len(a), (BOOT, len(a)))].mean(1) - b[
                    RNG.integers(0, len(b), (BOOT, len(b)))
                ].mean(1)
                row |= {
                    "roster_mean_diff": round(a.mean() - b.mean(), 4),
                    "roster_boot_lo": round(np.percentile(bs, 2.5), 4),
                    "roster_boot_hi": round(np.percentile(bs, 97.5), 4),
                }
            # within-cell: did the side actually bring a member with the trait?
            fn = TRAITS[tr]
            col, tk = ("opp_lineup", "foe") if role == "opponent_team" else ("lineup", "own")
            rd = stratified_rd(
                learned,
                lambda g: any(fn(m) for m in picks(g[col], teams[g[tk]])),
                lambda g: (g["own"], g["foe"], g["opponent"]),
            )
            if rd:
                row |= {"brought_" + k: v for k, v in rd.items()}
            trait_cmp.append(row)
    write("loss_by_team_trait.csv", trait_cmp)

    # ---- Q3: leads and picks, within the same matchup cell and opponent
    lead_rows = []
    for role, col, tk in (("opponent", "opp_lineup", "foe"), ("planner", "lineup", "own")):
        for t in order:
            for slot, mon in enumerate(teams[t], 1):
                s = str(slot)
                gs = [g for g in learned if g[tk] == t]
                for what, exp in (
                    ("lead", lambda g: s in g[col][:2]),
                    ("brought", lambda g: s in g[col]),
                ):
                    rd = stratified_rd(gs, exp, lambda g: (g["own"], g["foe"], g["opponent"]))
                    share = np.mean([exp(g) for g in gs])
                    share_l = np.mean([exp(g) for g in gs if lost(g)])
                    row = {
                        "side": role,
                        "roster": t,
                        "slot": slot,
                        "species": mon["species"],
                        "what": what,
                        "share_of_all_games": round(share, 4),
                        "share_of_lost_games": round(share_l, 4),
                    }
                    if rd:
                        row |= rd
                    lead_rows.append(row)
    write("loss_by_lead_and_pick.csv", lead_rows)

    # most common lead pairs in losses vs wins
    pair_rows = []
    for role, col, tk in (("opponent", "opp_lineup", "foe"), ("planner", "lineup", "own")):
        acc = defaultdict(lambda: [0, 0])
        for g in learned:
            key = (
                g[tk],
                " + ".join(sorted(teams[g[tk]][int(c) - 1]["species"] for c in g[col][:2])),
            )
            acc[key][0] += 1
            acc[key][1] += lost(g)
        for (t, pair), (n, k) in acc.items():
            lo, hi = wilson(k, n)
            pair_rows.append(
                {
                    "side": role,
                    "roster": t,
                    "lead_pair": pair,
                    "games": n,
                    "losses": k,
                    "loss_rate": round(k / n, 4),
                    "wilson_lo": round(lo, 4),
                    "wilson_hi": round(hi, 4),
                }
            )
    pair_rows.sort(key=lambda r: -r["losses"])
    write("loss_by_lead_pair.csv", pair_rows)

    # species on 3+ reserved rosters: pooled within-cell difference when a side brings / leads it
    count = defaultdict(int)
    for t in order:
        for m in teams[t]:
            count[m["species"]] += 1
    sp_rows = []
    for sp in sorted(s for s, c in count.items() if c >= 3):
        for role, col, tk in (("opponent", "opp_lineup", "foe"), ("planner", "lineup", "own")):
            gs = [g for g in learned if any(m["species"] == sp for m in teams[g[tk]])]
            for what, cut in (("brought", 4), ("lead", 2)):
                rd = stratified_rd(
                    gs,
                    lambda g: any(m["species"] == sp for m in picks(g[col][:cut], teams[g[tk]])),
                    lambda g: (g["own"], g["foe"], g["opponent"]),
                )
                if rd:
                    sp_rows.append(
                        {"species": sp, "rosters": count[sp], "side": role, "what": what} | rd
                    )
    write("loss_by_species_pooled.csv", sp_rows)

    # Basculegion close-up: per roster, per opponent, and game length when the opponent brings it
    def has_b(g):
        return any(m["species"] == "Basculegion" for m in picks(g["opp_lineup"], teams[g["foe"]]))

    def strat(g):
        return (g["own"], g["foe"], g["opponent"])

    bg = [g for g in learned if any(m["species"] == "Basculegion" for m in teams[g["foe"]])]
    b_rows = []
    for t in order:
        sub = [g for g in bg if g["foe"] == t]
        if sub and (rd := stratified_rd(sub, has_b, strat)):
            mon = next(m for m in teams[t] if m["species"] == "Basculegion")
            b_rows.append(
                {
                    "breakdown": "opponent roster",
                    "value": t,
                    "set": f"{mon['item']}; {mon['ability']}; {' / '.join(sorted(mon['moves']))}",
                }
                | rd
            )
    for o in learned_opps:
        sub = [g for g in bg if g["opponent"] == o]
        if rd := stratified_rd(sub, has_b, strat):
            b_rows.append({"breakdown": "opponent", "value": o} | rd)
    for flag, name in (
        (True, "opponent brought Basculegion"),
        (False, "opponent left Basculegion home"),
    ):
        lost_t = np.array([g["turns"] for g in bg if has_b(g) == flag and lost(g)])
        b_rows.append(
            {
                "breakdown": "median turns of planner losses",
                "value": name,
                "exposed_games": len(lost_t),
                "within_cell_diff": float(np.median(lost_t)),
            }
        )
    write("basculegion_closeup.csv", b_rows)

    # noise ceiling: the correlation two opponents would show if they had *identical* true cell loss
    # rates (the pooled ones) and only binomial noise from 16 games per cell
    sims = []
    p = np.clip(pooled, 0, 1)
    for _ in range(500):
        x, y = RNG.binomial(16, p) / 16, RNG.binomial(16, p) / 16
        sims.append(np.corrcoef(x, y)[0, 1])
    rel.append(
        {
            "comparison": "noise ceiling: two 2,048-game opponents with identical true cell rates",
            "pearson_r_over_128_cells": round(float(np.mean(sims)), 3),
        }
    )
    write(
        "cell_consistency.csv",
        rel
        + [
            {
                "comparison": f"{r['opponent']} vs all other learned opponents",
                "pearson_r_over_128_cells": r["corr_with_other_learned_opponents"],
            }
            for r in loo
        ],
    )

    # ---- Q4: game length
    len_rows = []
    for o in opponents + ["All learned opponents (pooled)"]:
        gs = learned if o.startswith("All") else by_opp[o]
        for res, name in ((1, "win"), (-1, "loss")):
            t = np.array([g["turns"] for g in gs if g["reward"] == res])
            if len(t) == 0:
                continue
            len_rows.append(
                {
                    "opponent": o,
                    "result": name,
                    "games": len(t),
                    "median_turns": float(np.median(t)),
                    "mean_turns": round(t.mean(), 2),
                    "p10": float(np.percentile(t, 10)),
                    "p90": float(np.percentile(t, 90)),
                    "share_le_5_turns": round((t <= 5).mean(), 4),
                    "share_ge_12_turns": round((t >= 12).mean(), 4),
                }
            )
    bins = [(1, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 10), (11, 14), (15, 999)]
    for lo_, hi_ in bins:
        gs = [g for g in learned if lo_ <= g["turns"] <= hi_]
        len_rows.append(
            rate_row(
                gs,
                opponent="All learned opponents (pooled)",
                result=f"loss rate for games of {lo_}-{hi_ if hi_ < 999 else '+'} turns",
            )
        )
    write("game_length.csv", len_rows)

    # ---- figures
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": "#c3c2b7",
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "font.family": "DejaVu Sans",
        }
    )

    # Fig 1: loss rate per opponent with Wilson intervals
    fig, ax = plt.subplots(figsize=(7.5, 5.6), layout="constrained")
    rows_ = [r for r in q1]
    ys = np.arange(len(rows_))[::-1]
    for y, r in zip(ys, rows_):
        c = (
            MUTED
            if r["family"] == "heuristic"
            else (INK if r["opponent"].startswith("All") else BLUE)
        )
        ax.plot(
            [r["wilson_lo"] * 100, r["wilson_hi"] * 100],
            [y, y],
            color=c,
            lw=2,
            solid_capstyle="round",
        )
        ax.plot(r["loss_rate"] * 100, y, "o", color=c, ms=7, mec="#fcfcfb", mew=1.5)
        ax.text(
            r["wilson_hi"] * 100 + 0.6,
            y,
            f"{r['loss_rate'] * 100:.1f}%  (n={r['games']:,})",
            va="center",
            fontsize=8.5,
            color=INK2,
        )
    ax.set_yticks(ys, [r["opponent"] for r in rows_])
    ax.set_xlabel("Planner loss rate on the 16 reserved rosters (%, 95% Wilson interval)")
    ax.set_xlim(0, 30)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(
        "How often the frozen planner loses, by opponent", loc="left", color=INK, fontsize=12
    )
    fig.savefig(OUT / "fig1_loss_by_opponent.png", dpi=200)
    plt.close(fig)

    # Fig 2: matchup heatmap (two 8x8 blocks), pooled learned opponents
    a_t = [t for t in order if group[t] == "A"]
    b_t = [t for t in order if group[t] == "B"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "seq", ["#fcfcfb", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"]
    )
    rate = {(r["own"], r["foe"]): r["loss_rate"] for r in cell_rows}
    for ax, rows_t, cols_t, title in (
        (axes[0], a_t, b_t, "Planner plays a pool-A team"),
        (axes[1], b_t, a_t, "Planner plays a pool-B team"),
    ):
        m = np.array([[rate[(o, f)] for f in cols_t] for o in rows_t]) * 100
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=60)
        for i in range(len(rows_t)):
            for j in range(len(cols_t)):
                ax.text(
                    j,
                    i,
                    f"{m[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#ffffff" if m[i, j] > 35 else INK,
                )
        ax.set_xticks(range(len(cols_t)), cols_t, rotation=45, ha="right")
        ax.set_yticks(range(len(rows_t)), rows_t)
        ax.set_xlabel("Opponent's team")
        ax.set_ylabel("Planner's team")
        ax.set_title(title, loc="left", color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(
        im,
        ax=axes,
        shrink=0.8,
        label="Planner loss rate (%), 13 learned opponents pooled, 304 games per cell",
    )
    fig.suptitle(
        "Losses pile up in a handful of team matchups", x=0.01, ha="left", color=INK, fontsize=13
    )
    fig.savefig(OUT / "fig2_loss_by_matchup.png", dpi=200)
    plt.close(fig)

    # Fig 3: game length of wins vs losses (pooled learned)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    edges = np.arange(1.5, 21.5, 1)
    for res, c, name in ((1, BLUE, "Planner wins"), (-1, ORANGE, "Planner losses")):
        t = np.clip([g["turns"] for g in learned if g["reward"] == res], 2, 20)
        h, _ = np.histogram(t, bins=edges)
        ax.plot(
            (edges[:-1] + edges[1:]) / 2,
            h / h.sum() * 100,
            "-o",
            color=c,
            lw=2,
            ms=4,
            label=f"{name} (n={len(t):,})",
        )
    ax.set_xticks(range(2, 21, 2), [str(x) for x in range(2, 20, 2)] + ["20+"])
    ax.set_xlabel("Game length in turns")
    ax.set_ylabel("Share of games (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title(
        "Losses are not quick sweeps: they tend to run longer than wins",
        loc="left",
        color=INK,
        fontsize=12,
    )
    fig.savefig(OUT / "fig3_game_length.png", dpi=200)
    plt.close(fig)
    print(
        f"wrote {OUT.relative_to(ROOT)} ({len(games):,} games, {len(learned):,} vs learned opponents)"
    )


if __name__ == "__main__":
    main()
