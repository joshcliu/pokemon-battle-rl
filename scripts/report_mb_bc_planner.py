"""Compare the two frozen planners on the matched 8,192-game tournament schedule."""

import csv
import gzip
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from report_mb_policy_iteration import interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sketch5-mb-bc-planner"
ORIGINAL = ROOT / "results/sketch5-mb-opponent-search"
RUN = ROOT / "runs/sketch5-mb-bc-planner/scores"
KEY = ("training_seed", "i", "j", "direction", "k")


def key(r):
    return tuple(int(r[k]) for k in KEY)


def write_csv(path, data):
    with io.StringIO(newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        content = f.getvalue().encode()
    if path.suffix == ".gz":
        content = gzip.compress(content, mtime=0)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def report():
    protocol = json.loads((OUT / "protocol.json").read_text())
    spec = json.loads((ORIGINAL / "protocol.json").read_text())
    archive = ORIGINAL / "confirmation/games.csv.gz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() in protocol["comparator"]
    with gzip.open(archive, "rt") as f:
        ppo = {
            key(r): r
            for r in csv.DictReader(f)
            if r["split"] == "primary" and r["method"] == "reply-deep"
        }
    bc = {}
    paths = sorted(RUN.glob("*.csv"))
    if len(paths) != 512:
        raise RuntimeError(f"Only {len(paths)} of 512 matched score batches available")
    for path in paths:
        with path.open() as f:
            batch = list(csv.DictReader(f))
        assert len(batch) == 16
        for row in batch:
            k = key(row)
            assert k not in bc
            bc[k] = row
    assert len(ppo) == len(bc) == 8192 and ppo.keys() == bc.keys()
    joined, rosters, outcomes = [], {}, Counter()
    rates = np.full((2, 4, 8, 8, 2, 16), np.nan)
    lineup_pairs = {}
    for k in sorted(ppo):
        old, new = ppo[k], bc[k]
        s, i, j, d, g = k
        assert s in (2, 3, 4, 5) and 0 <= i < 8 and 0 <= j < 8 and d in (0, 1) and 0 <= g < 16
        own, foe = (Path(spec["confirmation_a"][i]).stem, Path(spec["confirmation_b"][j]).stem)
        if d:
            own, foe = foe, own
        sim = spec["simulation_bases"]["primary"] + 10000 * i + 100 * j + 20 * d + g
        for r in (old, new):
            assert (r["own"], r["foe"], r["side"], int(r["sim"])) == (
                own,
                foe,
                ("p1", "p2")[g % 2],
                sim,
            )
            assert r["reward"] in ("1", "0", "-1") and int(r["turns"]) > 0
            for field in ("lineup", "opp_lineup"):
                line = r[field]
                assert len(line) == len(set(line)) == 4 and set(line) <= set("123456")
        assert new["opponent"] == "released-bc" and new["method"] == "bc-reply-deep"
        assert old["opp_lineup"] == new["opp_lineup"]
        pair = old["lineup"], new["lineup"]
        assert lineup_pairs.setdefault(k[:-1], pair) == pair
        wins = tuple(int(r["reward"] == "1") for r in (old, new))
        rates[:, s - 2, i, j, d, g] = wins
        outcomes[wins] += 1
        count = rosters.setdefault(own, Counter())
        count.update(dict(games=1, ppo_wins=wins[0], bc_wins=wins[1]))
        joined.append(
            {
                **{f: old[f] for f in (*KEY, "own", "foe", "side", "sim", "opp_lineup")},
                "ppo_lineup": pair[0],
                "bc_lineup": pair[1],
                "ppo_reward": old["reward"],
                "bc_reward": new["reward"],
                "ppo_turns": old["turns"],
                "bc_turns": new["turns"],
            }
        )
    assert np.isfinite(rates).all() and rates[0].sum() == 6969 and len(lineup_pairs) == 512
    assert len(rosters) == 16 and all(r["games"] == 512 for r in rosters.values())
    data = []
    for method, scores in zip(
        ("ppo", "bc", "ppo_minus_bc"), (rates[0], rates[1], rates[0] - rates[1]), strict=True
    ):
        lo, hi = interval(scores.mean(axis=3))
        data.append(
            dict(
                method=method,
                wins_or_net_wins=int(scores.sum()),
                games=scores.size,
                percent=100 * scores.mean(),
                lo95=lo,
                hi95=hi,
            )
        )
    teams = [
        dict(team=t, **c, delta_pp=100 * (c["ppo_wins"] - c["bc_wins"]) / c["games"])
        for t, c in rosters.items()
    ]
    write_csv(OUT / "results.csv", data)
    write_csv(OUT / "per-team.csv", teams)
    write_csv(OUT / "games.csv.gz", joined)

    def lead_back(line):
        return frozenset(line[:2]), frozenset(line[2:])

    diagnostics = dict(
        paired_games=len(joined),
        ppo_only_won=outcomes[1, 0],
        bc_only_won=outcomes[0, 1],
        both_won=outcomes[1, 1],
        neither_won=outcomes[0, 0],
        ppo_draws=sum(r["ppo_reward"] == "0" for r in joined),
        bc_draws=sum(r["bc_reward"] == "0" for r in joined),
        distinct_previews=len(lineup_pairs),
        ordered_lineups_changed=sum(x != y for x, y in lineup_pairs.values()),
        lead_or_back_pairs_changed=sum(
            lead_back(x) != lead_back(y) for x, y in lineup_pairs.values()
        ),
        roster_set_changed=sum(set(x) != set(y) for x, y in lineup_pairs.values()),
        archive_sha256=hashlib.sha256((OUT / "games.csv.gz").read_bytes()).hexdigest(),
    )
    tmp = OUT / "diagnostics.tmp"
    tmp.write_text(json.dumps(diagnostics, indent=2) + "\n")
    os.replace(tmp, OUT / "diagnostics.json")
    print(json.dumps(data, indent=2), json.dumps(diagnostics, indent=2), flush=True)


if __name__ == "__main__":
    report()
