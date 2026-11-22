"""Verify the paired tournament schedule and compute the frozen-critic win-rate difference."""

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from report_mb_bc_planner import key, write_csv
from report_mb_policy_iteration import interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sketch5-mb-ppo-critic"
RUN = ROOT / "runs/sketch5-mb-ppo-critic/scores"


def report():
    protocol = json.loads((OUT / "protocol.json").read_text())
    spec = json.loads((OUT / protocol["team_matrix"]).read_text())
    archive = OUT / protocol["reference"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == protocol["reference_sha256"]
    with gzip.open(archive, "rt") as f:
        reference = {key(r): r for r in csv.DictReader(f)}
    assert len(reference) == 8192
    paired = {}
    paths = sorted(RUN.glob("*.csv"))
    if len(paths) != 512:
        raise RuntimeError(f"Found {len(paths)}/512 complete batches")
    for p in paths:
        with p.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 16
        for r in rows:
            k = key(r)
            assert k not in paired
            paired[k] = r
    assert paired.keys() == reference.keys()
    rates = np.full((2, 4, 8, 8, 2, 16), np.nan)
    counts = Counter()
    by_group = {}
    for k, r in sorted(paired.items()):
        s, i, j, d, g = k
        ref = reference[k]
        own, foe = Path(spec["confirmation_a"][i]).stem, Path(spec["confirmation_b"][j]).stem
        if d:
            own, foe = foe, own
        assert (r["own"], r["foe"], int(r["sim"]), r["side"]) == (
            own,
            foe,
            spec["simulation_bases"]["primary"] + 10000 * i + 100 * j + 20 * d + g,
            ("p1", "p2")[g % 2],
        )
        for col in ("own", "foe", "sim", "side", "opp_lineup"):
            assert r[col] == ref[col]
        assert (
            r["lineup"] == ref["bc_lineup"]
            and r["small_reward"] == ref["bc_reward"]
            and r["small_turns"] == ref["bc_turns"]
        )
        for col in ("lineup", "opp_lineup"):
            assert len(set(r[col])) == len(r[col]) == 4 and set(r[col]) <= set("123456")
        assert (
            r["critic_reward"] in ("-1", "0", "1")
            and min(int(r[col]) for col in ("small_turns", "critic_turns")) > 0
        )
        old, new = int(r["small_reward"] == "1"), int(r["critic_reward"] == "1")
        rates[:, s - 2, i, j, d, g] = old, new
        for category, group in (("seed", s), ("learner_team", own)):
            by_group.setdefault((category, group), Counter()).update(
                dict(games=1, small_wins=old, critic_wins=new)
            )
        total, searched, changed, first, worlds = (
            int(r[col])
            for col in (
                "decisions",
                "searched",
                "changed_actions",
                "first_difference",
                "matched_worlds",
            )
        )
        assert 0 <= changed <= searched <= total and 0 <= first <= total
        assert (first > 0) == (changed > 0) and int(r["shared_prefix"]) == (first or total)
        assert 2 * searched <= worlds <= 8 * searched + (total - searched)
        if first == 0:
            assert r["critic_reward"] == r["small_reward"] and r["critic_turns"] == r["small_turns"]
        counts.update(
            dict(
                games=1,
                decisions=total,
                searched=searched,
                changed_actions=changed,
                games_with_different_action=int(first > 0),
                matched_worlds=worlds,
                critic_only_won=int(new and not old),
                small_only_won=int(old and not new),
                both_won=int(old and new),
                neither_won=int(not old and not new),
                small_draws=int(r["small_reward"] == "0"),
                critic_draws=int(r["critic_reward"] == "0"),
            )
        )
    assert np.isfinite(rates).all() and rates[0].sum() == 7193
    summary = []
    for label, x in zip(
        ("23_feature", "ppo_critic", "critic_minus_23_feature"),
        (rates[0], rates[1], rates[1] - rates[0]),
        strict=True,
    ):
        lo, hi = interval(x.mean(axis=3))
        summary.append(
            dict(
                method=label,
                wins_or_net_wins=int(x.sum()),
                games=x.size,
                percent=x.mean() * 100,
                lo95=lo,
                hi95=hi,
            )
        )
    groups = [
        dict(
            category=cat,
            group=g,
            **c,
            delta_pp=(c["critic_wins"] - c["small_wins"]) * 100 / c["games"],
        )
        for (cat, g), c in sorted(by_group.items())
    ]
    write_csv(OUT / "results.csv", summary)
    write_csv(OUT / "groups.csv", groups)
    write_csv(OUT / "games.csv.gz", [paired[k] for k in sorted(paired)])
    diagnostics = dict(
        **counts, archive_sha256=hashlib.sha256((OUT / "games.csv.gz").read_bytes()).hexdigest()
    )
    tmp = OUT / "diagnostics.tmp"
    tmp.write_text(json.dumps(diagnostics, indent=2) + "\n")
    tmp.replace(OUT / "diagnostics.json")
    print(json.dumps(summary, indent=2), json.dumps(diagnostics, indent=2), flush=True)


if __name__ == "__main__":
    report()
