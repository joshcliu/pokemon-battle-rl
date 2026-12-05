"""Figures for the opponent tests (OPPONENTS.md). Reads saved CSVs only; plays no games.

Writes results/sketch5-mb-expert-iteration/figures/*.png:
  1-planner-vs-opponents   planner win rate against every opponent (reserved rosters)
  2-exploiter-training     exploiter training win rate vs the full planner, by learning rate
  3-exploiter-update-size  share of clipped moves per update, by learning rate
  4-exploiter-one-update   how far one update moves the policy (diagnostic job)
  5-style-behavior         each style bot's target behavior vs the untrained start
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/sketch5-mb-expert-iteration"
OUT = RES / "figures"
DATA = OUT / "data"

# Reference palette (categorical slots in fixed order) and recessive ink.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 10,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def rows(path):
    with open(path) as h:
        return list(csv.DictReader(h))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)


def planner_vs_opponents():
    entries = []  # (group, label, pct, low, high)
    for r in rows(RES / "preview-panel/results.csv"):
        label = {
            "bc-native": "BC (own preview)",
            "random": "BC, random preview",
            "listed": "BC, listed preview",
        }[r["arm"]]
        entries.append(("Preview", label, r["win_pct"], r["low"], r["high"]))
    for t, name in (("prior", "vs prior"), ("planner", "vs full planner")):
        for r in rows(RES / f"exploiter/reserved-{t}-2.csv"):
            if r["opponent"] == "start" and t == "planner":
                continue
            label = "Indep. PPO (start)" if r["opponent"] == "start" else f"Exploiter {name}"
            entries.append(
                ("Exploiter (1st try)", label, r["planner_win_pct"], r["low"], r["high"])
            )
    for r in rows(RES / "style-bots/reserved-final.csv"):
        label = (
            "Untrained start"
            if r["opponent"] == "start"
            else (r["opponent"].split("-")[1].capitalize() + " bot")
        )
        entries.append(("Style bots", label, r["planner_win_pct"], r["low"], r["high"]))
    for r in rows(RES / "broad-opponents/results.csv"):
        name = next(v for k, v in r.items() if k in ("opponent", "arm"))
        pct = next(v for k, v in r.items() if "pct" in k or k == "win_rate")
        lo = r.get("low") or r.get("ci_low")
        hi = r.get("high") or r.get("ci_high")
        if lo and hi:
            entries.append(("Heuristic bots", name, pct, lo, hi))
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(entries) + 1.4))
    ys, labels, group = [], [], None
    y = 0.6
    for g, label, pct, lo, hi in entries:
        if g != group:
            if group is not None:
                y += 0.6
            ax.text(70.3, y, g, color=INK, fontweight="bold", va="center", fontsize=9)
            y += 1
            group = g
        pct, lo, hi = float(pct), float(lo), float(hi)
        ax.plot([lo, hi], [y, y], color=SERIES[0], lw=2, solid_capstyle="round")
        ax.plot(pct, y, "o", ms=7, color=SERIES[0], mec=SURFACE, mew=2)
        ax.text(hi + 0.4, y, f"{pct:.1f}%", va="center", color=MUTED, fontsize=8.5)
        ys.append(y)
        labels.append(label)
        y += 1
    ax.set_yticks(ys, labels)
    ax.set_ylim(y - 0.4, 0)  # top-down, with room for the first group label
    ax.set_xlim(70, 101)
    ax.set_xlabel("Planner win rate on the 16 reserved rosters (95% interval, 2,048 games each)")
    ax.set_title("The planner wins 80–99% against every opponent")
    ax.grid(axis="y", visible=False)
    save(fig, "1-planner-vs-opponents")


def smoothed(path, key, window=16):
    r = rows(path)
    xs, ys = [], []
    for k in range(0, len(r) - window + 1, 4):
        part = r[k : k + window]
        xs.append(int(part[-1]["decisions"]) / 1000)
        if key == "win":
            ys.append(sum(int(x["wins"]) for x in part) / sum(int(x["batch_games"]) for x in part))
        else:
            ys.append(sum(float(x[key]) for x in part) / len(part))
    return xs, ys


RATES = [("3e-5", "0.00003"), ("1e-4", "0.0001"), ("3e-4", "0.0003"), ("1e-3", "0.001")]


def exploiter_curves(key, name, title, ylabel, ref=None):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for color, (lr, label) in zip(SERIES, RATES):
        xs, ys = smoothed(DATA / f"exploiter-planner-lr{lr}-partial.csv", key)
        ax.plot(xs, ys, color=color, label=f"lr {label}")
        ax.text(xs[-1] + 2, ys[-1], label, color=MUTED, va="center", fontsize=8.5)
    if ref is not None:
        ax.axhline(ref, color=MUTED, lw=1, ls=(0, (4, 3)), label="start (first 1,024 games)")
    ax.set_xlabel("Training decisions (thousands); averages over 16 updates (~1,024 games)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=5, fontsize=8.5)
    save(fig, name)


def start_win():
    first = []
    for lr, _ in RATES:
        first += rows(DATA / f"exploiter-planner-lr{lr}-partial.csv")[:4]
    return sum(int(x["wins"]) for x in first) / sum(int(x["batch_games"]) for x in first)


def one_update():
    d = rows(DATA / "exploiter-diagnostic.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.36
    for k, (lr, label) in enumerate((("3e-5", "0.00003"), ("3e-4", "0.0003"))):
        part = [r for r in d if r["lr"] == lr]
        xs = [int(r["epoch"]) + (k - 0.5) * width for r in part]
        ys = [float(r["approx_kl"]) for r in part]
        ax.bar(xs, ys, width=width - 0.04, color=SERIES[k * 2], label=f"lr {label}")
        for x, y in zip(xs, ys):
            ax.text(x, max(y, 0) + 0.02, f"{abs(y):.2f}", ha="center", color=MUTED, fontsize=8.5)
    ax.axhspan(0.01, 0.02, color=SERIES[2], alpha=0.25, lw=0)
    ax.text(
        0.6, 0.14, "shaded: typical safe change per update (0.01–0.02)", color=MUTED, fontsize=8.5
    )
    ax.set_xticks([1, 2, 3], ["Pass 1", "Pass 2", "Pass 3"])
    ax.set_ylabel("How far the policy moved (approx. KL)")
    ax.set_title("One update on 64 games already moves the policy too far")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "4-exploiter-one-update")


def style_behavior():
    by = {r["opponent"]: r for r in rows(RES / "style-bots/reserved-final.csv")}
    items = [
        ("Guard: Protect + attack", "style-guard-2-final", "protect_and_attack_rate"),
        ("Guard: Protect", "style-guard-2-final", "protect_rate"),
        ("Tempo: speed control", "style-tempo-2-final", "speed-set_rate"),
        ("Offense: attack", "style-offense-2-final", "attack_rate"),
        ("Preserve: Protect", "style-preserve-2-final", "protect_rate"),
    ]
    fig, axes = plt.subplots(1, len(items), figsize=(11, 3.8))
    for ax, (label, arm, col) in zip(axes, items):
        vals = [float(by["start"][col]), float(by[arm][col])]
        ax.bar([0, 1], vals, width=0.6, color=[GRID, SERIES[0]], edgecolor=[MUTED, SERIES[0]], lw=1)
        for x, v in zip([0, 1], vals):
            ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", color=MUTED, fontsize=8.5)
        ax.set_xticks([0, 1], ["Start", "Style bot"])
        ax.set_title(label, fontsize=9.5)
        ax.set_ylim(0, max(vals) * 1.25)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of turns (reserved rosters)")
    fig.suptitle(
        "Guard and tempo play clearly differently; offense and preserve only slightly",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=INK,
    )
    save(fig, "5-style-behavior")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    planner_vs_opponents()
    exploiter_curves(
        "win",
        "2-exploiter-training",
        "Exploiter vs the planner: flat at the lowest rate, worse at higher rates",
        "Exploiter win rate vs the full planner (training rosters)",
        ref=start_win(),
    )
    exploiter_curves(
        "clipped",
        "3-exploiter-update-size",
        "Higher learning rates take steps that hit PPO's limit far more often",
        "Share of moves clipped per update",
    )
    one_update()
    style_behavior()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
