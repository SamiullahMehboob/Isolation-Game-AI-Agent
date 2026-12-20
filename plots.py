"""
PLOTS FOR THE REPORT
=====================

Reads the CSV files in results/ and writes PNG figures to results/figures/.

  fig_nodes_vs_depth.png   E1/E2  nodes explored vs depth, by move ordering (log scale)
  fig_tournament.png       E4     win-rate matrix between agents
  fig_depth_strength.png   E5     win rate of depth n vs depth n-1, with 95% CI
  fig_ablation.png         E6     win rate of each variant against its base agent

Matplotlib is only needed for plots. All experiments run without it.

HOW TO RUN:   python plots.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")                    # draw to files, no window needed
import matplotlib.pyplot as plt

RES = "results"
FIG = os.path.join(RES, "figures")


def read(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(FIG, name))


def nodes_vs_depth():
    rows = read("day4_ordering.csv")
    names = ["minimax (no pruning)", "none", "center", "heuristic", "worst"]
    labels = {"minimax (no pruning)": "Minimax", "none": "Alpha-beta, no ordering",
              "center": "Alpha-beta, centre-first", "heuristic": "Alpha-beta, heuristic-ranked",
              "worst": "Alpha-beta, worst-first"}
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    for n in names:
        pts = [(int(r["depth"]), float(r["nodes_avg"])) for r in rows if r["ordering"] == n]
        ax.plot(*zip(*pts), marker="o", ms=3, lw=1.3, label=labels[n])
    ax.set_yscale("log")
    ax.set_xlabel("Search depth")
    ax.set_ylabel("Nodes per move (log scale)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5)
    save(fig, "fig_nodes_vs_depth.png")


def tournament():
    pairs = read("tournament_pairs.csv")
    summary = read("tournament_summary.csv")
    order = [r["agent"] for r in sorted(summary, key=lambda r: float(r["win_rate"]))]
    index = {n: i for i, n in enumerate(order)}
    k = len(order)
    grid = [[None] * k for _ in range(k)]
    for r in pairs:
        i, j = index[r["agent_a"]], index[r["agent_b"]]
        rate = float(r["win_rate_a"])
        grid[i][j] = rate
        grid[j][i] = 1 - rate
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    data = [[(c if c is not None else float("nan")) for c in row] for row in grid]
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(k)); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(k)); ax.set_yticklabels(order, fontsize=7)
    for i in range(k):
        for j in range(k):
            if grid[i][j] is not None:
                ax.text(j, i, f"{grid[i][j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("Opponent", fontsize=8)
    ax.set_ylabel("Agent (row win rate)", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, "fig_tournament.png")


def depth_strength():
    rows = read("depth_strength.csv")
    labels = [r["matchup"].replace("depth ", "d").replace(" vs ", " v ") for r in rows]
    rate = [float(r["win_rate"]) for r in rows]
    err_lo = [float(r["win_rate"]) - float(r["ci_low"]) for r in rows]
    err_hi = [float(r["ci_high"]) - float(r["win_rate"]) for r in rows]
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.bar(range(len(rows)), rate, yerr=[err_lo, err_hi], capsize=3, color="#4c9a82")
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Win rate of deeper agent")
    ax.set_ylim(0, 1)
    save(fig, "fig_depth_strength.png")


def ablation():
    rows = read("ablation.csv")
    labels = [r["variant"].replace("+ ", "") for r in rows]
    rate = [float(r["win_rate"]) for r in rows]
    err_lo = [float(r["win_rate"]) - float(r["ci_low"]) for r in rows]
    err_hi = [float(r["ci_high"]) - float(r["win_rate"]) for r in rows]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.barh(range(len(rows)), rate, xerr=[err_lo, err_hi], capsize=3, color="#c9803a")
    ax.axvline(0.5, color="gray", ls="--", lw=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Win rate against the base agent")
    save(fig, "fig_ablation.png")


def main():
    nodes_vs_depth()
    tournament()
    depth_strength()
    ablation()


if __name__ == "__main__":
    main()
