"""
EXPERIMENT E6: ABLATION OF PARTITION DETECTION AND ITERATIVE DEEPENING
=======================================================================

An ablation study switches ONE feature on and measures what changes.

BASE AGENT      alpha-beta, depth 4, heuristic H1, centre ordering
VARIANTS        + partition detection (same depth; also tested at depth 2,
                  where the base agent is weaker and has more to gain)
                + iterative deepening with a per-move time limit
                + both

The partition-only rows use 4x as many games, because their effect is small and
needs a larger sample to be measured.

Every variant plays the base agent (100 games, paired openings, sides
alternating). We report the win rate AND the average time per move and average
depth reached, because a variant that wins by thinking much longer is not a
fair comparison. Look at the time columns when you interpret the table.

HOW TO RUN:   python ablation.py [--games N]
"""
import argparse
import csv
import os

from agents import make_agent, Measured
from play import play_match
from stats import wilson_interval

SEED_BASE = 3000

# (name, agent settings, depth of the base agent it plays, game multiplier)
VARIANTS = [
    ("+ partition (depth 2)",       dict(kind="alphabeta", depth=2, partition=True), 2, 4),
    ("+ partition (depth 4)",       dict(kind="alphabeta", depth=4, partition=True), 4, 4),
    ("+ iterative deepening 5 ms",  dict(kind="iterative", time_limit=0.005, partition=False), 4, 1),
    ("+ iterative deepening 20 ms", dict(kind="iterative", time_limit=0.02, partition=False), 4, 1),
    ("+ ID 5 ms + partition",       dict(kind="iterative", time_limit=0.005, partition=True), 4, 1),
    ("+ ID 20 ms + partition",      dict(kind="iterative", time_limit=0.02, partition=True), 4, 1),
]


def main(games=100):
    rows = []
    for k, (name, spec, base_depth, mult) in enumerate(VARIANTS):
        n_games = games * mult
        variant = Measured(make_agent(seed=SEED_BASE + k, heuristic="H1", **spec))
        base = Measured(make_agent("alphabeta", seed=SEED_BASE + 50 + k,
                                   depth=base_depth, heuristic="H1"))
        wins, losses = play_match(variant, base, n_games, opening_plies=2,
                                  opening_seed=SEED_BASE + k)
        games_played = n_games
        low, high = wilson_interval(wins, games_played)
        rows.append(dict(variant=name, base_depth=base_depth, games=games_played,
                         wins=wins,
                         win_rate=round(wins / games_played, 3),
                         ci_low=round(low, 3), ci_high=round(high, 3),
                         variant_ms_per_move=round(variant.ms_per_move, 2),
                         base_ms_per_move=round(base.ms_per_move, 2),
                         variant_avg_depth=round(variant.avg_depth, 2)))
        print(f"{name:<28} {wins:>3}/{games_played}  ({wins/games_played:.2f}, CI {low:.2f}-{high:.2f})"
              f"   {variant.ms_per_move:5.2f} ms/move vs base {base.ms_per_move:.2f}"
              f"   avg depth {variant.avg_depth:.1f}")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    main(ap.parse_args().games)
