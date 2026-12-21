"""
EXPERIMENT E5: DEPTH VERSUS STRENGTH
=====================================

Does searching one level deeper make the agent stronger? Depth n plays depth
n-1 (alpha-beta, heuristic H1, centre ordering), 100 games per pairing, paired
random openings, sides alternating.

HOW TO RUN:   python depth_strength.py [--games N]
"""
import argparse
import csv
import os

from agents import make_agent, Measured
from play import play_match
from stats import wilson_interval

SEED_BASE = 2000
DEPTHS = (2, 3, 4, 5, 6, 7)


def main(games=100):
    rows = []
    for n in DEPTHS:
        deep = Measured(make_agent("alphabeta", seed=SEED_BASE + n, depth=n))
        shallow = Measured(make_agent("alphabeta", seed=SEED_BASE + 50 + n,
                                      depth=n - 1))
        wins, losses = play_match(deep, shallow, games, opening_plies=2,
                                  opening_seed=SEED_BASE + n)
        low, high = wilson_interval(wins, games)
        rows.append(dict(matchup=f"depth {n} vs depth {n-1}", games=games,
                         wins_deeper=wins, win_rate=round(wins / games, 3),
                         ci_low=round(low, 3), ci_high=round(high, 3),
                         ms_per_move_deeper=round(deep.ms_per_move, 2),
                         ms_per_move_shallower=round(shallow.ms_per_move, 2)))
        print(f"depth {n} vs {n-1}: {wins}/{games} = {wins/games:.2f} "
              f"(95% CI {low:.2f}-{high:.2f}); "
              f"{deep.ms_per_move:.2f} vs {shallow.ms_per_move:.2f} ms/move")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "depth_strength.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    main(ap.parse_args().games)
