"""
TUNING THE COMBINED HEURISTIC (H4)
===================================

H4 = w_own*(my moves) - w_opp*(opponent moves) + w_center*(centrality difference)

We try a small grid of weights. Each candidate plays practice games against the
baseline heuristic H1 (alpha-beta, depth 3, same search settings). The weights
with the best win rate become H4_WEIGHTS in heuristics.py.

IMPORTANT (honest methodology):
  * Tuning uses its OWN random seeds (base 5000). The final tournament uses
    different seeds (base 1000), so H4 is not evaluated on the games it was
    tuned on.
  * Weights are tuned against H1 only. They are good against H1, which is not
    the same as best against every possible opponent. The tournament tests that.

HOW TO RUN:   python tune_h4.py [--games N]
"""
import argparse
import csv
import os

from agents import make_agent
from heuristics import make_combined
from alphabeta import AlphaBetaPlayer
from play import play_match
from stats import wilson_interval

W_OPP_GRID = (1.5, 2.5, 3.0)
W_CENTER_GRID = (0.25, 0.5, 1.0)
SEED_BASE = 5000


def main(games=400):
    rows = []
    for w_opp in W_OPP_GRID:
        for w_center in W_CENTER_GRID:
            candidate = AlphaBetaPlayer(
                depth=3, heuristic=make_combined(1.0, w_opp, w_center),
                seed=SEED_BASE + 1, ordering="center")
            baseline = make_agent("alphabeta", seed=SEED_BASE + 2, depth=3,
                                  heuristic="H1")
            wins, losses = play_match(candidate, baseline, games,
                                      opening_plies=2, opening_seed=SEED_BASE)
            low, high = wilson_interval(wins, games)
            rows.append(dict(w_own=1.0, w_opp=w_opp, w_center=w_center,
                             games=games, wins=wins,
                             win_rate=round(wins / games, 3),
                             ci_low=round(low, 3), ci_high=round(high, 3)))
            print(f"w_opp={w_opp:<4} w_center={w_center:<5} "
                  f"win rate vs H1: {wins}/{games} = {wins/games:.2f}")

    best = max(rows, key=lambda r: r["win_rate"])
    print(f"\nBest: w_own=1.0, w_opp={best['w_opp']}, w_center={best['w_center']} "
          f"({best['win_rate']:.2f})")
    print("Set H4_WEIGHTS in heuristics.py to these values.")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "h4_tuning.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=400)
    main(ap.parse_args().games)
