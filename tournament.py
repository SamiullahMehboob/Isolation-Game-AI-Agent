"""
EXPERIMENT E4: HEURISTIC ROUND-ROBIN TOURNAMENT
================================================

Every agent plays every other agent. All search agents use the same search
(alpha-beta, depth 4, centre move ordering), so the ONLY difference between
them is the evaluation function. Baselines: Random (no intelligence) and Greedy
(heuristic H1 with no lookahead).

FAIRNESS MEASURES
  * 100 games per pairing (change with --games).
  * Sides alternate every game.
  * Each pair of games starts from the same random 2-ply opening, sides swapped.
  * Seeds are fixed, so the whole tournament is reproducible.

OUTPUT
  results/tournament_pairs.csv    every pairing, with 95% confidence intervals
  results/tournament_summary.csv  each agent's overall win rate

HOW TO RUN:   python tournament.py [--games N]
"""
import argparse
import csv
import itertools
import os

from agents import make_agent
from play import play_match
from stats import wilson_interval

SEED_BASE = 1000

# (name, constructor arguments). Search agents: depth 4, centre ordering.
AGENT_SPECS = [
    ("Random",    dict(kind="random")),
    ("Greedy-H1", dict(kind="greedy", heuristic="H1")),
    ("AB4-H1",    dict(kind="alphabeta", depth=4, heuristic="H1")),
    ("AB4-H2",    dict(kind="alphabeta", depth=4, heuristic="H2")),
    ("AB4-H3",    dict(kind="alphabeta", depth=4, heuristic="H3")),
    ("AB4-H4",    dict(kind="alphabeta", depth=4, heuristic="H4")),
]


def main(games=100):
    names = [n for n, _ in AGENT_SPECS]
    specs = dict(AGENT_SPECS)
    totals = {n: [0, 0] for n in names}          # name -> [wins, games]
    pair_rows = []

    for i, j in itertools.combinations(range(len(names)), 2):
        a_name, b_name = names[i], names[j]
        a = make_agent(seed=SEED_BASE + i, **specs[a_name])
        b = make_agent(seed=SEED_BASE + j, **specs[b_name])
        wins_a, wins_b = play_match(a, b, games, opening_plies=2,
                                    opening_seed=SEED_BASE + 10 * i + j)
        low, high = wilson_interval(wins_a, games)
        pair_rows.append(dict(agent_a=a_name, agent_b=b_name, games=games,
                              wins_a=wins_a, wins_b=wins_b,
                              win_rate_a=round(wins_a / games, 3),
                              ci_low=round(low, 3), ci_high=round(high, 3)))
        totals[a_name][0] += wins_a
        totals[b_name][0] += wins_b
        totals[a_name][1] += games
        totals[b_name][1] += games
        print(f"{a_name:<10} vs {b_name:<10}  {wins_a:>3}-{wins_b:<3}  "
              f"(A win rate {wins_a/games:.2f}, 95% CI {low:.2f}-{high:.2f})")

    summary = []
    for n in names:
        w, g = totals[n]
        low, high = wilson_interval(w, g)
        summary.append(dict(agent=n, games=g, wins=w,
                            win_rate=round(w / g, 3),
                            ci_low=round(low, 3), ci_high=round(high, 3)))
    summary.sort(key=lambda r: -r["win_rate"])

    print("\nOVERALL (all pairings)")
    for r in summary:
        print(f"  {r['agent']:<10} {r['wins']:>4}/{r['games']:<4} = "
              f"{r['win_rate']:.3f}  (95% CI {r['ci_low']:.3f}-{r['ci_high']:.3f})")

    os.makedirs("results", exist_ok=True)
    for fname, rows in (("tournament_pairs.csv", pair_rows),
                        ("tournament_summary.csv", summary)):
        with open(os.path.join("results", fname), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    main(ap.parse_args().games)
