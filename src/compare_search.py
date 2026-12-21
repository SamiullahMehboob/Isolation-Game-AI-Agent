"""
EXPERIMENT E1: MINIMAX vs ALPHA-BETA (nodes and time)
======================================================

QUESTION
  How many positions does alpha-beta examine compared with minimax, and does it
  still choose a move of the same value?

METHOD (this is what goes into your report's method section)
  1. Build a fixed set of test positions by playing random moves from the start
     for a few plies. The random generator is seeded, so the positions are
     identical every run (reproducibility).
  2. For each depth, run BOTH searches on EVERY position.
  3. Record nodes examined, cutoffs and time. Check that the value of the move
     alpha-beta chose equals the value minimax computes for its best move.
  4. Save everything to results/day3_nodes.csv and print a summary table.

NOTE ON FAIRNESS
  Both players examine root moves in the same fixed order (shuffle_root is
  off), so the only difference between them is the pruning.

HOW TO RUN
  python compare_search.py
"""

import csv
import os
import random
import time

from isolation import State
from players import MinimaxPlayer
from alphabeta import AlphaBetaPlayer

DEPTHS = (1, 2, 3, 4, 5, 6)
N_POSITIONS = 20
SEED = 2026


def make_positions(n, seed):
    """
    Create n non-terminal positions by playing random moves from the start.
    The number of random plies varies from 0 to 11, so we cover early and
    middle-game positions.
    """
    rng = random.Random(seed)
    positions = []
    while len(positions) < n:
        plies = len(positions) % 12              # 0, 1, 2, ... 11, 0, 1, ...
        state = State()
        for _ in range(plies):
            if state.is_terminal():
                break
            state = state.apply_move(rng.choice(state.legal_moves()))
        if not state.is_terminal():
            positions.append(state)
    return positions


def minimax_best_value(player, state):
    """Value of the best root move according to plain minimax."""
    me = state.turn
    return max(player._minimax(state.apply_move(m), player.depth - 1, me)
               for m in state.legal_moves())


def main():
    positions = make_positions(N_POSITIONS, SEED)
    rows = []

    for depth in DEPTHS:
        mm = MinimaxPlayer(depth=depth, seed=0)
        ab = AlphaBetaPlayer(depth=depth, seed=0, shuffle_root=False)

        mm_nodes = mm_time = ab_nodes = ab_time = ab_cuts = 0
        agree = 0

        for state in positions:
            t0 = time.perf_counter()
            mm.get_move(state)
            mm_time += time.perf_counter() - t0
            mm_nodes += mm.nodes
            best_mm = minimax_best_value(mm, state)

            t0 = time.perf_counter()
            ab.get_move(state)
            ab_time += time.perf_counter() - t0
            ab_nodes += ab.nodes
            ab_cuts += ab.cutoffs

            # THE CORRECTNESS CHECK: same best value.
            if ab.last_value == best_mm:
                agree += 1

        n = len(positions)
        rows.append({
            "depth": depth,
            "minimax_nodes_avg": round(mm_nodes / n, 1),
            "alphabeta_nodes_avg": round(ab_nodes / n, 1),
            "nodes_saved_pct": round(100 * (1 - ab_nodes / mm_nodes), 1),
            "alphabeta_cutoffs_avg": round(ab_cuts / n, 1),
            "minimax_ms_avg": round(1000 * mm_time / n, 2),
            "alphabeta_ms_avg": round(1000 * ab_time / n, 2),
            "same_value_positions": f"{agree}/{n}",
        })

    # ---- print a table ------------------------------------------------------
    print(f"{N_POSITIONS} fixed positions (seed {SEED}), averages per move\n")
    header = ("depth", "minimax nodes", "alpha-beta nodes", "saved %",
              "minimax ms", "alpha-beta ms", "same value")
    print(f"{header[0]:>5} | {header[1]:>13} | {header[2]:>16} | "
          f"{header[3]:>7} | {header[4]:>10} | {header[5]:>13} | {header[6]:>10}")
    print("-" * 94)
    for r in rows:
        print(f"{r['depth']:>5} | {r['minimax_nodes_avg']:>13} | "
              f"{r['alphabeta_nodes_avg']:>16} | {r['nodes_saved_pct']:>7} | "
              f"{r['minimax_ms_avg']:>10} | {r['alphabeta_ms_avg']:>13} | "
              f"{r['same_value_positions']:>10}")

    # ---- save to CSV --------------------------------------------------------
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "day3_nodes.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
