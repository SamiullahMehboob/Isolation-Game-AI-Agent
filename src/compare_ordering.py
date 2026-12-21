"""
EXPERIMENT E2: THE EFFECT OF MOVE ORDERING
===========================================

QUESTION
  How much does the order in which alpha-beta examines moves change the number
  of nodes explored, the number of cutoffs, and the running time?

METHOD
  - The same 20 fixed positions as experiment E1 (same seed, same generator).
  - Depths 1 to 6.
  - Four orderings: none, center, heuristic, worst.
  - Plain minimax is also run, as the "no pruning at all" reference.
  - For every (depth, ordering) we record:
        nodes          positions examined by the search
        cutoffs        how many times pruning happened
        order evals    extra heuristic calls used just to sort moves
        pruned %       how much smaller the search is than plain minimax
        ms             average time per move
  - We also check that every ordering finds the SAME best value as minimax.
    Ordering must change the work, never the answer.

WHY BOTH NODES AND TIME?
  Heuristic ordering examines the fewest nodes but spends extra effort sorting
  at every position. Time is the honest comparison: a cheap ordering that
  prunes a little can beat an expensive one that prunes a lot. Your report
  should discuss this trade-off.

HOW TO RUN
  python compare_ordering.py
"""

import csv
import os
import time

from players import MinimaxPlayer
from alphabeta import AlphaBetaPlayer
from compare_search import make_positions, minimax_best_value, N_POSITIONS, SEED

DEPTHS = (1, 2, 3, 4, 5, 6)
ORDERINGS_TO_TEST = ("none", "center", "heuristic", "worst")


def main():
    positions = make_positions(N_POSITIONS, SEED)
    n = len(positions)
    rows = []

    for depth in DEPTHS:
        # --- reference: plain minimax (no pruning) -------------------------
        mm = MinimaxPlayer(depth=depth, seed=0)
        mm_nodes = 0
        mm_time = 0.0
        best_values = []
        for state in positions:
            t0 = time.perf_counter()
            mm.get_move(state)
            mm_time += time.perf_counter() - t0
            mm_nodes += mm.nodes
            best_values.append(minimax_best_value(mm, state))

        rows.append({
            "depth": depth, "ordering": "minimax (no pruning)",
            "nodes_avg": round(mm_nodes / n, 1), "cutoffs_avg": 0.0,
            "order_evals_avg": 0.0, "pruned_pct": 0.0,
            "ms_avg": round(1000 * mm_time / n, 2),
            "same_value": f"{n}/{n}",
        })

        # --- alpha-beta with each ordering ---------------------------------
        for ordering in ORDERINGS_TO_TEST:
            ab = AlphaBetaPlayer(depth=depth, seed=0, shuffle_root=False,
                                 ordering=ordering)
            nodes = cuts = evals = 0
            elapsed = 0.0
            agree = 0

            for state, expected in zip(positions, best_values):
                t0 = time.perf_counter()
                ab.get_move(state)
                elapsed += time.perf_counter() - t0
                nodes += ab.nodes
                cuts += ab.cutoffs
                evals += ab.order_evals
                if ab.last_value == expected:
                    agree += 1

            rows.append({
                "depth": depth, "ordering": ordering,
                "nodes_avg": round(nodes / n, 1),
                "cutoffs_avg": round(cuts / n, 1),
                "order_evals_avg": round(evals / n, 1),
                "pruned_pct": round(100 * (1 - nodes / mm_nodes), 1),
                "ms_avg": round(1000 * elapsed / n, 2),
                "same_value": f"{agree}/{n}",
            })

    # ---- print one table per depth -----------------------------------------
    print(f"{n} fixed positions (seed {SEED}), averages per move\n")
    cols = f"{'ordering':<22}{'nodes':>9}{'cutoffs':>9}{'order evals':>13}" \
           f"{'pruned %':>10}{'ms':>9}{'same value':>12}"
    current = None
    for r in rows:
        if r["depth"] != current:
            current = r["depth"]
            print(f"\nDEPTH {current}")
            print(cols)
            print("-" * len(cols))
        print(f"{r['ordering']:<22}{r['nodes_avg']:>9}{r['cutoffs_avg']:>9}"
              f"{r['order_evals_avg']:>13}{r['pruned_pct']:>10}"
              f"{r['ms_avg']:>9}{r['same_value']:>12}")

    # ---- save ---------------------------------------------------------------
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "day4_ordering.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
