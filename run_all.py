"""
REPRODUCE EVERYTHING WITH ONE COMMAND
======================================

    python run_all.py            full run (the numbers reported in the paper)
    python run_all.py --quick    fast smoke run with fewer games (about a minute)
    python run_all.py --retune   also redo the H4 weight tuning first

Steps:
    1. run every test file
    2. E1  minimax vs alpha-beta        -> results/day3_nodes.csv
    3. E2  move ordering                -> results/day4_ordering.csv
    4. (optional) H4 tuning             -> results/h4_tuning.csv
    5. E4  heuristic tournament         -> results/tournament_*.csv
    6. E5  depth vs strength            -> results/depth_strength.csv
    7. E6  ablation                     -> results/ablation.csv
    8. figures                          -> results/figures/*.png

All random choices use fixed seeds, so repeated runs give the same game
results. Node counts and win rates are reproducible exactly. Timings
(milliseconds) depend on your computer.
"""
import argparse
import subprocess
import sys
import time

import compare_ordering
import compare_search
import depth_strength
import ablation
import tournament
import tune_h4

TEST_FILES = ["test_isolation.py", "test_day2.py", "test_day3.py", "test_day4.py",
              "test_partition.py", "test_agents.py", "test_gui.py"]


def run_tests():
    print("=== TESTS ===")
    for f in TEST_FILES:
        result = subprocess.run([sys.executable, f], capture_output=True, text=True)
        last = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
        status = "ok  " if result.returncode == 0 else "FAIL"
        print(f"  {status} {f:<20} {last}")
        if result.returncode != 0:
            print(result.stdout[-2000:], result.stderr[-2000:])
            sys.exit(f"Tests failed in {f}; fix them before trusting any results.")


def section(title):
    print(f"\n=== {title} ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="use fewer games")
    ap.add_argument("--retune", action="store_true", help="redo H4 tuning first")
    args = ap.parse_args()
    games = 20 if args.quick else 100
    start = time.time()

    run_tests()

    section("E1: minimax vs alpha-beta")
    compare_search.main()
    section("E2: move ordering")
    compare_ordering.main()
    if args.retune:
        section("H4 tuning")
        tune_h4.main(games=100 if args.quick else 400)
        print("\nIf the best weights changed, update H4_WEIGHTS in heuristics.py "
              "and run again.")
    section("E4: tournament")
    tournament.main(games)
    section("E5: depth vs strength")
    depth_strength.main(games)
    section("E6: ablation")
    ablation.main(games)

    section("Figures")
    try:
        import plots
        plots.main()
    except ImportError:
        print("matplotlib is not installed, so figures were skipped "
              "(pip install matplotlib).")

    print(f"\nDone in {time.time() - start:.0f} s. Results are in ./results/")


if __name__ == "__main__":
    main()
