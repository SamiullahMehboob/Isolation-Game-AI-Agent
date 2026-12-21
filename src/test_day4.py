"""
TESTS FOR DAY 4: MOVE ORDERING
===============================

TWO KINDS OF CHECKS
  1. The ordering functions do what they say (permutation, sorted correctly).
  2. Ordering changes the AMOUNT OF WORK but never the ANSWER. This is the
     most important property: a faster search that returns a worse move would
     be useless.

We do not test running time, because timing varies from machine to machine
and would make tests fail randomly. We test node counts, which are exact.

Run with:   python test_day4.py
"""

from isolation import State
from heuristics import moves_difference
from players import RandomPlayer
from alphabeta import AlphaBetaPlayer
from ordering import (ORDERINGS, order_none, order_center, order_heuristic,
                      order_worst)
from play import play_match
from test_day3 import random_positions, minimax_values

ALL_ORDERINGS = ("none", "center", "heuristic", "worst")


# ---------------------------------------------------------------------------
# 1. The ordering functions themselves
# ---------------------------------------------------------------------------
def test_every_ordering_returns_the_same_moves():
    # An ordering may only REARRANGE the moves, never add or drop any.
    for state in random_positions(50, seed=5):
        moves = state.legal_moves()
        for name, fn in ORDERINGS.items():
            ordered = fn(state, moves, moves_difference)
            assert sorted(ordered) == sorted(moves), name


def test_orderings_do_not_modify_the_input_list():
    state = State(positions=((3, 3), (0, 0)))
    moves = state.legal_moves()
    snapshot = list(moves)
    for fn in ORDERINGS.values():
        fn(state, moves, moves_difference)
    assert moves == snapshot


def test_center_ordering_puts_the_most_central_move_first():
    state = State(positions=((3, 3), (6, 6)))     # 8 moves from the center
    ordered = order_center(state, state.legal_moves(), moves_difference)

    def dist(m):
        return (m[0] - 3) ** 2 + (m[1] - 3) ** 2

    distances = [dist(m) for m in ordered]
    assert distances == sorted(distances)         # sorted nearest to farthest


def test_heuristic_ordering_puts_the_best_scoring_move_first():
    state = State(positions=((3, 3), (1, 1)))
    me = state.turn
    scores = {m: moves_difference(state.apply_move(m), me)
              for m in state.legal_moves()}
    first = order_heuristic(state, state.legal_moves(), moves_difference)[0]
    assert scores[first] == max(scores.values())


def test_worst_ordering_is_the_reverse_idea():
    state = State(positions=((3, 3), (1, 1)))
    me = state.turn
    scores = {m: moves_difference(state.apply_move(m), me)
              for m in state.legal_moves()}
    first = order_worst(state, state.legal_moves(), moves_difference)[0]
    assert scores[first] == min(scores.values())


def test_none_ordering_keeps_the_original_order():
    state = State()
    moves = state.legal_moves()
    assert order_none(state, moves, moves_difference) == moves


def test_unknown_ordering_name_is_rejected():
    try:
        AlphaBetaPlayer(depth=2, ordering="banana")
    except ValueError:
        return
    raise AssertionError("an unknown ordering was accepted")


def test_default_ordering_is_none():
    assert AlphaBetaPlayer(depth=2).ordering == "none"


# ---------------------------------------------------------------------------
# 2. Ordering must never change the answer
# ---------------------------------------------------------------------------
def test_every_ordering_finds_the_minimax_value():
    for state in random_positions(80, seed=71):
        for depth in (1, 2, 3, 4):
            best = max(minimax_values(state, depth).values())
            for name in ALL_ORDERINGS:
                ab = AlphaBetaPlayer(depth=depth, seed=0, shuffle_root=False,
                                     ordering=name)
                ab.get_move(state)
                assert ab.last_value == best, (name, depth)


def test_every_ordering_chooses_a_minimax_best_move():
    for state in random_positions(50, seed=72):
        values = minimax_values(state, 3)
        for name in ALL_ORDERINGS:
            move = AlphaBetaPlayer(depth=3, seed=4, ordering=name).get_move(state)
            assert values[move] == max(values.values()), name


# ---------------------------------------------------------------------------
# 3. Ordering changes the amount of work
# ---------------------------------------------------------------------------
def total_nodes(ordering, depth, positions):
    total = 0
    for state in positions:
        ab = AlphaBetaPlayer(depth=depth, seed=0, shuffle_root=False,
                             ordering=ordering)
        ab.get_move(state)
        total += ab.nodes
    return total


def test_center_ordering_examines_fewer_nodes_than_no_ordering():
    positions = random_positions(40, seed=81)
    assert total_nodes("center", 5, positions) < total_nodes("none", 5, positions)


def test_heuristic_ordering_examines_fewer_nodes_than_no_ordering():
    positions = random_positions(40, seed=81)
    assert total_nodes("heuristic", 5, positions) < total_nodes("none", 5, positions)


def test_worst_ordering_examines_clearly_more_nodes_than_heuristic():
    positions = random_positions(40, seed=82)
    worst = total_nodes("worst", 4, positions)
    best = total_nodes("heuristic", 4, positions)
    assert worst > 1.5 * best


def test_ordering_cost_is_counted_only_for_heuristic_orderings():
    state = State()
    for name, expect_cost in (("none", False), ("center", False),
                              ("heuristic", True), ("worst", True)):
        ab = AlphaBetaPlayer(depth=3, seed=0, shuffle_root=False, ordering=name)
        ab.get_move(state)
        assert (ab.order_evals > 0) == expect_cost, name


# ---------------------------------------------------------------------------
# 4. Reproducibility and strength
# ---------------------------------------------------------------------------
def test_same_seed_same_move_with_ordering():
    state = State()
    a = AlphaBetaPlayer(depth=4, seed=9, ordering="heuristic").get_move(state)
    b = AlphaBetaPlayer(depth=4, seed=9, ordering="heuristic").get_move(state)
    assert a == b


def test_ordered_alphabeta_beats_random():
    ab = AlphaBetaPlayer(depth=5, seed=6, ordering="center")
    rand = RandomPlayer(seed=106)
    wins, _ = play_match(ab, rand, 40)
    assert wins >= 30, f"only {wins}/40 wins"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
