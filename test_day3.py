"""
TESTS FOR DAY 3: ALPHA-BETA PRUNING
====================================

The most important test today: alpha-beta must choose a move that is JUST AS
GOOD as the move minimax chooses. "Just as good" means equal minimax value.
(Two different moves can have the same value; either is a correct choice.)

Run with:   python test_day3.py
"""

import random

from isolation import State
from players import MinimaxPlayer, RandomPlayer
from alphabeta import AlphaBetaPlayer
from play import play_match


def random_positions(n, seed, max_plies=20):
    """n non-terminal positions reached by random play (reproducible)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        state = State()
        for _ in range(rng.randint(0, max_plies)):
            if state.is_terminal():
                break
            state = state.apply_move(rng.choice(state.legal_moves()))
        if not state.is_terminal():
            out.append(state)
    return out


def minimax_values(state, depth):
    """Dictionary {move: minimax value} for every root move."""
    mm = MinimaxPlayer(depth=depth, seed=0)
    me = state.turn
    return {m: mm._minimax(state.apply_move(m), depth - 1, me)
            for m in state.legal_moves()}


def test_alphabeta_returns_legal_moves():
    state = State()
    for depth in (1, 2, 3):
        move = AlphaBetaPlayer(depth=depth, seed=1).get_move(state)
        assert move in state.legal_moves()


def test_alphabeta_value_equals_minimax_value():
    # 150 random positions x depths 1 to 4: the value alpha-beta reports for
    # its chosen move must equal the best value minimax finds.
    for state in random_positions(150, seed=11):
        for depth in (1, 2, 3, 4):
            values = minimax_values(state, depth)
            ab = AlphaBetaPlayer(depth=depth, seed=0, shuffle_root=False)
            ab.get_move(state)
            assert ab.last_value == max(values.values())


def test_alphabeta_chosen_move_is_a_minimax_best_move():
    # Stronger form: the move itself, evaluated by plain minimax, must be one
    # of the best moves. This catches a bug where the value is right but the
    # wrong move is returned.
    for state in random_positions(100, seed=22):
        for depth in (2, 3):
            values = minimax_values(state, depth)
            ab = AlphaBetaPlayer(depth=depth, seed=3)       # shuffled root
            move = ab.get_move(state)
            assert values[move] == max(values.values())


def test_alphabeta_never_examines_more_nodes_than_minimax():
    for state in random_positions(60, seed=33):
        for depth in (2, 3, 4):
            mm = MinimaxPlayer(depth=depth, seed=0)
            ab = AlphaBetaPlayer(depth=depth, seed=0, shuffle_root=False)
            mm.get_move(state)
            ab.get_move(state)
            assert ab.nodes <= mm.nodes


def test_alphabeta_prunes_at_depth_four():
    # At depth 4, pruning must save a clear share of the work overall.
    total_mm = total_ab = 0
    for state in random_positions(40, seed=44):
        mm = MinimaxPlayer(depth=4, seed=0)
        ab = AlphaBetaPlayer(depth=4, seed=0, shuffle_root=False)
        mm.get_move(state)
        ab.get_move(state)
        total_mm += mm.nodes
        total_ab += ab.nodes
    assert total_ab < 0.6 * total_mm


def test_alphabeta_counts_cutoffs():
    state = State()
    ab = AlphaBetaPlayer(depth=4, seed=0, shuffle_root=False)
    ab.get_move(state)
    assert ab.cutoffs > 0


def test_depth_one_has_no_pruning():
    # With depth 1 there is nothing below the root to prune.
    state = State()
    mm = MinimaxPlayer(depth=1, seed=0)
    ab = AlphaBetaPlayer(depth=1, seed=0, shuffle_root=False)
    mm.get_move(state)
    ab.get_move(state)
    assert ab.nodes == mm.nodes
    assert ab.cutoffs == 0


def test_alphabeta_takes_an_immediate_win():
    # Same situation as the Day 2 test: jumping to (2, 1) traps the opponent.
    state = State(blocked=frozenset({(1, 2)}),
                  positions=((4, 2), (0, 0)), turn=0)
    for depth in (1, 2, 3):
        assert AlphaBetaPlayer(depth=depth, seed=1).get_move(state) == (2, 1)


def test_alphabeta_does_not_change_the_state():
    state = State()
    before = (state.blocked, state.positions, state.turn)
    AlphaBetaPlayer(depth=3, seed=1).get_move(state)
    assert (state.blocked, state.positions, state.turn) == before


def test_same_seed_gives_same_move():
    # Reproducibility: the handout asks for it.
    state = State()
    a = AlphaBetaPlayer(depth=3, seed=7).get_move(state)
    b = AlphaBetaPlayer(depth=3, seed=7).get_move(state)
    assert a == b


def test_alphabeta_beats_random():
    ab = AlphaBetaPlayer(depth=4, seed=5)
    rand = RandomPlayer(seed=105)
    wins, _ = play_match(ab, rand, 40)
    assert wins >= 30, f"only {wins}/40 wins"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
