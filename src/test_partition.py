"""
TESTS: PARTITION DETECTION AND ITERATIVE DEEPENING
===================================================

The key test checks partition detection against a brute-force solver. If the
fast shortcut ("compare longest walks") ever disagrees with exhaustive search,
the shortcut is wrong. Exhaustive search is only feasible on small endgames,
so we test on positions with few free squares.

Run with:   python test_partition.py
"""
import random
import time

from isolation import State
from partition import (reachable_region, longest_path_length, partition_result)
from players import WIN
from alphabeta import AlphaBetaPlayer
from iterative import IterativeDeepeningPlayer


def exact_mover_wins(state, memo=None):
    """Brute force: does the player to move win with perfect play?"""
    if memo is None:
        memo = {}
    key = (state.blocked, state.positions, state.turn)
    if key in memo:
        return memo[key]
    moves = state.legal_moves()
    if not moves:
        result = False                      # no move: the mover loses
    else:
        # The mover wins if some move leaves the opponent in a losing position.
        result = any(not exact_mover_wins(state.apply_move(m), memo) for m in moves)
    memo[key] = result
    return result


def endgame_positions(n, seed, max_free):
    """Random positions reached by random play with at most max_free free squares."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s = State()
        while not s.is_terminal():
            free = s.size * s.size - 2 - len(s.blocked)
            if free <= max_free:
                out.append(s)
                break
            s = s.apply_move(rng.choice(s.legal_moves()))
    return out


# ---------------------------------------------------------------------------
def test_region_excludes_blocked_and_occupied_squares():
    state = State(blocked=frozenset({(1, 2)}), positions=((0, 0), (2, 1)))
    region = reachable_region(state, 0)
    assert (1, 2) not in region          # blocked
    assert (2, 1) not in region          # the opponent stands there
    assert (0, 0) not in region          # my own square is not "free"


def test_longest_path_on_a_simple_chain():
    # Region of three squares in a knight chain: (0,0) -> (1,2) -> (2,0)
    region = {(1, 2), (2, 0)}
    assert longest_path_length(region, (0, 0), 7) == 2


def test_longest_path_of_an_empty_region_is_zero():
    assert longest_path_length(set(), (0, 0), 7) == 0


def test_open_board_is_not_partitioned():
    assert partition_result(State()) is None


def test_partitioned_position_is_detected():
    # Block every square except a tiny pocket for each player, built by hand.
    all_squares = {(r, c) for r in range(7) for c in range(7)}
    pocket_a = {(0, 0), (1, 2)}                  # player 1 stands on (0,0)
    pocket_b = {(6, 6), (5, 4)}                  # player 2 stands on (6,6)
    blocked = frozenset(all_squares - pocket_a - pocket_b)
    state = State(blocked=blocked, positions=((0, 0), (6, 6)), turn=0)
    result = partition_result(state)
    assert result is not None
    assert result.mover_moves == 1 and result.other_moves == 1
    assert result.mover_wins is False            # equal walks: the mover loses


def test_partition_verdict_matches_exhaustive_search():
    checked = 0
    for state in endgame_positions(400, seed=3, max_free=16):
        result = partition_result(state)
        if result is None:
            continue
        assert result.mover_wins == exact_mover_wins(state), state
        checked += 1
    assert checked >= 20, f"only {checked} partitioned positions were checked"


def test_alphabeta_with_partition_still_picks_winning_moves():
    # In endgames where brute force says the mover wins, an agent with
    # partition detection and enough depth must pick a move that keeps the win.
    tested = 0
    for state in endgame_positions(150, seed=9, max_free=14):
        if state.is_terminal() or not exact_mover_wins(state):
            continue
        move = AlphaBetaPlayer(depth=14, seed=1, ordering="center",
                               partition=True).get_move(state)
        assert not exact_mover_wins(state.apply_move(move)), (state, move)
        tested += 1
    assert tested >= 10


def test_partition_flag_off_gives_zero_hits():
    ab = AlphaBetaPlayer(depth=4, seed=0, partition=False)
    ab.get_move(State())
    assert ab.partition_hits == 0


# ---- iterative deepening ----------------------------------------------------
def test_iterative_returns_a_legal_move_and_reports_depth():
    state = State()
    player = IterativeDeepeningPlayer(time_limit=0.02, seed=1)
    move = player.get_move(state)
    assert move in state.legal_moves()
    assert player.depth_reached >= 1


def test_iterative_respects_the_time_limit():
    # Allow generous slack (3x + 30 ms) so slow machines do not fail the test.
    limit = 0.03
    player = IterativeDeepeningPlayer(time_limit=limit, seed=2)
    state = State()
    worst = 0.0
    for _ in range(12):
        if state.is_terminal():
            break
        t = time.perf_counter()
        move = player.get_move(state)
        worst = max(worst, time.perf_counter() - t)
        state = state.apply_move(move)
        if not state.is_terminal():
            state = state.apply_move(random.Random(5).choice(state.legal_moves()))
    assert worst < 3 * limit + 0.03, worst


def test_more_time_means_more_depth():
    state = State()
    quick = IterativeDeepeningPlayer(time_limit=0.002, seed=1)
    slow = IterativeDeepeningPlayer(time_limit=0.1, seed=1)
    quick.get_move(state)
    slow.get_move(state)
    assert slow.depth_reached > quick.depth_reached


def test_iterative_takes_an_immediate_win():
    state = State(blocked=frozenset({(1, 2)}), positions=((4, 2), (0, 0)), turn=0)
    assert IterativeDeepeningPlayer(time_limit=0.05, seed=1).get_move(state) == (2, 1)


def test_iterative_stops_deepening_when_the_result_is_proven():
    state = State(blocked=frozenset({(1, 2)}), positions=((4, 2), (0, 0)), turn=0)
    player = IterativeDeepeningPlayer(time_limit=1.0, max_depth=14, seed=1)
    player.get_move(state)
    assert abs(player.last_value) >= WIN
    assert player.depth_reached <= 2            # found the win at once, no need to go on


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
