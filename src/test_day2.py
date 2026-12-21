"""
TESTS FOR DAY 2: heuristic, players, minimax
=============================================

Same style as Day 1: ARRANGE a situation, ACT, ASSERT the result.
Run with:   python test_day2.py
"""

from isolation import State
from heuristics import count_moves, moves_difference
from players import RandomPlayer, MinimaxPlayer, WIN
from play import play_game, play_match


def test_start_position_scores_zero():
    # The start is symmetric, so neither player is ahead.
    state = State()
    assert moves_difference(state, 0) == 0
    assert moves_difference(state, 1) == 0


def test_count_moves_works_for_either_player():
    # Player 1 in the center (8 moves), player 2 in a corner (2 moves).
    state = State(positions=((3, 3), (0, 0)))
    assert count_moves(state, 0) == 8
    assert count_moves(state, 1) == 2


def test_moves_difference_is_zero_sum():
    # What is good for one player is exactly as bad for the other.
    state = State(positions=((3, 3), (0, 0)))
    assert moves_difference(state, 0) == 6      # 8 - 2
    assert moves_difference(state, 1) == -6     # 2 - 8


def test_random_player_returns_legal_moves():
    player = RandomPlayer(seed=1)
    state = State()
    for _ in range(20):
        assert player.get_move(state) in state.legal_moves()


def test_minimax_returns_legal_moves():
    state = State()
    for depth in (1, 2, 3):
        move = MinimaxPlayer(depth=depth, seed=1).get_move(state)
        assert move in state.legal_moves()


def test_minimax_takes_an_immediate_win():
    # The opponent (player 2) sits in the corner (0, 0). One of its two exits,
    # (1, 2), is blocked. If I jump to (2, 1) I take its last exit and it has
    # no moves, so I win at once. Minimax must find that move at any depth.
    state = State(blocked=frozenset({(1, 2)}),
                  positions=((4, 2), (0, 0)), turn=0)
    for depth in (1, 2, 3):
        assert MinimaxPlayer(depth=depth, seed=1).get_move(state) == (2, 1)


def test_depth_one_matches_the_heuristic():
    # With depth 1, minimax is simply "pick the move whose resulting position
    # has the best heuristic score". We check that by brute force.
    state = State(positions=((3, 3), (1, 1)))
    me = state.turn

    best_value = max(moves_difference(state.apply_move(m), me)
                     for m in state.legal_moves())
    best_moves = [m for m in state.legal_moves()
                  if moves_difference(state.apply_move(m), me) == best_value]

    # Terminal positions are scored differently (WIN), so only compare when no
    # move wins the game outright.
    if all(not state.apply_move(m).is_terminal() for m in state.legal_moves()):
        assert MinimaxPlayer(depth=1, seed=1).get_move(state) in best_moves


def test_minimax_does_not_change_the_state():
    state = State()
    before = (state.blocked, state.positions, state.turn)
    MinimaxPlayer(depth=3, seed=1).get_move(state)
    assert (state.blocked, state.positions, state.turn) == before


def test_node_counter_grows_with_depth():
    state = State()
    counts = []
    for depth in (1, 2, 3):
        player = MinimaxPlayer(depth=depth, seed=1)
        player.get_move(state)
        counts.append(player.nodes)
    assert counts[0] < counts[1] < counts[2]


def test_play_game_returns_a_valid_winner():
    winner = play_game(RandomPlayer(seed=1), RandomPlayer(seed=2))
    assert winner in (0, 1)


def test_play_match_counts_every_game():
    wins_a, wins_b = play_match(RandomPlayer(seed=1), RandomPlayer(seed=2), 10)
    assert wins_a + wins_b == 10


def test_minimax_beats_random():
    # The big test: a depth-3 minimax player should win clearly more than it
    # loses against a random player. We ask for at least 30 wins out of 40.
    minimax = MinimaxPlayer(depth=3, seed=3)
    rand = RandomPlayer(seed=103)
    wins_minimax, _ = play_match(minimax, rand, 40)
    assert wins_minimax >= 30, f"only {wins_minimax}/40 wins"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
