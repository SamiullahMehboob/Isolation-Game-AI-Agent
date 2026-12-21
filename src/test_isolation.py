"""
TESTS FOR THE DAY 1 ENGINE
===========================

WHY TESTS?
  A test is a tiny program that checks one fact about your code. If the code is
  right, the test stays silent. If it is wrong, the test stops with an error.

  The handout says code must be "properly organized, readable, and executable",
  and your viva may ask you to modify something. Tests let you change code
  without fear: run them again, and if they still pass, you did not break the
  rules of the game.

HOW TO RUN
  python test_isolation.py
  (or, if you have pytest installed:  pytest test_isolation.py)

HOW TO READ A TEST
  Each test follows the same three steps:
    1. ARRANGE: build a small situation (a State with pieces where we want).
    2. ACT:     call the function we are testing.
    3. ASSERT:  check the result. "assert X == Y" crashes if X is not Y.
"""

import random
from isolation import State


def test_center_square_has_eight_moves():
    # A knight in the middle of an empty 7x7 board can jump 8 ways.
    # We put player 1 at the center (3, 3) and the opponent far away.
    state = State(positions=((3, 3), (6, 6)))
    assert len(state.legal_moves()) == 8


def test_corner_has_only_two_moves():
    # In the top-left corner, most jumps fall off the board.
    # Only (1, 2) and (2, 1) stay on the board.
    state = State(positions=((0, 0), (6, 6)))
    assert sorted(state.legal_moves()) == [(1, 2), (2, 1)]


def test_blocked_squares_are_not_legal():
    # Block one of the two corner targets; only the other should remain.
    state = State(blocked=frozenset({(1, 2)}), positions=((0, 0), (6, 6)))
    assert state.legal_moves() == [(2, 1)]


def test_cannot_land_on_the_opponent():
    # Put the opponent on (2, 1), one of the corner targets.
    state = State(positions=((0, 0), (2, 1)))
    assert state.legal_moves() == [(1, 2)]


def test_apply_move_blocks_the_old_square_and_flips_the_turn():
    state = State(positions=((0, 0), (6, 6)))
    new_state = state.apply_move((1, 2))

    assert new_state.positions[0] == (1, 2)       # the piece moved
    assert (0, 0) in new_state.blocked            # the old square is blocked
    assert new_state.turn == 1                    # now it is player 2's turn


def test_apply_move_does_not_change_the_old_state():
    # This is the "immutable states" promise. Minimax relies on it.
    state = State(positions=((0, 0), (6, 6)))
    state.apply_move((1, 2))

    assert state.positions[0] == (0, 0)
    assert state.blocked == frozenset()
    assert state.turn == 0


def test_illegal_move_raises_an_error():
    state = State(positions=((0, 0), (6, 6)))
    try:
        state.apply_move((3, 3))                  # not a knight jump away
    except ValueError:
        return                                    # good, it complained
    raise AssertionError("an illegal move was accepted")


def test_trapped_player_loses():
    # Player 1 is in the corner and both landing squares are blocked, so it
    # is player 1's turn with no moves: the game is over and player 2 wins.
    state = State(blocked=frozenset({(1, 2), (2, 1)}),
                  positions=((0, 0), (6, 6)), turn=0)
    assert state.is_terminal()
    assert state.winner() == 1                    # index 1 = player 2


def test_game_not_over_when_moves_exist():
    state = State()
    assert not state.is_terminal()
    assert state.winner() is None


def test_start_position_is_symmetric():
    # Both players should have the same number of moves at the start,
    # otherwise the game would be unfair.
    state = State()
    other = State(turn=1)
    assert len(state.legal_moves()) == len(other.legal_moves())


def test_random_games_always_finish():
    # Play 200 games where both players pick random legal moves. Every game
    # must end, within at most 49 moves (the board has 49 squares), with a
    # winner. This catches many hidden bugs at once.
    random.seed(0)
    for _ in range(200):
        state = State()
        moves_played = 0
        while not state.is_terminal():
            state = state.apply_move(random.choice(state.legal_moves()))
            moves_played += 1
            assert moves_played <= 49
        assert state.winner() in (0, 1)


if __name__ == "__main__":
    # Find every function whose name starts with "test_" and run it.
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
