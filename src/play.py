"""
PLAY: THE GAME LOOP AND MATCHES
================================

Day 1 had a loop where humans typed moves. Here the same loop asks PLAYER
OBJECTS for moves, so any two players can be matched against each other.

WHAT THIS FILE GIVES YOU
  play_game(p0, p1)            play one game, return the winner (0 or 1)
  play_match(a, b, n_games)    play many games, swapping who moves first
  main()                       a demo: minimax at depths 1-4 vs a random player

HOW TO RUN
  python play.py             run the demo table
  python play.py --watch     also print one full game move by move
"""

import random
import sys
import time

from isolation import State
from players import RandomPlayer, MinimaxPlayer


def random_opening(rng, plies):
    """
    A list of `plies` random legal moves from the start position.

    WHY OPENINGS? Deterministic agents would play the SAME game every time,
    so 100 games would really be one game repeated 100 times. A short random
    opening makes the games differ, so win rates mean something.
    """
    state = State()
    moves = []
    for _ in range(plies):
        if state.is_terminal():
            break
        move = rng.choice(state.legal_moves())
        moves.append(move)
        state = state.apply_move(move)
    return moves


def play_game(first, second, verbose=False, opening=()):
    """
    Play one game. `first` moves first (as player index 0), `second` moves
    second (index 1). Returns the index of the winner, 0 or 1.

    `opening` is a list of moves played automatically before the agents take
    over (see random_opening).
    """
    players = (first, second)
    state = State()
    for move in opening:
        state = state.apply_move(move)

    if verbose:
        print(state)

    while not state.is_terminal():
        # state.turn is 0 or 1, so it picks whose get_move() to call.
        move = players[state.turn].get_move(state)
        state = state.apply_move(move)

        if verbose:
            print(f"\nPlayer {1 - state.turn + 1} moved to {move}")
            print(state)

    return state.winner()


def play_match(player_a, player_b, n_games, opening_plies=0, opening_seed=0):
    """
    Play n_games games between player_a and player_b.

    FAIRNESS 1: moving first may be an advantage. So the players swap sides
    every other game: in even games A moves first, in odd games B moves first.

    FAIRNESS 2 (paired openings): with opening_plies > 0, both games of a pair
    start from the SAME random opening position, with the sides swapped. Any
    luck in the opening then cancels out between the two games.

    Returns (wins_a, wins_b).
    """
    wins_a = 0
    wins_b = 0
    opening = ()

    for game in range(n_games):
        if game % 2 == 0 and opening_plies > 0:
            rng = random.Random(opening_seed * 1_000_003 + game // 2)
            opening = random_opening(rng, opening_plies)

        if game % 2 == 0:
            winner = play_game(player_a, player_b, opening=opening)
            a_won = (winner == 0)       # A was player index 0
        else:
            winner = play_game(player_b, player_a, opening=opening)
            a_won = (winner == 1)       # A was player index 1

        if a_won:
            wins_a += 1
        else:
            wins_b += 1

    return wins_a, wins_b


def main():
    N_GAMES = 40

    print(f"Minimax (moves-difference heuristic) vs Random, {N_GAMES} games each\n")
    print(f"{'depth':>5} | {'minimax wins':>12} | {'random wins':>11} | "
          f"{'avg nodes/move':>14} | {'seconds':>7}")
    print("-" * 62)

    for depth in (1, 2, 3, 4):
        # Fixed seeds keep the experiment reproducible.
        minimax = MinimaxPlayer(depth=depth, seed=depth)
        rand = RandomPlayer(seed=100 + depth)

        # We wrap minimax so we can add up its node counts across all moves.
        # (A tiny "wrapper" object that forwards get_move and keeps a tally.)
        class Counting:
            def __init__(self, inner):
                self.inner = inner
                self.total_nodes = 0
                self.moves = 0

            def get_move(self, state):
                move = self.inner.get_move(state)
                self.total_nodes += self.inner.nodes
                self.moves += 1
                return move

        counted = Counting(minimax)

        start = time.time()
        wins_m, wins_r = play_match(counted, rand, N_GAMES)
        elapsed = time.time() - start

        avg_nodes = counted.total_nodes / counted.moves
        print(f"{depth:>5} | {wins_m:>12} | {wins_r:>11} | "
              f"{avg_nodes:>14.0f} | {elapsed:>7.1f}")

    if "--watch" in sys.argv:
        print("\n--- One game: minimax (depth 3) as Player 1 vs random ---\n")
        play_game(MinimaxPlayer(depth=3, seed=1), RandomPlayer(seed=5),
                  verbose=True)


if __name__ == "__main__":
    main()
