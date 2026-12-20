"""
PLAYERS: RANDOM AND MINIMAX
============================

A "player" is any object with one method:

        get_move(state)  ->  a legal move

The game loop (play.py) does not care HOW the player decides. It only asks
for a move. That means we can plug in a random player, a minimax player, and
later alpha-beta players and a human, without changing the game loop at all.

TWO PLAYERS TODAY
  1. RandomPlayer   - picks any legal move. A weak baseline: if our AI cannot
                      beat this, something is badly wrong.
  2. MinimaxPlayer  - looks ahead `depth` moves using the minimax algorithm.
"""

import random
from heuristics import moves_difference


# ---------------------------------------------------------------------------
# RANDOM PLAYER
# ---------------------------------------------------------------------------
class RandomPlayer:

    def __init__(self, seed=None):
        # We give each player its OWN random number generator. Passing a seed
        # makes the player repeatable: the same seed gives the same games.
        # Repeatable experiments are a requirement of your handout
        # ("make the work reproducible").
        self.rng = random.Random(seed)

    def get_move(self, state):
        return self.rng.choice(state.legal_moves())


# ---------------------------------------------------------------------------
# MINIMAX PLAYER
# ---------------------------------------------------------------------------
# THE IDEA OF MINIMAX
#   Imagine you are choosing a move and you assume your opponent is smart and
#   always replies with the move that is WORST for you.
#
#   - On MY turn I pick the move with the HIGHEST score    -> MAX
#   - On THEIR turn they pick the move with the LOWEST score -> MIN
#
#   To score a move, imagine playing it, then imagine every reply, then every
#   reply to that, and so on, until we reach the depth limit. The scores at the
#   bottom are filled in by the heuristic. Then we work back UP the tree:
#   at my turns take the maximum, at their turns take the minimum.
#
#   A tiny example (depth 2, I am MAX):
#
#                    my move?
#                  /          \
#            move A            move B          <- I choose between these
#           /     \            /     \
#         +3      +1         +5      -2        <- opponent chooses below
#
#   If I play A, the opponent picks the smaller one: min(+3, +1) = +1.
#   If I play B, the opponent picks the smaller one: min(+5, -2) = -2.
#   I pick the larger of {+1, -2}, so I play A.
#   Notice move B had the biggest single number (+5), but a smart opponent
#   would never allow it. Minimax protects me from that mistake.
#
# THE TERMINAL SCORE
#   If a game is OVER during the search, we do not need a guess, we know the
#   result: a win is very good and a loss is very bad. WIN is a huge number so
#   it always beats any heuristic score.

WIN = 1000


class MinimaxPlayer:

    def __init__(self, depth=3, heuristic=moves_difference, seed=None):
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.depth = depth
        self.heuristic = heuristic
        self.rng = random.Random(seed)

        # Counts how many positions the search looked at during the last move.
        # Today it is only for curiosity. On Day 3 we will compare this number
        # between minimax and alpha-beta, which is a key result for your report.
        self.nodes = 0

    # -----------------------------------------------------------------------
    # CHOOSING A MOVE (the "root" of the search)
    # -----------------------------------------------------------------------
    def get_move(self, state):
        self.nodes = 0

        # Remember WHICH player we are. Every score in the search is from this
        # player's point of view.
        me = state.turn

        best_value = float("-inf")
        best_moves = []

        for move in state.legal_moves():
            # Imagine playing the move, then ask what the position is worth
            # after `depth - 1` more levels of search. (We already used one
            # level by making this move.)
            child = state.apply_move(move)
            value = self._minimax(child, self.depth - 1, me)

            if value > best_value:
                best_value = value
                best_moves = [move]
            elif value == best_value:
                best_moves.append(move)

        # Several moves can tie for the best score. Picking among them at
        # random makes games vary (important for a tournament), while still
        # being repeatable when a seed is given.
        return self.rng.choice(best_moves)

    # -----------------------------------------------------------------------
    # THE MINIMAX FUNCTION (it calls itself: this is "recursion")
    # -----------------------------------------------------------------------
    # Arguments:
    #   state - the position to score
    #   depth - how many more levels we are still allowed to look ahead
    #   me    - the player (0 or 1) whose point of view we score from
    #
    # Returns: a number, the value of `state` for player `me`.
    #
    # A recursive function always has two parts:
    #   BASE CASES: situations where it answers directly (game over, or out
    #               of depth). These stop the recursion.
    #   RECURSIVE CASE: otherwise it calls itself on every child position and
    #               combines the answers.
    def _minimax(self, state, depth, me):
        self.nodes += 1

        moves = state.legal_moves()

        # BASE CASE 1: the player to move has no moves, so the game is over
        # and that player LOSES.
        #
        # We add `depth` to the size of the score so the bot prefers FAST wins
        # and SLOW losses. `depth` is how much search budget is LEFT, so a
        # large `depth` means this happened early in the line of play.
        #   - Quick win  (large depth) -> bigger positive score
        #   - Quick loss (large depth) -> bigger negative score
        # Without this, a bot that sees a win in 1 move and a win in 5 moves
        # would treat them as equal and might wander around forever.
        if not moves:
            if state.turn == me:
                return -(WIN + depth)      # I am stuck: I lose
            return WIN + depth             # the opponent is stuck: I win

        # BASE CASE 2: we reached the depth limit. We can't look further, so
        # we GUESS using the heuristic.
        if depth == 0:
            return self.heuristic(state, me)

        # RECURSIVE CASE: score every child position.
        values = [self._minimax(state.apply_move(move), depth - 1, me)
                  for move in moves]

        # If it is MY turn in this position, I choose the best (max) for me.
        # If it is THEIR turn, they choose the worst (min) for me.
        if state.turn == me:
            return max(values)
        return min(values)


# ---------------------------------------------------------------------------
# GREEDY PLAYER (baseline with NO lookahead)
# ---------------------------------------------------------------------------
class GreedyPlayer:
    """
    Looks exactly one move ahead: plays the move whose resulting position has
    the best heuristic score for itself. It is a baseline that shows how much
    deeper search adds on top of the heuristic alone.
    """

    def __init__(self, heuristic=moves_difference, seed=None):
        self.heuristic = heuristic
        self.rng = random.Random(seed)
        self.nodes = 0

    def get_move(self, state):
        me = state.turn
        best_value = float("-inf")
        best_moves = []
        self.nodes = 0
        for move in state.legal_moves():
            child = state.apply_move(move)
            self.nodes += 1
            # If the opponent has no move after mine, I have won outright.
            value = WIN if child.is_terminal() else self.heuristic(child, me)
            if value > best_value:
                best_value, best_moves = value, [move]
            elif value == best_value:
                best_moves.append(move)
        return self.rng.choice(best_moves)
