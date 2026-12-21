"""
HEURISTICS (evaluation functions)
==================================

WHAT IS A HEURISTIC / EVALUATION FUNCTION?
  Minimax cannot search the whole game: there are far too many positions. So it
  searches a few moves ahead (the "depth limit") and then has to STOP, even
  though the game is not over. At that point it needs a way to answer:

        "Is this position good or bad for me?"

  An evaluation function answers that question with a NUMBER:
      big positive number  -> good for me
      big negative number  -> bad for me
      around zero          -> about equal

  It is a guess, an educated one. A better guess means a smarter bot. Your
  project's tournament (Day 6) compares several of these. Today we write the
  classic first one.

THE "MOVES DIFFERENCE" HEURISTIC
  Idea: in Isolation, having more moves available than your opponent is good,
  because the player who runs out of moves loses. So:

        score = (my number of legal moves) - (opponent's number of legal moves)

  Example: I can jump to 6 squares and my opponent only to 2.  Score = 6 - 2 = +4.
"""

import math

from isolation import State


def count_moves(state, player):
    """
    How many legal moves would `player` (0 or 1) have in this position?

    `legal_moves()` only answers for the player whose TURN it is. To ask about
    the other player, we build a copy of the state with the turn switched.
    We are allowed to do that because states are immutable: we create a new
    State object and the original is untouched.

    The copy keeps the same blocked squares and the same piece positions, so
    the other player's piece still counts as "occupied" correctly.
    """
    if state.turn == player:
        return len(state.legal_moves())

    switched = State(state.size, state.blocked, state.positions, player)
    return len(switched.legal_moves())


def moves_difference(state, player):
    """
    Score the position from the point of view of `player` (0 or 1).

    WHY THE `player` ARGUMENT?
      A position that is good for Player 1 is bad for Player 2. The same board
      gets a different score depending on who is asking. Minimax always scores
      from the point of view of the player who is choosing a move (the "me"
      player), so we pass that player in.
    """
    my_moves = count_moves(state, player)
    opponent_moves = count_moves(state, 1 - player)
    return my_moves - opponent_moves


# ---------------------------------------------------------------------------
# FINAL PROJECT: THE OTHER HEURISTICS (H2, H3, H4)
# ---------------------------------------------------------------------------
# All heuristics share one signature, heuristic(state, player) -> number, so
# they can be swapped freely in any search.
#
# NOTE: H1 and H3 are zero-sum (the score for player 0 is exactly minus the
# score for player 1). H2 and H4 are NOT, because they weight the opponent's
# mobility more heavily than their own. That is fine: minimax always scores a
# position from ONE player's point of view (the player choosing the move), so
# it never needs the two scores to cancel.

def centrality(state, player):
    """
    How close `player`'s piece is to the centre of the board.
    0 in a corner, largest in the middle. A piece near the middle can jump in
    more directions, so it usually keeps more options for longer.
    """
    row, col = state.positions[player]
    middle = (state.size - 1) / 2
    farthest = math.hypot(middle, middle)           # distance centre -> corner
    return farthest - math.hypot(row - middle, col - middle)


def aggressive(state, player):
    """
    H2: own moves minus TWICE the opponent's moves.
    Punishes the opponent's mobility harder than H1, so it prefers positions
    that squeeze the opponent. The factor 2 is a design choice.
    """
    return count_moves(state, player) - 2 * count_moves(state, 1 - player)


def moves_and_center(state, player):
    """
    H3: H1 plus a bonus for being more central than the opponent.
    The 0.5 weight is a design choice.
    """
    base = count_moves(state, player) - count_moves(state, 1 - player)
    return base + 0.5 * (centrality(state, player) - centrality(state, 1 - player))


def make_combined(w_own=1.0, w_opp=1.0, w_center=0.0):
    """
    Build a weighted heuristic:
        w_own * (my moves) - w_opp * (opponent moves)
        + w_center * (my centrality - opponent centrality)
    H1, H2 and H3 are special cases (weights 1/1/0, 1/2/0, 1/1/0.5).
    H4 uses weights found by tune_h4.py (practice games vs H1).
    """
    def combined(state, player):
        return (w_own * count_moves(state, player)
                - w_opp * count_moves(state, 1 - player)
                + w_center * (centrality(state, player)
                              - centrality(state, 1 - player)))
    return combined


# Weights chosen by tune_h4.py (see results/h4_tuning.csv).
H4_WEIGHTS = dict(w_own=1.0, w_opp=2.5, w_center=1.0)
combined_h4 = make_combined(**H4_WEIGHTS)

HEURISTICS = {
    "H1": moves_difference,
    "H2": aggressive,
    "H3": moves_and_center,
    "H4": combined_h4,
}
