"""
MOVE ORDERING
==============

WHY ORDER MATTERS
  Alpha-beta gives the same answer whatever order it examines moves in, but the
  AMOUNT OF WORK depends hugely on that order.

  Remember how a cutoff happens: we find a move that is "good enough" to prove
  the rest of the siblings don't matter. If we try the BEST move first, the
  cutoff happens immediately and all the other moves are skipped. If we try the
  WORST move first, we learn nothing useful and must examine the rest.

      good order  ->  early cutoffs  ->  few nodes
      bad order   ->  late cutoffs   ->  many nodes (close to plain minimax)

  In the best case alpha-beta examines about b^(d/2) nodes instead of b^d, which
  means it can search TWICE as deep in the same time.

THE CATCH
  We do not know which move is best before searching. We can only GUESS cheaply.
  A good ordering function must be:
      1. cheap (or the saving is eaten by the cost of ordering), and
      2. a decent predictor of which moves will turn out strong.

FOUR ORDERINGS WE COMPARE
  none       moves in the order the engine generated them (baseline)
  center     squares nearest the board center first (free to compute)
  heuristic  moves ranked by the evaluation of the resulting position, best
             first (costs one heuristic evaluation per move)
  worst      the REVERSE of heuristic ordering. Not something you would use. It
             is a control experiment that shows how bad a bad order can be, so
             we can tell how much a good order really helps.

All functions have the same signature so they can be swapped freely:

        order_xxx(state, moves, heuristic)  ->  a new list of the same moves
"""


def order_none(state, moves, heuristic):
    # list(...) makes a copy, so we never change the caller's list by accident.
    return list(moves)


def order_center(state, moves, heuristic):
    """
    Nearest to the center first.

    Why guess this? A piece near the middle of the board can jump in more
    directions, so it tends to keep more options. Corner squares have only 2
    exits and are dangerous.

    We compare squared distance to the board center. Using the SQUARED distance
    avoids a square root and gives the same ordering.
    """
    middle = (state.size - 1) / 2

    def distance_squared(move):
        row, col = move
        return (row - middle) ** 2 + (col - middle) ** 2

    # sorted() is STABLE: moves with equal keys keep their original relative
    # order. That keeps results reproducible.
    return sorted(moves, key=distance_squared)


def _score_for_mover(state, move, heuristic):
    """
    Score of the position after `move`, from the point of view of the player
    who is about to make that move.

    At a MAX node that is "me", so good-for-me moves come first. At a MIN node
    the mover is the OPPONENT, so we put the moves that are best for them first.
    Those are exactly the moves most likely to cause a cutoff at a MIN node.
    """
    child = state.apply_move(move)
    return heuristic(child, state.turn)


def order_heuristic(state, moves, heuristic):
    """Best-looking move first (highest heuristic score for the mover)."""
    return sorted(moves,
                  key=lambda m: _score_for_mover(state, m, heuristic),
                  reverse=True)


def order_worst(state, moves, heuristic):
    """Control experiment: the worst-looking move first."""
    return sorted(moves,
                  key=lambda m: _score_for_mover(state, m, heuristic))


# A dictionary lets us choose an ordering by NAME, for example
# AlphaBetaPlayer(ordering="center").
ORDERINGS = {
    "none": order_none,
    "center": order_center,
    "heuristic": order_heuristic,
    "worst": order_worst,
}

# Orderings that call the heuristic once per move. We count those calls
# separately, because they are real work that "nodes explored" does not show.
HEURISTIC_ORDERINGS = {"heuristic", "worst"}
