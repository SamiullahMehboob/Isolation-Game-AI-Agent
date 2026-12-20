"""
ALPHA-BETA PRUNING
===================

THE PROBLEM WITH MINIMAX
  Minimax looks at EVERY position down to the depth limit. The number of
  positions grows by a factor of about "branching factor" at each level, so
  adding one level of depth multiplies the work. We measured this on Day 2:
  roughly 3-4x more nodes for every extra level.

THE KEY INSIGHT
  Some branches of the search tree can never change the final decision, so
  there is no need to look inside them. Here is a tiny example.

  I am MAX and I am choosing between move A and move B.

      I looked at move A. The opponent's best reply to it gives me  +3.
      So move A is worth +3. That is my guaranteed score so far.

      Now I start examining move B. The opponent's FIRST reply to B gives me +1.
      The opponent can choose that reply, so move B is worth AT MOST +1 to me.
      +1 is already worse than the +3 I have from move A.

      So I can STOP looking at the opponent's other replies to B. Whatever they
      are, B cannot beat A. Skipping them is called a CUTOFF (or "pruning").

  The result is exactly the same as minimax, only reached with less work.

ALPHA AND BETA (the two numbers we carry down the tree)
  alpha = the best score MAX is already guaranteed somewhere higher up the tree
  beta  = the best score MIN is already guaranteed somewhere higher up the tree

  So alpha only ever goes UP and beta only ever goes DOWN. The window
  (alpha, beta) shrinks as we learn more.

  PRUNING RULE:   if alpha >= beta, stop examining this node's other moves.
  Meaning: MAX already has a way to get at least alpha, MIN already has a way
  to hold MAX to at most beta, and beta <= alpha. So a rational opponent would
  never allow this branch to be reached. Nothing in it matters.

  IMPORTANT GUARANTEE: alpha-beta returns the SAME value as minimax. Pruning
  never changes the decision. It only avoids wasted work. We prove this by
  testing against minimax in test_day3.py.

HOW MUCH CAN IT SAVE?
  It depends on the ORDER in which moves are examined. If good moves are tried
  first, cutoffs happen early and a lot is pruned. If bad moves come first,
  little is pruned. In the best case the work drops from about b^d to about
  b^(d/2). Day 4 is all about improving the move order.
"""

import random
import time

from heuristics import moves_difference
from players import WIN
from ordering import ORDERINGS, HEURISTIC_ORDERINGS
from partition import partition_result

# Partition detection costs more than an ordinary search node, and the exact
# longest-path computation is only affordable on small regions. So we only run
# the check once few free squares remain. (A design choice, not a game rule;
# see the ablation experiment for its effect on speed and strength.)
PARTITION_MAX_FREE = 24


class SearchTimeout(Exception):
    """Raised inside a search when the time limit has passed (used by
    iterative deepening, see iterative.py)."""


class AlphaBetaPlayer:

    def __init__(self, depth=3, heuristic=moves_difference, seed=None,
                 shuffle_root=True, ordering="none", partition=False):
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if ordering not in ORDERINGS:
            raise ValueError(f"unknown ordering {ordering!r}; "
                             f"choose from {sorted(ORDERINGS)}")
        self.depth = depth
        self.heuristic = heuristic
        self.rng = random.Random(seed)

        # DAY 4: the order in which moves are examined. See ordering.py.
        # The default "none" keeps the Day 3 behaviour exactly.
        self.ordering = ordering
        self._order_function = ORDERINGS[ordering]

        # FINAL PROJECT: exact endgame solving when the board has split into
        # separate regions (see partition.py). Off by default.
        self.partition = partition
        self.partition_hits = 0

        # FINAL PROJECT: optional deadline (a time from time.perf_counter()).
        # Used by iterative deepening to stop a search that runs too long.
        self.deadline = None

        # If True, the moves at the ROOT are shuffled (with the seeded random
        # generator) before searching. We want this for tournaments, so that
        # equally good moves are not always chosen in the same order and games
        # vary. For node-count experiments we turn it off so that every run
        # examines moves in exactly the same order.
        self.shuffle_root = shuffle_root

        # Statistics for the last call to get_move():
        self.nodes = 0         # how many positions were examined
        self.cutoffs = 0       # how many times we pruned (alpha >= beta)
        self.order_evals = 0   # extra heuristic calls spent on move ordering
        self.last_value = None # the value of the move we chose

    # -----------------------------------------------------------------------
    # MOVE ORDERING HELPER (Day 4)
    # -----------------------------------------------------------------------
    # Takes the legal moves of a position and returns them in the order we want
    # to search them. We also count how many heuristic evaluations the ordering
    # itself cost, because "nodes examined" alone would hide that cost.
    def _ordered(self, state, moves):
        if self.ordering in HEURISTIC_ORDERINGS:
            self.order_evals += len(moves)
        return self._order_function(state, moves, self.heuristic)

    # -----------------------------------------------------------------------
    # CHOOSING A MOVE (the root of the search)
    # -----------------------------------------------------------------------
    def get_move(self, state):
        self.nodes = 0
        self.cutoffs = 0
        self.order_evals = 0
        self.partition_hits = 0

        me = state.turn

        moves = state.legal_moves()
        if self.shuffle_root:
            self.rng.shuffle(moves)
        # Ordering is applied AFTER shuffling. Sorting is stable, so moves that
        # the ordering considers equal stay in their (random) shuffled order.
        moves = self._ordered(state, moves)

        # At the root we start with the widest possible window:
        # alpha = minus infinity (MAX has no guarantee yet),
        # beta  = plus infinity  (MIN has no guarantee yet).
        alpha = float("-inf")
        beta = float("inf")

        best_value = float("-inf")
        best_move = None

        for move in moves:
            child = state.apply_move(move)
            value = self._alphabeta(child, self.depth - 1, alpha, beta, me)

            # We use ">" (strictly better), not ">=".
            # Once alpha has been raised to the best value found so far, the
            # remaining moves are searched with that alpha. A move that is only
            # EQUAL to the best gets pruned early, so the value we receive for
            # it is just a bound, not its exact value. So we keep the first of
            # several equally good moves. (With shuffle_root=True, "first"
            # varies from game to game.)
            if value > best_value:
                best_value = value
                best_move = move

            # Raise alpha: MAX can now guarantee at least best_value.
            alpha = max(alpha, best_value)

        self.last_value = best_value
        return best_move

    # -----------------------------------------------------------------------
    # THE ALPHA-BETA FUNCTION
    # -----------------------------------------------------------------------
    # It is minimax plus two extra arguments (alpha, beta) and the cutoff test.
    def _alphabeta(self, state, depth, alpha, beta, me):
        self.nodes += 1

        moves = state.legal_moves()

        # BASE CASE 1: game over (same scoring as minimax; see players.py).
        if not moves:
            if state.turn == me:
                return -(WIN + depth)
            return WIN + depth

        # FINAL PROJECT: time check (only matters when a deadline is set). We
        # look at the clock only every 256 nodes because reading it is slow.
        if self.deadline is not None and (self.nodes & 255) == 0:
            if time.perf_counter() > self.deadline:
                raise SearchTimeout

        # FINAL PROJECT: if the two pieces can no longer reach each other, the
        # game is decided exactly by comparing longest walks. This replaces
        # both the heuristic guess and any further search below this node.
        free_squares = state.size * state.size - 2 - len(state.blocked)
        if self.partition and free_squares <= PARTITION_MAX_FREE:
            result = partition_result(state)
            if result is not None:
                self.partition_hits += 1
                i_win = result.mover_wins if state.turn == me else not result.mover_wins
                return (WIN + depth) if i_win else -(WIN + depth)

        # BASE CASE 2: depth limit reached, so use the heuristic guess.
        if depth == 0:
            return self.heuristic(state, me)

        # DAY 4: put the moves in the order we want to search them. We only do
        # this for positions we will actually expand (not at the depth limit),
        # so no ordering work is wasted on leaves.
        moves = self._ordered(state, moves)

        if state.turn == me:
            # ----- MAX NODE: I want the highest value -----------------------
            value = float("-inf")
            for move in moves:
                child_value = self._alphabeta(state.apply_move(move),
                                              depth - 1, alpha, beta, me)
                value = max(value, child_value)

                # MAX can now guarantee at least `value`, so raise alpha.
                alpha = max(alpha, value)

                # CUTOFF: MIN (higher up) can already hold me to `beta` or
                # less elsewhere, and I just found a move worth at least beta.
                # MIN will never let the game come here. Stop looking.
                if alpha >= beta:
                    self.cutoffs += 1
                    break
            return value

        else:
            # ----- MIN NODE: the opponent wants the lowest value ------------
            value = float("inf")
            for move in moves:
                child_value = self._alphabeta(state.apply_move(move),
                                              depth - 1, alpha, beta, me)
                value = min(value, child_value)

                # MIN can now guarantee at most `value`, so lower beta.
                beta = min(beta, value)

                # CUTOFF: MAX (higher up) already has a way to get alpha or
                # more elsewhere, and MIN just found a reply giving me at most
                # alpha. I will never choose this branch. Stop looking.
                if alpha >= beta:
                    self.cutoffs += 1
                    break
            return value
