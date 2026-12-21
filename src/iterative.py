"""
ITERATIVE DEEPENING
====================

THE PROBLEM
  Fixed-depth search has an awkward weakness: we must pick the depth in
  advance. Too shallow and we play weakly. Too deep and one move may take far
  too long, because the cost grows by a large factor with every extra level.
  Positions also differ: an endgame with few moves can be searched very deep in
  the time a crowded opening needs for a shallow search.

THE IDEA
  Search to depth 1. Then depth 2. Then depth 3. And so on, until the time
  limit for this move runs out. Always keep the best move from the LAST
  COMPLETED depth. If time runs out in the middle of a deeper search, throw
  that unfinished search away and play the move from the previous depth.

  It sounds wasteful to repeat the shallow searches, but the cost of depth d is
  usually several times the cost of depth d-1, so all the earlier searches
  together cost only a small fraction of the last one.

  It also HELPS: the best move from depth d-1 is very likely to be (close to)
  the best at depth d. Searching it FIRST gives the best possible start for
  alpha-beta and causes early cutoffs (this is move ordering again, learned
  from the previous iteration instead of guessed).

STOPPING EARLY
  If a search proves a forced win or forced loss (the score is beyond the range
  of any heuristic, at least WIN), searching deeper cannot change the result,
  so we stop.
"""

import random
import time

from alphabeta import AlphaBetaPlayer, SearchTimeout
from heuristics import moves_difference
from players import WIN


class IterativeDeepeningPlayer:

    def __init__(self, time_limit=0.1, max_depth=14, heuristic=moves_difference,
                 ordering="center", partition=True, seed=None):
        self.time_limit = time_limit          # seconds per move
        self.max_depth = max_depth
        self.rng = random.Random(seed)

        # We reuse the alpha-beta search engine and drive it ourselves, one
        # depth at a time.
        self.engine = AlphaBetaPlayer(depth=1, heuristic=heuristic, seed=seed,
                                      shuffle_root=False, ordering=ordering,
                                      partition=partition)

        # Statistics about the last move (used in experiments and the GUI).
        self.nodes = 0
        self.depth_reached = 0
        self.elapsed = 0.0
        self.last_value = None

    def get_move(self, state):
        started = time.perf_counter()
        engine = self.engine
        engine.nodes = 0
        engine.cutoffs = 0
        engine.order_evals = 0
        engine.partition_hits = 0

        # Shuffle first so that equally good moves vary between games, then
        # apply the ordering (sorting is stable, so ties stay shuffled).
        moves = state.legal_moves()
        self.rng.shuffle(moves)
        moves = engine._ordered(state, moves)

        best_move = moves[0]       # fallback: always have a legal answer
        best_value = None
        self.depth_reached = 0

        for depth in range(1, self.max_depth + 1):
            # Depth 1 is never interrupted, so we always finish at least one
            # complete level. Deeper levels run against the deadline.
            engine.deadline = None if depth == 1 else started + self.time_limit

            try:
                move, value = self._search_root(state, moves, depth)
            except SearchTimeout:
                break                       # discard the unfinished depth

            best_move, best_value = move, value
            self.depth_reached = depth

            # Best move first for the next, deeper iteration.
            moves = [move] + [m for m in moves if m != move]

            # A proven win or loss cannot change with more depth.
            if abs(value) >= WIN:
                break

            if time.perf_counter() - started >= self.time_limit:
                break

        engine.deadline = None
        self.nodes = engine.nodes
        self.elapsed = time.perf_counter() - started
        self.last_value = best_value
        return best_move

    def _search_root(self, state, moves, depth):
        """One complete alpha-beta search of all root moves to `depth`."""
        me = state.turn
        alpha = float("-inf")
        beta = float("inf")
        best_value = float("-inf")
        best_move = None

        for move in moves:
            value = self.engine._alphabeta(state.apply_move(move), depth - 1,
                                           alpha, beta, me)
            if value > best_value:
                best_value, best_move = value, move
            alpha = max(alpha, best_value)

        return best_move, best_value
