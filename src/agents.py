"""
AGENT FACTORY, DIFFICULTY PRESETS AND MEASUREMENT WRAPPER
==========================================================

Every experiment, the tournament and the GUI need to create agents. Keeping
that in one place guarantees they all use the SAME definition of, say,
"alpha-beta depth 4 with centre ordering", which matters for reproducibility.
"""

import time

from alphabeta import AlphaBetaPlayer
from heuristics import HEURISTICS
from iterative import IterativeDeepeningPlayer
from players import RandomPlayer, MinimaxPlayer, GreedyPlayer

# ---------------------------------------------------------------------------
# Difficulty presets (used by the GUI). A preset is a recipe, not an object, so
# every new game gets a fresh agent.
# ---------------------------------------------------------------------------
DIFFICULTIES = ("Easy", "Medium", "Hard")


def make_bot(difficulty, heuristic=None, depth=None, seed=None):
    """
    Build a bot for the GUI.

      Easy    alpha-beta depth 1 (looks one move ahead)
      Medium  alpha-beta depth 3, centre ordering
      Hard    iterative deepening (0.3 s per move), centre ordering,
              partition detection, heuristic H4

    `heuristic` ("H1".."H4") overrides the preset's heuristic.
    `depth` (an int) overrides the preset with a FIXED-depth alpha-beta search.
    """
    default_h = {"Easy": "H1", "Medium": "H1", "Hard": "H4"}[difficulty]
    h = HEURISTICS[heuristic or default_h]

    if depth is not None:
        return AlphaBetaPlayer(depth=depth, heuristic=h, seed=seed,
                               ordering="center")
    if difficulty == "Easy":
        return AlphaBetaPlayer(depth=1, heuristic=h, seed=seed)
    if difficulty == "Medium":
        return AlphaBetaPlayer(depth=3, heuristic=h, seed=seed,
                               ordering="center")
    return IterativeDeepeningPlayer(time_limit=0.3, heuristic=h, seed=seed,
                                    ordering="center", partition=True)


# ---------------------------------------------------------------------------
# Named agents for experiments
# ---------------------------------------------------------------------------
def make_agent(kind, seed=None, depth=4, heuristic="H1", ordering="center",
               partition=False, time_limit=0.05):
    """
    kind: "random", "greedy", "minimax", "alphabeta", "iterative"
    """
    h = HEURISTICS[heuristic]
    if kind == "random":
        return RandomPlayer(seed)
    if kind == "greedy":
        return GreedyPlayer(h, seed)
    if kind == "minimax":
        return MinimaxPlayer(depth, h, seed)
    if kind == "alphabeta":
        return AlphaBetaPlayer(depth, h, seed, ordering=ordering,
                               partition=partition)
    if kind == "iterative":
        return IterativeDeepeningPlayer(time_limit=time_limit, heuristic=h,
                                        ordering=ordering, partition=partition,
                                        seed=seed)
    raise ValueError(f"unknown agent kind {kind!r}")


class Measured:
    """
    Wraps any agent and records, over all the moves it makes:
        moves, total seconds, total nodes, total depth reached (if available).

    It behaves like the agent itself (it has get_move), so it can be dropped
    into play_match unchanged.
    """

    def __init__(self, agent):
        self.agent = agent
        self.moves = 0
        self.seconds = 0.0
        self.nodes = 0
        self.depth_sum = 0

    def get_move(self, state):
        start = time.perf_counter()
        move = self.agent.get_move(state)
        self.seconds += time.perf_counter() - start
        self.moves += 1
        self.nodes += getattr(self.agent, "nodes", 0)
        self.depth_sum += getattr(self.agent, "depth_reached",
                                  getattr(self.agent, "depth", 0))
        return move

    @property
    def ms_per_move(self):
        return 1000 * self.seconds / self.moves if self.moves else 0.0

    @property
    def avg_depth(self):
        return self.depth_sum / self.moves if self.moves else 0.0

    @property
    def avg_nodes(self):
        return self.nodes / self.moves if self.moves else 0.0
