"""
ENDGAME PARTITION DETECTION
============================

THE IDEA
  Late in a game the blocked squares often split the board into separate
  regions. Once the two pieces are in regions that share NO squares, they can
  never affect each other again: neither can block or take a square the other
  could use. The game stops being a fight and becomes a race:

      each player simply walks as long a path as they can through their own
      region, and the player who runs out of moves first loses.

  That race can be decided EXACTLY, with no heuristic guessing and no deeper
  search. This is better than any evaluation function, so the agent uses it
  whenever it applies.

STEP 1: FIND EACH PLAYER'S REGION
  A square is FREE if it is not blocked and no piece stands on it. A player's
  region is every free square they could eventually reach by a chain of knight
  jumps through free squares (a flood fill / graph search from their piece).

STEP 2: ARE THE REGIONS SEPARATE?
  If the two regions have no square in common, the game is partitioned.
  (If they share even one square, the players can still interfere.)

STEP 3: LONGEST PATH
  Inside a region a player wants the longest possible walk that never revisits
  a square, because each visited square becomes blocked. Let
      a = longest walk (number of moves) for the player to move
      b = longest walk for the other player
  Moves alternate and the player to move goes first, so:
      the player to move WINS  if and only if  a > b.
  Check: a = b means the mover runs out first (after a moves each, it is the
  mover's turn with nothing left), so the mover loses.

THE COST
  The longest simple path problem is hard in general (exponential time). On
  the small regions of a real endgame it is fast, but we protect ourselves with
  a step budget. If the budget runs out we return None and the search falls
  back to the normal heuristic. So partition detection can only ever make the
  agent more exact, never wrong.
"""

from isolation import KNIGHT_MOVES, State

# Maximum number of DFS steps per longest-path computation.
DEFAULT_BUDGET = 20000


class _BudgetExceeded(Exception):
    pass


def reachable_region(state, player):
    """Set of free squares `player` can reach by knight jumps over free squares."""
    occupied = set(state.positions)
    size = state.size
    region = set()
    stack = [state.positions[player]]

    while stack:
        row, col = stack.pop()
        for d_row, d_col in KNIGHT_MOVES:
            target = (row + d_row, col + d_col)
            if not (0 <= target[0] < size and 0 <= target[1] < size):
                continue
            if target in state.blocked or target in occupied or target in region:
                continue
            region.add(target)
            stack.append(target)

    return region


def longest_path_length(region, start, size, budget=DEFAULT_BUDGET):
    """
    Exact length (number of moves) of the longest walk from `start` that stays
    inside `region` and never revisits a square. Returns None if the step
    budget is exceeded.

    Depth-first search with backtracking. Squares are numbered so that the set
    of visited squares fits in one integer (a "bitmask"), which is fast to copy.
    """
    squares = list(region)
    index = {sq: i for i, sq in enumerate(squares)}
    total = len(squares)

    def neighbours(sq):
        row, col = sq
        out = []
        for d_row, d_col in KNIGHT_MOVES:
            t = (row + d_row, col + d_col)
            if t in index:
                out.append(index[t])
        return out

    adjacency = [neighbours(sq) for sq in squares]
    start_neighbours = neighbours(start)

    best = 0
    steps = 0

    def dfs(neighbour_list, visited_mask, length):
        nonlocal best, steps
        steps += 1
        if steps > budget:
            raise _BudgetExceeded
        if length > best:
            best = length
        if best == total:                 # visited every square: cannot do better
            return
        for i in neighbour_list:
            if not (visited_mask >> i) & 1:
                dfs(adjacency[i], visited_mask | (1 << i), length + 1)
                if best == total:
                    return

    try:
        dfs(start_neighbours, 0, 0)
    except _BudgetExceeded:
        return None
    return best


class PartitionResult:
    """What we learned about a partitioned position."""

    def __init__(self, mover_moves, other_moves):
        self.mover_moves = mover_moves      # longest walk of the player to move
        self.other_moves = other_moves      # longest walk of the other player
        self.mover_wins = mover_moves > other_moves


def partition_result(state, budget=DEFAULT_BUDGET):
    """
    If the two pieces are in separate regions, return a PartitionResult.
    Return None if the regions overlap, or if the exact computation was too
    expensive (budget exceeded).
    """
    mover = state.turn
    region_mover = reachable_region(state, mover)

    # CHEAP EARLY EXIT. If any square the other player can jump to RIGHT NOW is
    # in the mover's region, the two regions overlap, so the game is not
    # partitioned. This is the common case, and it saves a whole second flood
    # fill. (Why it is correct: the other player's reachable region contains
    # all of that player's immediate targets.)
    other_targets = State(state.size, state.blocked, state.positions,
                          1 - mover).legal_moves()
    for target in other_targets:
        if target in region_mover:
            return None

    region_other = reachable_region(state, 1 - mover)

    # Any shared square means the players can still interfere.
    if region_mover & region_other:
        return None

    a = longest_path_length(region_mover, state.positions[mover],
                            state.size, budget)
    if a is None:
        return None
    b = longest_path_length(region_other, state.positions[1 - mover],
                            state.size, budget)
    if b is None:
        return None

    return PartitionResult(a, b)
