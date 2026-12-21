"""
ISOLATION - DAY 1: THE GAME ENGINE
===================================

GOAL OF TODAY
  Build the "rules" of the game in code. No AI today. By the end of the day,
  two humans can play a complete game of Isolation in the terminal, and the
  code correctly knows:
    - what the board looks like,
    - which moves are legal,
    - what happens after a move,
    - when the game is over and who won.

  Everything we build later (minimax, alpha-beta, heuristics, the UI) sits on
  top of this file. If the rules are wrong here, every result in your report
  will be wrong. That is why we also write tests for it.

THE RULES (our version)
  - The board is 7x7 squares.
  - Two players, each with ONE piece. Players take turns.
  - On your turn you move your piece like a chess KNIGHT: two squares in one
    direction and one square sideways (an "L" shape).
  - You can only land on a square that is on the board, not blocked, and not
    occupied by the other player's piece.
  - The square you just LEFT becomes BLOCKED forever.
  - If it is your turn and you have NO legal move, you LOSE.
  - There are no draws and no randomness.

HOW TO RUN
  python isolation.py          (play a two-person game in the terminal)
  python test_isolation.py     (run the tests)
"""


# ---------------------------------------------------------------------------
# SETTINGS (CONSTANTS)
# ---------------------------------------------------------------------------
# Constants are values that do not change while the program runs. We write them
# in CAPITALS so we can spot them easily. Later, one of your experiments can be
# to change BOARD_SIZE, so we keep it in one place.

BOARD_SIZE = 7

# KNIGHT_MOVES lists every jump a chess knight can make, written as
# (row change, column change).
#
# A knight moves 2 squares in one direction and 1 square in the other.
# That gives 8 possible jumps:
#
#       . 2 . 1 .          (numbers show where the jumps land,
#       3 . . . 0           relative to the knight at the center K)
#       . . K . .
#       4 . . . 7
#       . 5 . 6 .
#
# Row numbers grow DOWNWARD (row 0 is the top row), just like in Day 1 of the
# boids project where y grew downward on the screen.
KNIGHT_MOVES = [
    (-2, -1), (-2, +1),     # two up,   one left / one right
    (-1, -2), (-1, +2),     # one up,   two left / two right
    (+1, -2), (+1, +2),     # one down, two left / two right
    (+2, -1), (+2, +1),     # two down, one left / one right
]

# Where each player starts. These two squares are opposite each other, so the
# game is fair: rotating the board by 180 degrees swaps them.
# Positions are written as (row, column), counting from 0.
START_POSITIONS = ((2, 2), (4, 4))


# ---------------------------------------------------------------------------
# THE GAME STATE
# ---------------------------------------------------------------------------
# A "state" is a snapshot of the entire game at one moment. It must contain
# EVERYTHING needed to continue the game, and nothing else:
#
#   1. size       - the board size
#   2. blocked    - the set of squares that have been used up
#   3. positions  - where the two pieces are right now
#   4. turn       - whose turn it is: 0 means Player 1, 1 means Player 2
#
# VERY IMPORTANT DESIGN CHOICE: states are IMMUTABLE.
#   "Immutable" means that once a state is created, we never change it.
#   When a move is made, we do not edit the old state. We build a NEW state.
#
#   Why? Later, minimax will try thousands of imaginary moves. For each
#   imaginary move it needs a new state, and then it must be able to "go back"
#   to the old state and try a different move. If we had edited the old state,
#   going back would be impossible (or would need extra undo code, which is a
#   big source of bugs). With immutable states, going back is free: the old
#   state is still there, untouched.
#
#   To make this safe, we store things in tuples and frozensets. A tuple is
#   a list that cannot be changed, and a frozenset is a set that cannot be
#   changed. Python will raise an error if we accidentally try to modify them.

class State:

    def __init__(self, size=BOARD_SIZE, blocked=frozenset(),
                 positions=START_POSITIONS, turn=0):
        self.size = size
        self.blocked = blocked          # frozenset of (row, col) squares
        self.positions = positions      # (player 0 position, player 1 position)
        self.turn = turn                # 0 or 1

    # -----------------------------------------------------------------------
    # LEGAL MOVES
    # -----------------------------------------------------------------------
    # Returns a list of all squares the player-to-move can jump to.
    #
    # A target square is legal only if ALL of these are true:
    #   1. It is on the board.
    #   2. It is not blocked.
    #   3. It is not the square the other player is standing on.
    def legal_moves(self):
        # Where is the player who is about to move?
        row, col = self.positions[self.turn]

        # Where is the opponent? self.turn is 0 or 1, so (1 - self.turn) is the
        # other one: 1 - 0 = 1, and 1 - 1 = 0.
        opponent_position = self.positions[1 - self.turn]

        moves = []
        for d_row, d_col in KNIGHT_MOVES:
            new_row = row + d_row
            new_col = col + d_col

            # Check 1: is it on the board? Valid rows and columns run from 0
            # to size - 1. Anything outside that range is off the board.
            on_board = (0 <= new_row < self.size) and (0 <= new_col < self.size)
            if not on_board:
                continue        # skip this jump and try the next one

            target = (new_row, new_col)

            # Check 2: is it a blocked square?
            if target in self.blocked:
                continue

            # Check 3: is the opponent standing there?
            if target == opponent_position:
                continue

            moves.append(target)

        return moves

    # -----------------------------------------------------------------------
    # APPLYING A MOVE
    # -----------------------------------------------------------------------
    # Takes a target square and returns a NEW state in which that move has
    # been played. The old state (self) is NOT changed.
    #
    # What happens when a player moves:
    #   - the square they LEFT becomes blocked,
    #   - their piece is now on the target square,
    #   - it becomes the other player's turn.
    def apply_move(self, move):
        # Safety check. If someone passes an illegal move, we want the program
        # to stop loudly rather than silently produce a wrong game. Catching
        # mistakes early makes bugs much easier to find.
        if move not in self.legal_moves():
            raise ValueError(f"Illegal move {move} for player {self.turn + 1}")

        old_position = self.positions[self.turn]

        # Block the square we are leaving.
        # The | operator joins two sets. {old_position} is a set holding one
        # square. The result is a NEW frozenset; self.blocked is unchanged.
        new_blocked = self.blocked | {old_position}

        # Build the new positions tuple. We cannot edit a tuple, so we make a
        # new one: the mover's entry changes, the other entry stays the same.
        if self.turn == 0:
            new_positions = (move, self.positions[1])
        else:
            new_positions = (self.positions[0], move)

        # Return a brand new State, and flip the turn (0 -> 1, 1 -> 0).
        return State(self.size, new_blocked, new_positions, 1 - self.turn)

    # -----------------------------------------------------------------------
    # GAME OVER?
    # -----------------------------------------------------------------------
    # The game ends when the player whose turn it is has no legal move.
    # In AI language this is the "terminal test".
    def is_terminal(self):
        return len(self.legal_moves()) == 0

    # If the game is over, the player to move is stuck and LOSES, so the
    # winner is the other player. Returns 0 or 1 (the winner's index), or
    # None if the game is not over yet.
    def winner(self):
        if self.is_terminal():
            return 1 - self.turn
        return None

    # -----------------------------------------------------------------------
    # DRAWING THE BOARD AS TEXT
    # -----------------------------------------------------------------------
    # Python calls __str__ whenever we use print(state). We build the picture
    # one text line at a time.
    #
    # Symbols:
    #   1 and 2 - the two pieces
    #   X       - a blocked square
    #   .       - a free square
    def __str__(self):
        # Header line with column numbers.
        lines = ["    " + " ".join(str(c) for c in range(self.size))]
        lines.append("    " + "-" * (2 * self.size - 1))

        for row in range(self.size):
            cells = []
            for col in range(self.size):
                square = (row, col)
                if square == self.positions[0]:
                    cells.append("1")
                elif square == self.positions[1]:
                    cells.append("2")
                elif square in self.blocked:
                    cells.append("X")
                else:
                    cells.append(".")
            # Each row starts with its row number and a bar.
            lines.append(f"{row} | " + " ".join(cells))

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# PLAYING IN THE TERMINAL (two humans, taking turns)
# ---------------------------------------------------------------------------
# This is a simple "game loop", the same idea as the loop in the boids
# project: show the state, get input, update the state, repeat. Here the loop
# runs once per TURN instead of 60 times a second.

def ask_for_move(state):
    """Ask the current player for a move and keep asking until it is legal."""
    legal = state.legal_moves()

    while True:
        text = input(f"Player {state.turn + 1}, enter 'row col' "
                     f"(or 'q' to quit): ").strip()

        if text.lower() == "q":
            return None

        # Try to turn "3 4" into the pair (3, 4). If the user types something
        # strange, int() or the unpacking fails; we catch that and ask again
        # instead of crashing.
        try:
            row_text, col_text = text.split()
            move = (int(row_text), int(col_text))
        except ValueError:
            print("  Please type two numbers, like:  3 4")
            continue

        if move in legal:
            return move

        print(f"  {move} is not legal. Choose from: {legal}")


def play_two_humans():
    state = State()

    while not state.is_terminal():
        print()
        print(state)
        print(f"Legal moves for player {state.turn + 1}: {state.legal_moves()}")

        move = ask_for_move(state)
        if move is None:
            print("Game stopped.")
            return

        # We replace our old state by the new one. The old state still exists
        # in memory until Python cleans it up; we just stop using it.
        state = state.apply_move(move)

    # The loop ended, so the game is over.
    print()
    print(state)
    print(f"Player {state.turn + 1} has no moves. "
          f"Player {state.winner() + 1} wins!")


# This line means: only run play_two_humans() when this file is run directly,
# not when another file (like our tests, or later the AI) imports it.
if __name__ == "__main__":
    play_two_humans()
