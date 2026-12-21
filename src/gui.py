"""
ISOLATION GUI (pygame)
=======================

Play against the agent with the mouse, watch bot-versus-bot games, and step
back through any game to replay it.

HOW TO RUN:   python gui.py

CONTROLS
  Click a highlighted square ...... make your move (when it is a human's turn)
  Seat buttons (P1 / P2) .......... cycle Human -> Easy -> Medium -> Hard
  Heuristic button ................ Auto (preset's own) -> H1 -> H2 -> H3 -> H4
  Depth button .................... Auto (preset) -> fixed depth 1..6
  New game ........................ start again with the current settings
  Pause / Step .................... control bot-versus-bot play
  < Back / Next > / Latest ........ replay the game move by move
  Keys: Left/Right = back/next, End = latest, Space = pause, N = new, Esc = quit

DESIGN
  The game logic lives in GameController, which knows nothing about pygame.
  That keeps it simple to test (see test_gui.py). The App class only draws the
  controller's state and turns mouse and keyboard input into controller calls.
"""

import os
import sys
import time

import pygame

from agents import make_bot
from isolation import State

SEAT_OPTIONS = ("Human", "Easy", "Medium", "Hard")
HEURISTIC_OPTIONS = ("Auto", "H1", "H2", "H3", "H4")
DEPTH_OPTIONS = ("Auto", 1, 2, 3, 4, 5, 6)


# ---------------------------------------------------------------------------
# GAME CONTROLLER (no pygame in here)
# ---------------------------------------------------------------------------
class GameController:

    def __init__(self, seats=("Human", "Hard"), heuristic="Auto", depth="Auto",
                 seed=None):
        self.seats = list(seats)
        self.heuristic = heuristic
        self.depth = depth
        self.seed = seed
        self.paused = False
        self.last_info = ""
        self.new_game()

    # ----- setup ------------------------------------------------------------
    def new_game(self):
        self.history = [State()]        # every state of the game, in order
        self.moves = []                 # the moves that led from one to the next
        self.view = 0                   # which state is currently displayed
        self.last_info = ""
        self.rebuild_bots()

    def rebuild_bots(self):
        """Create a fresh bot for every seat that is not human."""
        self.bots = []
        for i, seat in enumerate(self.seats):
            if seat == "Human":
                self.bots.append(None)
            else:
                h = None if self.heuristic == "Auto" else self.heuristic
                d = None if self.depth == "Auto" else self.depth
                s = None if self.seed is None else self.seed + i
                self.bots.append(make_bot(seat, heuristic=h, depth=d, seed=s))

    # ----- reading the state ------------------------------------------------
    @property
    def state(self):
        return self.history[self.view]

    @property
    def latest(self):
        return self.view == len(self.history) - 1

    @property
    def game_over(self):
        return self.history[-1].is_terminal()

    def can_play(self):
        """Moves can only be made on the latest state of an unfinished game."""
        return self.latest and not self.game_over

    def is_human_turn(self):
        return self.can_play() and self.seats[self.state.turn] == "Human"

    def is_bot_turn(self):
        return self.can_play() and self.seats[self.state.turn] != "Human"

    def status_text(self):
        s = self.state
        if self.history[-1].is_terminal() and self.latest:
            return f"Player {s.winner() + 1} wins!  (Player {s.turn + 1} has no moves)"
        who = self.seats[s.turn]
        return f"Player {s.turn + 1} to move ({who})"

    # ----- making moves -----------------------------------------------------
    def apply(self, move):
        new_state = self.state.apply_move(move)
        self.history.append(new_state)
        self.moves.append(move)
        self.view = len(self.history) - 1

    def human_move(self, square):
        """Called when a human clicks a square. Returns True if a move was made."""
        if self.is_human_turn() and square in self.state.legal_moves():
            self.apply(square)
            return True
        return False

    def bot_move(self):
        """Let the bot whose turn it is choose and play a move."""
        if not self.is_bot_turn():
            return False
        bot = self.bots[self.state.turn]
        started = time.perf_counter()
        move = bot.get_move(self.state)
        elapsed = time.perf_counter() - started
        depth = getattr(bot, "depth_reached", getattr(bot, "depth", "?"))
        nodes = getattr(bot, "nodes", 0)
        self.last_info = (f"P{self.state.turn + 1} bot: depth {depth}, "
                          f"{nodes:,} nodes, {1000 * elapsed:.0f} ms")
        self.apply(move)
        return True

    # ----- replay -----------------------------------------------------------
    def step_back(self):
        self.view = max(0, self.view - 1)

    def step_forward(self):
        self.view = min(len(self.history) - 1, self.view + 1)

    def jump_latest(self):
        self.view = len(self.history) - 1

    # ----- settings ---------------------------------------------------------
    def cycle_seat(self, i):
        k = SEAT_OPTIONS.index(self.seats[i])
        self.seats[i] = SEAT_OPTIONS[(k + 1) % len(SEAT_OPTIONS)]
        self.rebuild_bots()

    def cycle_heuristic(self):
        k = HEURISTIC_OPTIONS.index(self.heuristic)
        self.heuristic = HEURISTIC_OPTIONS[(k + 1) % len(HEURISTIC_OPTIONS)]
        self.rebuild_bots()

    def cycle_depth(self):
        k = DEPTH_OPTIONS.index(self.depth)
        self.depth = DEPTH_OPTIONS[(k + 1) % len(DEPTH_OPTIONS)]
        self.rebuild_bots()


# ---------------------------------------------------------------------------
# DRAWING AND INPUT
# ---------------------------------------------------------------------------
CELL = 80
BOARD_X, BOARD_Y = 30, 70
PANEL_X = BOARD_X + 7 * CELL + 30
WIDTH, HEIGHT = PANEL_X + 280, BOARD_Y + 7 * CELL + 60

BG = (22, 30, 28)
PANEL_BG = (30, 42, 39)
LIGHT_SQ = (196, 214, 205)
DARK_SQ = (150, 177, 165)
BLOCKED = (46, 52, 54)
INK = (230, 238, 234)
MUTED = (150, 168, 160)
P1_COLOR = (74, 144, 226)
P2_COLOR = (236, 128, 70)
LEGAL = (60, 170, 110)
BUTTON = (52, 72, 66)
BUTTON_HOVER = (68, 94, 86)


class Button:
    def __init__(self, rect, label_fn, callback):
        self.rect = pygame.Rect(rect)
        self.label_fn = label_fn
        self.callback = callback


class App:

    def __init__(self, controller=None, bot_delay_ms=450):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Isolation")
        self.font = pygame.font.SysFont(None, 26)
        self.small = pygame.font.SysFont(None, 21)
        self.big = pygame.font.SysFont(None, 40)
        self.piece_font = pygame.font.SysFont(None, 44)
        self.clock = pygame.time.Clock()
        self.ctl = controller or GameController()
        self.bot_delay_ms = bot_delay_ms
        self.last_move_time = pygame.time.get_ticks()
        self.buttons = self._make_buttons()

    # ----- buttons ----------------------------------------------------------
    def _make_buttons(self):
        c = self.ctl
        x, w, h, gap = PANEL_X, 260, 34, 8
        y = BOARD_Y + 20
        items = [
            (lambda: "New game", self.new_game),
            (lambda: f"Player 1: {c.seats[0]}", lambda: self._settings(lambda: c.cycle_seat(0))),
            (lambda: f"Player 2: {c.seats[1]}", lambda: self._settings(lambda: c.cycle_seat(1))),
            (lambda: f"Heuristic: {c.heuristic}", lambda: self._settings(c.cycle_heuristic)),
            (lambda: f"Depth: {c.depth}", lambda: self._settings(c.cycle_depth)),
            (lambda: "Resume bots" if c.paused else "Pause bots", self.toggle_pause),
            (lambda: "Step one bot move", self.step_bot),
        ]
        buttons = []
        for label_fn, cb in items:
            buttons.append(Button((x, y, w, h), label_fn, cb))
            y += h + gap
        third = (w - 2 * gap) // 3
        for k, (label, cb) in enumerate((("< Back", c.step_back),
                                         ("Next >", c.step_forward),
                                         ("Latest", c.jump_latest))):
            buttons.append(Button((x + k * (third + gap), y, third, h),
                                  (lambda l=label: l), cb))
        return buttons

    def new_game(self):
        self.ctl.new_game()
        self.last_move_time = pygame.time.get_ticks()

    def _settings(self, change):
        change()
        self.last_move_time = pygame.time.get_ticks()

    def toggle_pause(self):
        self.ctl.paused = not self.ctl.paused

    def step_bot(self):
        self.ctl.bot_move()
        self.last_move_time = pygame.time.get_ticks()

    # ----- geometry ---------------------------------------------------------
    @staticmethod
    def square_at(pos):
        """Board square (row, col) under a pixel position, or None."""
        x, y = pos
        col = (x - BOARD_X) // CELL
        row = (y - BOARD_Y) // CELL
        if 0 <= row < 7 and 0 <= col < 7 and x >= BOARD_X and y >= BOARD_Y:
            return (int(row), int(col))
        return None

    @staticmethod
    def square_center(square):
        row, col = square
        return (BOARD_X + col * CELL + CELL // 2, BOARD_Y + row * CELL + CELL // 2)

    # ----- input ------------------------------------------------------------
    def handle_click(self, pos):
        for b in self.buttons:
            if b.rect.collidepoint(pos):
                b.callback()
                return
        square = self.square_at(pos)
        if square is not None and self.ctl.human_move(square):
            self.last_move_time = pygame.time.get_ticks()

    def handle_key(self, key):
        c = self.ctl
        if key == pygame.K_LEFT:
            c.step_back()
        elif key == pygame.K_RIGHT:
            c.step_forward()
        elif key == pygame.K_END:
            c.jump_latest()
        elif key == pygame.K_SPACE:
            self.toggle_pause()
        elif key == pygame.K_n:
            self.new_game()
        elif key == pygame.K_ESCAPE:
            return False
        return True

    def update(self):
        """Bots move automatically after a short delay so a human can follow."""
        c = self.ctl
        if c.paused or not c.is_bot_turn():
            return
        if pygame.time.get_ticks() - self.last_move_time >= self.bot_delay_ms:
            c.bot_move()
            self.last_move_time = pygame.time.get_ticks()

    # ----- drawing ----------------------------------------------------------
    def draw(self):
        c, s = self.ctl, self.ctl.state
        self.screen.fill(BG)

        title = self.big.render("Isolation", True, INK)
        self.screen.blit(title, (BOARD_X, 20))

        legal = set(s.legal_moves()) if c.is_human_turn() else set()
        last_move = c.moves[c.view - 1] if c.view > 0 else None

        for row in range(7):
            for col in range(7):
                sq = (row, col)
                rect = pygame.Rect(BOARD_X + col * CELL, BOARD_Y + row * CELL, CELL, CELL)
                if sq in s.blocked:
                    pygame.draw.rect(self.screen, BLOCKED, rect)
                    # a cross marks a blocked square
                    pygame.draw.line(self.screen, MUTED, (rect.left + 22, rect.top + 22),
                                     (rect.right - 22, rect.bottom - 22), 3)
                    pygame.draw.line(self.screen, MUTED, (rect.left + 22, rect.bottom - 22),
                                     (rect.right - 22, rect.top + 22), 3)
                else:
                    pygame.draw.rect(self.screen, LIGHT_SQ if (row + col) % 2 == 0 else DARK_SQ, rect)
                if sq == last_move:
                    pygame.draw.rect(self.screen, (240, 205, 90), rect, 4)
                if sq in legal:
                    pygame.draw.circle(self.screen, LEGAL, rect.center, 11)

        for player, color in ((0, P1_COLOR), (1, P2_COLOR)):
            center = self.square_center(s.positions[player])
            pygame.draw.circle(self.screen, color, center, 30)
            pygame.draw.circle(self.screen, INK, center, 30, 3)
            label = self.piece_font.render(str(player + 1), True, (255, 255, 255))
            self.screen.blit(label, label.get_rect(center=center))

        # ---- right-hand panel
        pygame.draw.rect(self.screen, PANEL_BG,
                         (PANEL_X - 10, BOARD_Y, 280, 7 * CELL), border_radius=8)
        mouse = pygame.mouse.get_pos()
        for b in self.buttons:
            hover = b.rect.collidepoint(mouse)
            pygame.draw.rect(self.screen, BUTTON_HOVER if hover else BUTTON, b.rect, border_radius=6)
            text = self.small.render(b.label_fn(), True, INK)
            self.screen.blit(text, text.get_rect(center=b.rect.center))

        info_y = self.buttons[-1].rect.bottom + 16
        lines = [
            c.status_text(),
            f"Move {c.view} of {len(c.history) - 1}"
            + ("" if c.latest else "   (replay: press Latest to play)"),
            c.last_info or "Click a green dot to move.",
        ]
        for k, line in enumerate(lines):
            colour = INK if k == 0 else MUTED
            self.screen.blit(self.small.render(line, True, colour),
                             (PANEL_X, info_y + 24 * k))

        hint = "Keys: Left/Right replay, Space pause, N new, Esc quit"
        self.screen.blit(self.small.render(hint, True, MUTED), (BOARD_X, HEIGHT - 34))

    # ----- main loop --------------------------------------------------------
    def run(self):
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    running = self.handle_key(event.key) and running
            self.update()
            self.draw()
            pygame.display.flip()
            self.clock.tick(30)
        pygame.quit()


def main():
    App().run()


if __name__ == "__main__":
    main()
