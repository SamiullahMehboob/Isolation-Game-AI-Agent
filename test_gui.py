"""
TESTS: GUI CONTROLLER AND HEADLESS RENDERING
=============================================
The GameController has no pygame code, so most tests need no window. The last
tests run the real App with SDL's "dummy" video driver, which draws to memory
instead of a screen, so they also pass on a machine without a display.

Run with:   python test_gui.py
"""
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from gui import GameController, App, SEAT_OPTIONS


def test_new_game_starts_at_the_initial_state():
    c = GameController(seats=("Human", "Easy"), seed=1)
    assert len(c.history) == 1 and c.moves == [] and c.view == 0
    assert c.is_human_turn() and not c.game_over


def test_human_move_is_applied_and_illegal_click_is_ignored():
    c = GameController(seats=("Human", "Easy"), seed=1)
    assert not c.human_move((0, 0))                    # not a knight jump away
    move = c.state.legal_moves()[0]
    assert c.human_move(move)
    assert c.moves == [move] and c.state.turn == 1


def test_human_cannot_move_on_a_bots_turn():
    c = GameController(seats=("Human", "Easy"), seed=1)
    c.human_move(c.state.legal_moves()[0])
    assert c.is_bot_turn() and not c.human_move(c.state.legal_moves()[0])


def test_bot_move_records_info_and_advances_the_game():
    c = GameController(seats=("Easy", "Easy"), seed=1)
    assert c.bot_move()
    assert len(c.moves) == 1 and "bot" in c.last_info


def test_bot_vs_bot_plays_to_the_end():
    c = GameController(seats=("Medium", "Easy"), seed=2)
    guard = 0
    while c.bot_move():
        guard += 1
        assert guard < 60
    assert c.game_over and "wins" in c.status_text()


def test_replay_navigation_and_lockout():
    c = GameController(seats=("Easy", "Easy"), seed=3)
    for _ in range(4):
        c.bot_move()
    c.step_back(); c.step_back()
    assert c.view == 2 and not c.latest
    assert not c.can_play() and not c.bot_move()       # no moves while replaying
    c.step_forward(); c.step_forward(); c.step_forward()
    assert c.latest and c.view == 4
    c.step_back(); c.jump_latest()
    assert c.view == 4


def test_step_back_never_goes_below_zero():
    c = GameController(seats=("Human", "Human"))
    c.step_back(); c.step_back()
    assert c.view == 0


def test_cycling_settings_wraps_around():
    c = GameController(seats=("Human", "Human"))
    for _ in range(len(SEAT_OPTIONS)):
        c.cycle_seat(0)
    assert c.seats[0] == "Human"
    for _ in range(5):
        c.cycle_heuristic()
    assert c.heuristic == "Auto"
    for _ in range(7):
        c.cycle_depth()
    assert c.depth == "Auto"


def test_changing_a_seat_builds_or_removes_a_bot():
    c = GameController(seats=("Human", "Human"))
    assert c.bots == [None, None]
    c.cycle_seat(1)                                    # Human -> Easy
    assert c.bots[1] is not None and c.bots[0] is None


def test_depth_override_gives_fixed_depth_bots():
    c = GameController(seats=("Hard", "Hard"), depth=2, seed=1)
    assert c.bots[0].depth == 2


def test_new_game_resets_history():
    c = GameController(seats=("Easy", "Easy"), seed=1)
    c.bot_move()
    c.new_game()
    assert c.moves == [] and len(c.history) == 1


def test_square_mapping_roundtrip():
    for sq in ((0, 0), (3, 4), (6, 6)):
        assert App.square_at(App.square_center(sq)) == sq
    assert App.square_at((0, 0)) is None


def test_app_draws_and_responds_to_clicks_headless():
    app = App(GameController(seats=("Human", "Easy"), seed=1), bot_delay_ms=0)
    app.draw()
    move = app.ctl.state.legal_moves()[0]
    app.handle_click(App.square_center(move))
    assert app.ctl.moves == [move]
    app.update()                                       # the bot answers
    assert len(app.ctl.moves) == 2
    app.draw()


def test_app_buttons_change_settings():
    app = App(GameController(seats=("Human", "Hard")), bot_delay_ms=0)
    labels = [b.label_fn() for b in app.buttons]
    assert "Player 2: Hard" in labels
    seat_button = next(b for b in app.buttons if b.label_fn().startswith("Player 2"))
    app.handle_click(seat_button.rect.center)
    assert app.ctl.seats[1] == "Human"                 # Hard -> wraps to Human


def test_app_pause_blocks_bot_moves():
    app = App(GameController(seats=("Easy", "Easy"), seed=1), bot_delay_ms=0)
    app.toggle_pause()
    app.update()
    assert app.ctl.moves == []
    app.toggle_pause()
    app.update()
    assert len(app.ctl.moves) == 1


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
