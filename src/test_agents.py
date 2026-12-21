"""
TESTS: HEURISTICS, AGENT FACTORY, FAIR MATCHES, STATISTICS
===========================================================
Run with:   python test_agents.py
"""
import random

from isolation import State
from heuristics import HEURISTICS, centrality, count_moves, H4_WEIGHTS
from agents import make_agent, make_bot, Measured
from players import GreedyPlayer, RandomPlayer
from play import play_match, random_opening, play_game
from stats import wilson_interval
from test_day3 import random_positions


def test_all_heuristics_are_registered():
    assert set(HEURISTICS) == {"H1", "H2", "H3", "H4"}


def test_h1_and_h3_are_zero_sum():
    for state in random_positions(40, seed=1):
        for name in ("H1", "H3"):
            h = HEURISTICS[name]
            assert abs(h(state, 0) + h(state, 1)) < 1e-9


def test_all_heuristics_score_the_symmetric_start_equally_for_both_players():
    # At the start both players are in mirror positions, so each sees the same
    # situation. (H2 and H4 are not zero-sum, but they must still be fair.)
    state = State()
    for h in HEURISTICS.values():
        assert abs(h(state, 0) - h(state, 1)) < 1e-9


def test_heuristics_prefer_the_player_with_more_moves():
    state = State(positions=((3, 3), (0, 0)))      # centre vs corner
    for name, h in HEURISTICS.items():
        assert h(state, 0) > h(state, 1), name


def test_centrality_is_highest_in_the_middle():
    mid = State(positions=((3, 3), (0, 0)))
    assert centrality(mid, 0) > centrality(mid, 1)
    assert centrality(State(positions=((0, 0), (6, 6))), 0) == 0


def test_h4_weights_are_the_tuned_ones():
    assert H4_WEIGHTS == dict(w_own=1.0, w_opp=2.5, w_center=1.0)


def test_greedy_takes_an_immediate_win():
    state = State(blocked=frozenset({(1, 2)}), positions=((4, 2), (0, 0)), turn=0)
    assert GreedyPlayer(seed=1).get_move(state) == (2, 1)


def test_factory_builds_every_agent_kind():
    state = State()
    for kind in ("random", "greedy", "minimax", "alphabeta", "iterative"):
        agent = make_agent(kind, seed=1, depth=2, time_limit=0.01)
        assert agent.get_move(state) in state.legal_moves()


def test_factory_rejects_unknown_kind():
    try:
        make_agent("banana")
    except ValueError:
        return
    raise AssertionError("unknown kind accepted")


def test_every_difficulty_returns_legal_moves():
    state = State()
    for level in ("Easy", "Medium", "Hard"):
        assert make_bot(level, seed=1).get_move(state) in state.legal_moves()


def test_bot_overrides_for_heuristic_and_depth():
    bot = make_bot("Hard", heuristic="H2", depth=3, seed=1)
    assert bot.depth == 3 and bot.heuristic is HEURISTICS["H2"]


def test_measured_wrapper_counts_moves_and_time():
    m = Measured(make_agent("alphabeta", seed=1, depth=3))
    play_game(m, RandomPlayer(seed=2))
    assert m.moves > 0 and m.seconds > 0 and m.avg_nodes > 0


def test_random_opening_is_legal_and_reproducible():
    a = random_opening(random.Random(5), 2)
    b = random_opening(random.Random(5), 2)
    assert a == b and len(a) == 2
    state = State()
    for move in a:
        assert move in state.legal_moves()
        state = state.apply_move(move)


def test_paired_openings_make_games_differ():
    # With openings, 20 games between the same two deterministic-ish agents
    # must not all be identical. We check that the openings differ.
    openings = {tuple(random_opening(random.Random(1_000_003 * 7 + k), 2))
                for k in range(10)}
    assert len(openings) > 3


def test_match_counts_every_game_with_openings():
    a = make_agent("alphabeta", seed=1, depth=2)
    b = make_agent("alphabeta", seed=2, depth=2)
    wa, wb = play_match(a, b, 20, opening_plies=2, opening_seed=3)
    assert wa + wb == 20


def test_match_is_reproducible():
    def run():
        a = make_agent("alphabeta", seed=1, depth=3)
        b = make_agent("alphabeta", seed=2, depth=3, heuristic="H2")
        return play_match(a, b, 20, opening_plies=2, opening_seed=4)
    assert run() == run()


def test_search_beats_no_search():
    wins, _ = play_match(make_agent("alphabeta", seed=1, depth=4),
                         make_agent("greedy", seed=2), 60,
                         opening_plies=2, opening_seed=8)
    assert wins >= 38, wins


def test_wilson_interval_properties():
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high
    assert 0.40 < low < 0.42 and 0.58 < high < 0.60
    low0, high0 = wilson_interval(0, 100)
    assert low0 == 0.0 and high0 < 0.05
    assert wilson_interval(0, 0) == (0.0, 1.0)
    # More games give a narrower interval.
    narrow = wilson_interval(500, 1000)
    wide = wilson_interval(50, 100)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
