"""Arena play: the preflop table, push/fold, match value, opponent model, the dealer and the adapter."""

from pathlib import Path

import numpy as np
import pytest

from poker_cfr.holdem.allin import TABLE_PATH, MatchValue, OpponentModel, PreflopTable, describe, push_fold
from poker_cfr.holdem.arena import ArenaPlayer, blueprint_path, depth_for, load_agents
from poker_cfr.holdem.arena_sim import (AlwaysAllIn, CallingStation, Dealer, PotRaiser, RandomPlayer,
                                        ShoveOrFold, SimplePlayer, run_matches)
from poker_cfr.holdem.cards import parse_many, preflop_class
from poker_cfr.holdem.engine import HandState

needs_table = pytest.mark.skipif(not TABLE_PATH.exists(), reason="needs models/preflop_equity.npz")
needs_bot = pytest.mark.skipif(not blueprint_path(200).exists(), reason="needs the trained bot")


@pytest.fixture(scope="module")
def table():
    return PreflopTable.load()


def cls(text):
    return preflop_class(*parse_many(text))


@needs_table
def test_table_matches_known_equities(table):
    assert table.eq[cls("AsAh"), cls("KsKh")] == pytest.approx(0.82, abs=0.01)
    assert table.eq[cls("AsKs"), cls("QhQd")] == pytest.approx(0.46, abs=0.01)
    assert table.vs_random[cls("AsAh")] == pytest.approx(0.852, abs=0.01)
    assert table.vs_random[cls("7c2d")] == pytest.approx(0.346, abs=0.01)
    assert np.allclose(table.eq + table.eq.T, 1.0, atol=1e-6)
    assert table.top(1.0).sum() == pytest.approx(1326)
    assert table.order[0] == cls("AsAh")


@needs_table
def test_push_fold_matches_the_published_equilibrium(table):
    # heads up push/fold at 10 big blinds: the small blind shoves about 58%, the big blind calls about 37%
    push, call = push_fold(table, 10)
    assert push @ table.p == pytest.approx(0.58, abs=0.03)
    assert call @ table.p == pytest.approx(0.37, abs=0.03)
    assert push[cls("AsAh")] == 1 and push[cls("7c2d")] == 0


@needs_table
def test_match_value_against_a_shover(table):
    mv = MatchValue(table, 200, 1.0, 1.0)
    assert np.all(np.diff(mv.v_sb) >= -1e-9) and np.all(np.diff(mv.v_bb) >= -1e-9)
    assert mv.v_sb[0] == 0 and mv.v_sb[-1] == 1
    # waiting for a big hand wins well over half the matches from even stacks
    assert 0.6 < mv.value(200, True) < 0.8
    # with even 100bb stacks it calls a shove with a big pair and folds ace-king
    call, fold = mv.all_in_or_fold(200, 2, table.eq[cls("AsAh")] @ table.p, False)
    assert call > fold
    call, fold = mv.all_in_or_fold(200, 2, table.eq[cls("AsKd")] @ table.p, False)
    assert call < fold
    # nearly busted, almost anything is worth getting in
    call, fold = mv.all_in_or_fold(4, 2, table.eq[cls("9c5d")] @ table.p, False)
    assert call > fold


def test_opponent_model_spots_shovers_and_maniacs():
    m = OpponentModel()
    assert m.mode() is None
    for _ in range(3):
        m.record_hand([(1, "b", 0, "none", True)], 1)
    assert m.mode() == "jam"
    m = OpponentModel()
    for _ in range(4):
        m.record_hand([(0, "b", 0, "none", False), (1, "b", 0, "raise", False), (0, "b", 0, "raise", False)], 1)
    assert m.mode() == "maniac"
    m = OpponentModel()
    for _ in range(10):     # opens, folds to a re-raise: a normal bot
        m.record_hand([(1, "b", 0, "none", False), (0, "b", 0, "raise", False), (1, "f", 0, "raise", False)], 1)
    assert m.mode() is None


def test_describe_labels_spots():
    s = HandState(parse_many("AsAh"), parse_many("KsKh"), parse_many("2c3d4h5s7c"), 10_000)
    pairs = []
    for tok in ("c", "b10000", "c"):
        before = HandState.__new__(HandState)
        before.__dict__.update(s.__dict__)
        before.contrib, before.street_in, before.actions = list(s.contrib), list(s.street_in), list(s.actions)
        pairs.append((before, tok))
        s.apply(tok)
    d = describe(pairs, 10_000)
    assert [x[3] for x in d] == ["none", "limp", "jam"]
    assert d[1][4] is True and d[0][4] is False


@needs_table
def test_dealer_keeps_chips_and_ends_matches(table):
    seen = []

    class Watch(SimplePlayer):
        def decide(self, s):
            return ("raise", s["max_raise"]) if "raise" in s["valid_actions"] else ("call", 0)

        def round_result(self, r):
            seen.append(sum(r["stacks"]))

    winner, hands = Dealer([Watch(), CallingStation()], stack=1_000, sb=5, bb=10, seed=3).play()
    assert winner in (0, 1) and hands >= 1
    assert all(t == 2_000 for t in seen)
    winner, hands = Dealer([RandomPlayer(1), RandomPlayer(2)], stack=1_000, sb=5, bb=10, seed=4,
                           blind_schedule=[(10, 25, 50), (20, 100, 200)]).play()
    assert winner in (0, 1)


def test_depth_routing():
    assert depth_for(12) == 25 and depth_for(50) == 50 and depth_for(100) == 100 and depth_for(300) == 200


@needs_bot
@needs_table
def test_arena_player_beats_an_always_all_in_bot(table):
    wins, hands = run_matches(lambda: ArenaPlayer(load_agents(search=False), table), AlwaysAllIn, 30, seed=11)
    assert wins >= 17


@needs_bot
@needs_table
@pytest.mark.parametrize("stack,sb,bb", [(1_000, 5, 10), (3_000, 10, 20), (500, 25, 50), (20_000, 50, 100)])
def test_arena_player_plays_legal_moves_at_any_blinds(table, stack, sb, bb):
    player = ArenaPlayer(load_agents(search=False), table)
    for opp in (RandomPlayer(3), PotRaiser(), ShoveOrFold(table, 0.5)):
        Dealer([player, opp], stack=stack, sb=sb, bb=bb, hand_cap=40, seed=stack + bb).play()
    assert player.stats["fallback"] == 0


@needs_bot
@needs_table
def test_chipzen_sdk_bot_plays_through_the_sdk(tmp_path):
    pytest.importorskip("chipzen")
    import importlib.util
    from poker_cfr.holdem.arena_sim import SDKSeat
    spec = importlib.util.spec_from_file_location("chipzen_bot", Path(__file__).resolve().parent.parent / "chipzen_bot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from poker_cfr.holdem.memory import OpponentMemory
    mod.MEMORY = OpponentMemory(tmp_path / "memory.json")
    bot = mod.GameTheoryBot()
    seat = SDKSeat(bot, opponent_name="RandomBot")
    winner, hands = Dealer([seat, RandomPlayer(5)], stack=2_000, sb=10, bb=20, hand_cap=60, seed=9).play()
    assert winner in (0, 1)
    assert bot.player.stats["fallback"] == 0
    seat.match_end()
    assert OpponentMemory(tmp_path / "memory.json").matches("RandomBot") == 1
    again = mod.GameTheoryBot()
    SDKSeat(again, opponent_name="RandomBot").match_start({}, 0)
    assert again.player.prior is not None          # the rematch starts from the memory


@needs_bot
@needs_table
def test_short_all_in_big_blind_never_gets_a_free_fold(table):
    # the big blind has 30 chips at 50/100 and posts them all: calling risks nothing it can't win back
    p = ArenaPlayer(load_agents(search=False), table)
    p.match_start({"small_blind": 50, "big_blind": 100}, 0)
    p.round_start({"hand_number": 7, "dealer_seat": 0, "your_hole_cards": ["7c", "2d"],
                   "stacks": [10_000, 30], "post_blind_stacks": [9_950, 0]})
    hist = [{"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
            {"seat": 1, "action": "post_big_blind", "amount": 30, "phase": "preflop"}]
    move = p.decide({"phase": "preflop", "board": [], "your_hole_cards": ["7c", "2d"], "pot": 80,
                     "your_stack": 9_950, "opponent_stacks": [0], "to_call": 50, "min_raise": 200,
                     "max_raise": 9_950, "valid_actions": ["fold", "call"], "action_history": hist})
    assert move == ("call", 0)
    assert p.hand.bb == 100          # a short post never lowers the blind level


@needs_table
def test_deep_stacks_solve_inside_the_clock(table):
    import time
    from poker_cfr.holdem.allin import ScaledMatchValue
    start = time.time()
    mv = ScaledMatchValue(table, 1_600, 0.6, 0.5, g=0.5, fold_f=0.5, fold_g=0.5)   # 800 big blinds each
    assert time.time() - start < 5
    call, fold = mv.all_in_or_fold(1_600, 2, 0.85, False)
    assert 0 <= fold <= call <= 1
