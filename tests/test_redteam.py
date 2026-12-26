"""The attacks that once beat the arena bot stay beaten."""

import pytest

from poker_cfr.holdem.allin import TABLE_PATH, OpponentModel, PreflopTable
from poker_cfr.holdem.arena import ArenaPlayer, blueprint_path, load_agents
from poker_cfr.holdem.arena_sim import Dealer, run_matches
from poker_cfr.holdem.redteam import Attacker, named_attackers

ready = pytest.mark.skipif(not (TABLE_PATH.exists() and blueprint_path(200).exists()), reason="needs the models")


@pytest.fixture(scope="module")
def table():
    return PreflopTable.load()


def test_a_maniac_that_folds_to_shoves_is_a_steal():
    m = OpponentModel()
    for _ in range(4):   # re-raises every raise, then folds when shoved on
        m.record_hand([(0, "b", 0, "none", False), (1, "b", 0, "raise", False),
                       (0, "b", 0, "raise", True), (1, "f", 0, "jam", False)], 1)
    assert m.mode() == "maniac"
    assert m.continues_vs_shove() < 0.25


def test_small_raises_rule_out_push_fold():
    m = OpponentModel()
    for _ in range(3):
        m.record_hand([(1, "b", 0, "none", True)], 1)
        m.record_hand([(1, "f", 0, "none", False)], 1)
    assert m.mode() == "jam"          # shoves and folds only: push/fold
    m.record_hand([(1, "b", 0, "none", False)], 1)
    assert m.mode() is None           # one small raise: not a push/fold bot after all


@ready
def test_attackers_play_legal_moves(table):
    for key, (_, make) in named_attackers(table).items():
        winner, hands = Dealer([make(), Attacker(table, seed=2)], stack=2_000, sb=10, bb=20, hand_cap=40, seed=3).play()
        assert winner in (-1, 0, 1)


@ready
@pytest.mark.parametrize("attack", ["fake_maniac", "min_raise_war"])
def test_bot_beats_the_attacks_that_used_to_beat_it(table, attack):
    # before the fixes the bot won 21% against the fake maniac and 11% against min-raise wars
    _, make = named_attackers(table)[attack]
    wins, _ = run_matches(lambda: ArenaPlayer(load_agents(search=False), table), make, 60, seed=17)
    assert wins >= 36


@ready
def test_bot_tests_a_maniac_instead_of_folding_forever(table):
    # with no data on whether a maniac calls shoves, the draws must sometimes say it folds
    player = ArenaPlayer(load_agents(search=False), table, seed=4)
    for _ in range(4):
        player.model.record_hand([(0, "b", 0, "none", False), (1, "b", 0, "raise", False),
                                  (0, "b", 0, "raise", False), (1, "b", 0, "raise", False)], 1)
    player.live = player.model
    assert player.model.mode() == "maniac"
    draws = [player._calls_vs_shove(3.0) for _ in range(200)]
    assert min(draws) < 0.2 and max(draws) > 0.6


@ready
def test_bot_beats_the_escalation_trap(table):
    from poker_cfr.holdem.redteam import EscalationTrap
    wins, _ = run_matches(lambda: ArenaPlayer(load_agents(search=False), table), lambda: EscalationTrap(table, seed=3),
                          100, seed=23)
    assert wins >= 50
