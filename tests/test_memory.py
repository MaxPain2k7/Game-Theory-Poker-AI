"""Opponent memory: what it keeps, how much it can count for, and that a broken file is harmless."""

import json

from poker_cfr.holdem.allin import OpponentModel
from poker_cfr.holdem.memory import CAP, OpponentMemory, capped, from_dict, merged, to_dict


def shover(hands):
    m = OpponentModel()
    for _ in range(hands):
        m.record_hand([(1, "b", 0, "none", True, 1.5)], 1)
    return m


def test_round_trip():
    m = shover(5)
    m.record_hand([(1, "c", 0, "jam", False, 20.0)], 1)
    back = from_dict(json.loads(json.dumps(to_dict(m))))
    assert to_dict(back) == to_dict(m)


def test_prior_is_capped_but_keeps_the_rate():
    m = capped(shover(200))
    assert m.spots["open"]["n"] == CAP
    assert m.spots["open"]["jam"] / m.spots["open"]["n"] == 1.0
    assert m.mode() == "jam"


def test_old_matches_fade():
    old = shover(10)
    new = OpponentModel()
    for _ in range(10):
        new.record_hand([(1, "f", 0, "none", False, 1.5)], 1)
    m = merged(old, new)
    assert m.spots["open"]["jam"] == 5 and m.spots["open"]["n"] == 15


def test_memory_saves_and_survives_a_broken_file(tmp_path):
    path = tmp_path / "mem.json"
    mem = OpponentMemory(path)
    assert mem.prior("bot") is None
    mem.update("bot", shover(8))
    again = OpponentMemory(path)
    assert again.matches("bot") == 1 and again.prior("bot").mode() == "jam"
    path.write_text("{not json")
    assert OpponentMemory(path).prior("bot") is None


def test_a_switch_overrides_the_memory_within_a_few_hands():
    m = capped(shover(200))
    for _ in range(12):     # it stops shoving: folds and small raises
        m.record_hand([(1, "f", 0, "none", False, 1.5)], 1)
        m.record_hand([(1, "b", 0, "none", False, 1.5)], 1)
    assert m.mode() is None


def test_binomial_check_spots_a_switch_but_not_a_quiet_stretch():
    from poker_cfr.holdem.arena import _two_sided_binomial
    assert _two_sided_binomial(0, 2, 0.97) < 0.02      # shoved every hand before, now twice it didn't
    assert _two_sided_binomial(0, 3, 0.3) > 0.3        # a 30% shover not shoving three times is normal
    assert 0 <= _two_sided_binomial(120, 500, 0.3) <= 1  # long matches don't overflow


def test_arena_player_drops_a_contradicted_prior_and_survives_garbage():
    import pytest
    from poker_cfr.holdem.allin import TABLE_PATH, PreflopTable
    from poker_cfr.holdem.arena import ArenaPlayer, blueprint_path, load_agents
    from poker_cfr.holdem.arena_sim import Dealer
    from poker_cfr.holdem.redteam import Attacker
    if not (TABLE_PATH.exists() and blueprint_path(200).exists()):
        pytest.skip("needs the models")
    table = PreflopTable.load()
    p = ArenaPlayer(load_agents(search=False), table, prior=capped(shover(50)))
    assert p.model.mode() == "jam"
    Dealer([p, Attacker(table, seed=1)], stack=10_000, sb=50, bb=100, hand_cap=12, seed=2).play()
    assert p.stats.get("prior_dropped") == 1 and p.model.mode() != "jam"
    p.round_result({"action_history": [{"seat": 7, "action": "explode"}]})   # nonsense: ignored
    p.round_result(None)


def test_river_showdowns_survive_memory():
    from poker_cfr.holdem.allin import OpponentModel
    from poker_cfr.holdem.memory import from_dict, to_dict
    m = OpponentModel()
    m.river_shown = [8, 15]
    back = from_dict(to_dict(m))
    assert back.river_shown == [8, 15]
    assert 0.45 < back.weak_river_share() < 0.55
