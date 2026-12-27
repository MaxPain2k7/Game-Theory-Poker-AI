"""Clones of the Chipzen field: the saved tables load, the clones only make legal moves,
and they keep the styles the hand histories show."""

import numpy as np
import pandas as pd

from poker_cfr.holdem.allin import PreflopTable
from poker_cfr.holdem.arena_sim import CallingStation, Dealer, RandomPlayer
from poker_cfr.holdem.field import (CHIPZEN_BLINDS, FieldClone, _key, bucket, chipzen_dealer_kw, fit_clones,
                                    load_clones)

TABLE = PreflopTable.load()
CLONES = load_clones()


class Strict(FieldClone):
    """A clone that fails the test on any move the dealer would have to fix."""

    def decide(self, s):
        a, amount = super().decide(s)
        assert a in s["valid_actions"], (a, s["valid_actions"])
        if a == "raise":
            assert min(s["min_raise"], s["max_raise"]) <= amount <= s["max_raise"], (amount, s)
        return a, amount


def test_all_eleven_bots_load():
    agents = CLONES["agents"]
    assert len(agents) == 11
    assert all(len(t) > 10 for t in agents.values())


def test_clones_only_make_legal_moves():
    for i, agent in enumerate(("Agent 02", "Agent 04", "Agent 09", "Agent 11")):
        for m in range(2):
            players = [Strict(CLONES, agent, TABLE, seed=m), RandomPlayer(seed=m)]
            Dealer(players if m else players[::-1], seed=10 * i + m, **chipzen_dealer_kw()).play()


def test_styles_survive_cloning():
    # Agent 04 never folds to a bet; Agent 07 folds nearly everything and never wins
    post = [c for k, v in CLONES["agents"]["Agent 04"].items() if k.startswith(("flop|", "turn|", "river|"))
            and "vs_bet" in k for c in v.values()]
    n, folds = sum(c["n"] for c in post), sum(c["fold"] for c in post)
    assert n > 1000 and folds / n < 0.05
    wins = sum(Dealer([FieldClone(CLONES, "Agent 07", TABLE, seed=m), CallingStation()], seed=m,
                      **chipzen_dealer_kw()).play()[0] == 0 for m in range(4))
    assert wins == 0


def test_fit_counts_and_backoff_keys():
    rows = [dict(agent="X", phase="flop", is_sb=True, facing="vs_bet", face_frac=0.5, eff_bb=50, action=a,
                 strength=0.85, frac=0.7, allin=False) for a in ("call", "call", "raise", "fold")]
    tab = fit_clones(pd.DataFrame(rows))["agents"]["X"]
    fine = tab[_key("flop", True, "vs_bet", 0.5, 50, 0)][str(bucket(0.85))]
    assert (fine["n"], fine["call"], fine["raise"], fine["fold"]) == (4, 2, 1, 1)
    assert fine["sizes"] == [[0.7, False]]
    assert tab["post"][str(bucket(0.85))]["n"] == 4          # the coarsest level sees every row


def test_blind_schedule_goes_up_every_20_hands():
    starts = [h for h, _, _ in CHIPZEN_BLINDS]
    assert starts == list(range(1, 202, 20))
    assert all(bb == 2 * sb for _, sb, bb in CHIPZEN_BLINDS)
