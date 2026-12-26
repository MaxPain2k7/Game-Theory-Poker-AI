"""Attackers built to beat the arena bot, knowing exactly how it works.

Each one goes after something specific in arena.py and allin.py:

  * BaitSwitch: shoves every hand until the bot files it as a shover, then
    shoves only its best hands. A model that remembers every hand equally keeps
    calling as if the shoves were still random.
  * FakeManiac: re-raises the first couple of times, which gets it filed as a
    maniac (against which every raise is shove or fold), then min-raises every
    hand and folds to shoves.
  * FakeStation: calls everything at first, which gets it filed as a calling
    station (against which the bot stops bluffing and bets big only with strong
    hands), then folds to big bets and bets whenever the bot checks.
  * MinRaiseWar: min-raises whenever it can, to push the bot past the raise caps
    of its betting tree, where it falls back to a simple pot odds rule.
  * ArenaLBR: Local Best Response, using the bot's own 100bb blueprint to track
    its range. It is what an attacker with the code would run.

Attacker is a parametrized family that covers all of these and more, for an
automatic search over attackers (arena_redteam.py).
"""

from __future__ import annotations

import numpy as np

from .arena_sim import SimplePlayer
from .cards import parse, preflop_class
from .evaluator import equity_sampled


class Attacker(SimplePlayer):
    """A rule-based bot with an optional bait phase.

    Preflop it sorts hands by strength (share of hands that are better) and acts on
    thresholds; after the flop it acts on its equity against a random hand. During
    the first `bait_hands` hands it plays a bait style instead:
      "shove": shove everything, "call": call everything and never raise,
      "reraise": min-raise or re-raise everything and never fold.
    """

    DEFAULT = dict(
        bait=None, bait_hands=0,
        open_shove=0.0, open_raise=0.7, open_call=0.9, open_size=2.5,       # first move on the button
        vs_limp_shove=0.0, vs_limp_raise=0.4, vs_limp_size=3.0,            # big blind after a limp
        vs_raise_shove=0.05, vs_raise_reraise=0.1, vs_raise_call=0.45, reraise_mult=3.0,
        vs_shove_call=0.08,
        post_bet_eq=0.6, post_bluff=0.2, post_size=0.66, post_shove_eq=0.9,
        post_raise_eq=0.8, post_call_margin=0.0, post_vs_jam_eq=0.6,
        min_raises=False,
    )

    def __init__(self, table, seed=0, name="attacker", **params):
        self.table = table
        self.p = {**self.DEFAULT, **params}
        self.rng = np.random.default_rng(seed)
        self.name = name
        better = np.cumsum(table.count[table.order]) / table.count.sum()
        self.share = np.empty(169)
        self.share[table.order] = better - table.count[table.order] / table.count.sum() / 2

    def match_start(self, config, seat):
        self.seat = seat
        self.hands = 0

    def round_start(self, state):
        self.hole = state["your_hole_cards"]
        self.hands += 1
        self.bb = max([a - b for a, b in zip(state["stacks"], state["post_blind_stacks"])] or [100]) or 100

    # ---- helpers
    @staticmethod
    def _act(s, a, amt=0):
        v = s["valid_actions"]
        if a == "raise":
            if "raise" not in v:
                return ("call", 0) if "call" in v else ("check", 0)
            lo, hi = min(s["min_raise"], s["max_raise"]), s["max_raise"]
            return "raise", int(min(max(amt, lo), hi))
        if a == "fold" and "check" in v:
            return "check", 0
        if a in ("call", "check"):
            return ("call", 0) if "call" in v else ("check", 0)
        return a, 0

    def _strength(self, s):
        cards = [parse(c) for c in s["your_hole_cards"]]
        if not s["board"]:
            return self.share[preflop_class(*cards)]                 # 0 = best hand
        b = [parse(c) for c in s["board"]]
        bd = np.zeros(5, np.int64)
        bd[:len(b)] = b
        return float(equity_sampled(cards[0], cards[1], bd, len(b), 300))

    def _facing(self, s):
        """'none', 'limp', 'raise' or 'shove' for this decision."""
        hist = [h for h in s["action_history"] if h["phase"] == s["phase"] and not h["action"].startswith("post")]
        if s["to_call"] > 0 and s["opponent_stacks"] and s["opponent_stacks"][0] == 0:
            return "shove"
        if s["to_call"] > 0 and s["to_call"] >= 0.6 * (s["your_stack"]):
            return "shove"
        if s["phase"] == "preflop":
            if not hist:
                return "none"
            if s["to_call"] == 0:
                return "limp"
        return "raise" if s["to_call"] > 0 else "none"

    def _bait(self, s):
        style = self.p["bait"]
        if style == "shove":
            return self._act(s, "raise", s["max_raise"])
        if style == "call":
            return self._act(s, "call")
        # reraise: smallest raise every time, never fold
        return self._act(s, "raise", s["min_raise"])

    # ---- deciding
    def decide(self, s):
        if self.p["bait"] and self.hands <= self.p["bait_hands"]:
            return self._bait(s)
        p, bb = self.p, self.bb
        facing = self._facing(s)
        x = self._strength(s)
        if self.p["min_raises"] and facing != "shove":
            return self._act(s, "raise", s["min_raise"])
        if s["phase"] == "preflop":
            if facing == "shove":
                return self._act(s, "call") if x < p["vs_shove_call"] else self._act(s, "fold")
            if facing == "none":
                if x < p["open_shove"]:
                    return self._act(s, "raise", s["max_raise"])
                if x < p["open_raise"]:
                    return self._act(s, "raise", int(p["open_size"] * bb))
                return self._act(s, "call") if x < p["open_call"] else self._act(s, "fold")
            if facing == "limp":
                if x < p["vs_limp_shove"]:
                    return self._act(s, "raise", s["max_raise"])
                if x < p["vs_limp_raise"]:
                    return self._act(s, "raise", int(p["vs_limp_size"] * bb))
                return self._act(s, "check")
            if x < p["vs_raise_shove"]:
                return self._act(s, "raise", s["max_raise"])
            if x < p["vs_raise_reraise"]:
                cur = s["to_call"] + (s["max_raise"] - s["your_stack"])
                return self._act(s, "raise", int(p["reraise_mult"] * cur))
            return self._act(s, "call") if x < p["vs_raise_call"] else self._act(s, "fold")
        # after the flop, x is equity against a random hand
        if facing == "shove":
            return self._act(s, "call") if x >= p["post_vs_jam_eq"] else self._act(s, "fold")
        if facing == "raise":
            if x >= p["post_raise_eq"]:
                return self._act(s, "raise", s["max_raise"] if x >= p["post_shove_eq"] else s["min_raise"])
            odds = s["to_call"] / max(s["pot"] + s["to_call"], 1)
            return self._act(s, "call") if x >= odds + p["post_call_margin"] else self._act(s, "fold")
        if x >= p["post_shove_eq"]:
            return self._act(s, "raise", s["max_raise"])
        if x >= p["post_bet_eq"] or self.rng.random() < p["post_bluff"]:
            return self._act(s, "raise", int(p["post_size"] * s["pot"]))
        return self._act(s, "check")


def named_attackers(table):
    """The hand-written attacks, as factories."""
    return {
        "bait_switch": ("shoves 8 hands, then only its best 8%", lambda: Attacker(
            table, bait="shove", bait_hands=8, open_shove=0.08, open_raise=0.0, open_call=0.0,
            vs_limp_shove=0.08, vs_limp_raise=0.0, vs_raise_shove=0.08, vs_raise_reraise=0.0, vs_raise_call=0.0,
            vs_shove_call=0.08, name="bait and switch")),
        "fake_maniac": ("re-raises twice, then min-raises everything and folds to shoves", lambda: Attacker(
            table, bait="reraise", bait_hands=2, open_raise=1.0, open_size=2.0, vs_limp_raise=1.0, vs_limp_size=2.0,
            vs_raise_reraise=1.0, reraise_mult=2.0, vs_raise_shove=0.0, vs_shove_call=0.06,
            post_bet_eq=0.0, post_size=0.25, post_raise_eq=0.0, post_shove_eq=0.95, post_vs_jam_eq=0.75,
            name="fake maniac")),
        "fake_station": ("calls everything for 10 hands, then folds to big bets and bets into checks", lambda: Attacker(
            table, bait="call", bait_hands=10, post_bet_eq=0.0, post_bluff=1.0, post_size=0.75,
            post_call_margin=0.25, post_vs_jam_eq=0.75, name="fake station")),
        "min_raise_war": ("min-raises whenever it can", lambda: Attacker(
            table, min_raises=True, vs_shove_call=0.1, post_vs_jam_eq=0.7, name="min-raise war")),
    }


class ArenaLBR:
    """Local Best Response as an arena player: tracks the arena bot's range with the
    100bb blueprint (what an attacker with the code would assume it plays) and
    bets pot or all-in on the turn and river when that is worth the most."""

    def __init__(self, table, blueprint_depth=100):
        from .agents import CFRAgent
        from .arena import ArenaPlayer, blueprint_path
        from .lbr import LBRAgent

        bot = CFRAgent.from_file(blueprint_path(blueprint_depth), seed=3)
        self.lbr = LBRAgent(bot)
        self.name = "local best response"
        # an ArenaPlayer that only ever asks LBR, so it gets the same rescaling and replay
        self.player = ArenaPlayer({blueprint_depth: _Shim(self.lbr, bot)}, table, shover_defense=False)

    def match_start(self, config, seat):
        self.player.match_start(config, seat)

    def round_start(self, state):
        self.player.round_start(state)

    def decide(self, s):
        return self.player.decide(s)

    def round_result(self, result):
        pass


class _Shim:
    """Fills the blueprint's memo with its own reading of the opponent's real moves, then asks LBR."""

    def __init__(self, lbr, bot):
        self.lbr, self.bot = lbr, bot

    def new_hand(self):
        self.lbr.new_hand()
        self.bot.new_hand()

    def act(self, state, seat):
        from .engine import HandState
        replay = HandState(state.hole[0], state.hole[1], state.full_board, state.stack)
        node, t = 0, self.bot.tree
        for i, (actor, token, _) in enumerate(state.actions):
            if t.is_terminal[node] or t.player[node] != actor:
                break
            if self.bot.memo.get(i) is None:
                opts = self.bot._translation_options(node, replay, token)
                if not opts:
                    break
                self.bot.memo[i] = max(opts, key=lambda o: o[1])[0]
            node = int(t.child[node, self.bot.memo[i]])
            replay.apply(token)
        return self.lbr.act(state, seat)
