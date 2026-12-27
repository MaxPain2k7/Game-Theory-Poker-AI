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
  * FoldExploiter: learns during the match how often the bot folds to each kind
    of bet and bluffs wherever that beats the break-even fold rate.
  * EscalationTrap: plays like a maniac that folds to shoves while pots are
    small, so the bot starts inflating pots with any hand, then calls in big ones.
  * Fuzzer: legal moves with the amounts most likely to break a rescaled replay.

Attacker is a parametrized family that covers all of these and more, for an
automatic search over attackers (arena_redteam.py).
"""

from __future__ import annotations

import collections

import numpy as np

from .arena_sim import SimplePlayer
from .cards import parse, preflop_class
from .evaluator import equity_sampled, river_strength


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


class BigPotCaller(Attacker):
    """The reddit exploit against fixed "GTO" bots: over-fold small pots, over-call big ones.

    A balanced strategy bluffs big pots at the rate that makes calling break even against
    a caller who calls at the balanced rate. A bot that calls far wider once the pot is
    big makes those bluffs lose, and folding more in small pots gives up little. Its own
    bets are value only, so it gives nothing back when it bets.
    """

    def __init__(self, table, seed=0, big_bb=20.0, big_eq=0.35, small_margin=0.15, name="big pot caller", **params):
        super().__init__(table, seed=seed, name=name, post_bluff=0.0, post_bet_eq=0.7, vs_raise_call=0.35, **params)
        self.big_bb, self.big_eq, self.small_margin = big_bb, big_eq, small_margin

    def decide(self, s):
        facing = self._facing(s)
        if s["phase"] == "preflop" or facing not in ("raise", "shove"):
            return super().decide(s)
        x = self._strength(s)
        odds = s["to_call"] / max(s["pot"] + s["to_call"], 1)
        big = s["pot"] + s["to_call"] >= self.big_bb * self.bb or s["to_call"] >= 0.75 * max(s["pot"] - s["to_call"], 1)
        if x >= self.p["post_shove_eq"]:
            return self._act(s, "raise", s["max_raise"])
        if big:
            return self._act(s, "call") if x >= self.big_eq else self._act(s, "fold")
        return self._act(s, "call") if x >= odds + self.small_margin else self._act(s, "fold")


class PreflopPresser(Attacker):
    """Min re-raises our opens and raises our limps with most hands; plays honest after the flop."""
    def __init__(self, table, seed=0, rr=0.75, limp_raise=1.0, cbet_bluff=0.3, **kw):
        super().__init__(table, seed=seed, name="presser", open_raise=0.75, open_call=1.01, open_size=2.5, post_bluff=cbet_bluff, post_size=0.4, **kw)
        self.rr, self.limp_raise = rr, limp_raise
    def decide(self, s):
        if s["phase"] != "preflop":
            return super().decide(s)
        f = self._facing(s); x = self._strength(s)
        if f == "limp":
            return self._act(s, "raise", int(4 * self.bb)) if x < self.limp_raise else self._act(s, "check")
        if f == "raise":
            n_raises = sum(1 for h in s["action_history"] if h["phase"] == "preflop" and h["action"] == "raise")
            if n_raises <= 1:      # our open: re-raise by the minimum with most hands
                if x < self.rr: return self._act(s, "raise", s["min_raise"])
                return self._act(s, "call") if x < min(1.0, self.rr + 0.15) else self._act(s, "fold")
            return self._act(s, "call") if x < 0.25 else self._act(s, "fold")    # we fought back
        return super().decide(s)


def _size_bucket(frac):
    return 0 if frac < 0.4 else 1 if frac < 0.8 else 2 if frac < 1.5 else 3

class SizeReader(Attacker):
    """Learns how strong our bot's hands are behind each bet size, from showdowns, and calls or folds on that."""
    def __init__(self, table, seed=0, margin=0.0, min_seen=3, **kw):
        super().__init__(table, seed=seed, name="size reader", **kw)
        self.shown = collections.defaultdict(list)    # (street, size bucket) -> strengths of our shown hands
        self.margin, self.min_seen = margin, min_seen
        self.our_bets = []
    def round_start(self, state):
        super().round_start(state); self.our_bets = []; self.board = []
    def decide(self, s):
        self.board = list(s["board"])
        if s["phase"] != "preflop" and s["to_call"] > 0:
            frac = s["to_call"] / max(s["pot"] - s["to_call"], 1)
            key = (s["phase"], _size_bucket(frac)); self.our_bets.append(key)
            seen = self.shown[key]
            if len(seen) >= self.min_seen:
                cards = [parse(c) for c in s["your_hole_cards"]]; b = [parse(c) for c in s["board"]]
                if len(b) == 5:
                    mine = float(river_strength(cards[0], cards[1], np.array(b, np.int64)))
                else:
                    mine = self._strength(s)
                beat = np.mean([v < mine for v in seen])
                odds = s["to_call"] / (s["pot"] + s["to_call"])
                return self._act(s, "call") if beat >= odds + self.margin else self._act(s, "fold")
        return super().decide(s)
    def round_result(self, result):
        sd = result.get("showdown") or []
        ours = [x for x in sd if int(x.get("seat", -1)) != self.seat]
        if not ours or not self.our_bets: return
        board = self.board
        if len(board) != 5: return
        h = [parse(c) for c in ours[0]["hole_cards"]]
        st = float(river_strength(h[0], h[1], np.array([parse(c) for c in board], np.int64)))
        for key in set(self.our_bets): self.shown[key].append(st)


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
        "fold_exploiter": ("learns how often the bot folds to each bet and bluffs where it pays",
                           lambda: FoldExploiter(table, seed=3)),
        "escalation_trap": ("min-raises like a maniac, folds shoves in small pots, calls them in big ones",
                            lambda: EscalationTrap(table, seed=3)),
        "rational_maniac": ("min-raises everything and calls every shove the pot odds justify",
                            lambda: EscalationTrap(table, seed=3, fold_small=False)),
        "fuzzer": ("random moves with the bet sizes most likely to break a parser", lambda: Fuzzer(seed=3)),
        "preflop_presser": ("min re-raises half our opens and raises every limp",
                            lambda: PreflopPresser(table, seed=6, rr=0.5, limp_raise=1.0, cbet_bluff=0.3)),
        "size_reader": ("learns how strong we are behind each bet size from showdowns",
                        lambda: SizeReader(table, seed=7, margin=-0.05, min_seen=2)),
        "big_pot_caller": ("folds small pots, calls big ones with 40% equity, bets only for value",
                           lambda: BigPotCaller(table, seed=5, big_bb=25, big_eq=0.4, small_margin=0.05)),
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


class Fuzzer(SimplePlayer):
    """Legal but nasty inputs: random actions with the amounts most likely to trip up a
    parser or a rescaled replay (min raise, all-in, all-in minus a chip, min raise plus
    one, odd numbers), plus the occasional timeout-style check or fold."""
    name = "fuzzer"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def decide(self, s):
        v = s["valid_actions"]
        r = self.rng.random()
        if "raise" in v and r < 0.55:
            lo, hi = min(s["min_raise"], s["max_raise"]), s["max_raise"]
            picks = [lo, hi, hi - 1, lo + 1, (lo + hi) // 2, lo + int(self.rng.integers(0, max(hi - lo, 1))),
                     int(lo * 1.01) + 1, hi - 2]
            amt = int(picks[int(self.rng.integers(len(picks)))])
            return "raise", int(min(max(amt, lo), hi))
        if r < 0.85:
            return ("call", 0) if "call" in v else ("check", 0)
        return ("fold", 0) if "fold" in v else ("check", 0)


def _street_pots(history):
    """Walk an action history and yield (entry, pot before it, bet to match before it)."""
    pot, street_bet, phase, current = 0, {}, None, 0
    for e in history:
        if e["phase"] != phase:
            phase, street_bet, current = e["phase"], {}, 0
        yield e, pot, current
        a, amt, seat = e["action"], int(e["amount"]), e["seat"]
        if a in ("post_small_blind", "post_big_blind", "post_ante", "call"):
            street_bet[seat] = street_bet.get(seat, 0) + amt
            pot += amt
            current = max(current, street_bet[seat])
        elif a == "raise":
            pot += amt - street_bet.get(seat, 0)
            street_bet[seat] = amt
            current = max(current, amt)


class FoldExploiter(Attacker):
    """Learns during the match how often the bot folds to each kind of bet and bluffs
    wherever that beats the break-even fold rate. Value bets its strong hands, checks
    or calls the middle by pot odds against a random hand."""

    SIZES = {"small": 0.5, "pot": 1.0, "shove": None}

    def __init__(self, table, seed=0, explore=0.1):
        super().__init__(table, seed=seed, name="fold exploiter")
        self.explore = explore
        self.folds = {}                 # (street, kind) -> [folds, chances]

    def match_start(self, config, seat):
        super().match_start(config, seat)
        self.folds = {}

    def _rate(self, key):
        k, n = self.folds.get(key, (0, 0))
        return (k + 0.3 * 2) / (n + 2)

    def round_result(self, result):
        hist = result["action_history"]
        pending = None
        for e, pot, current in _street_pots(hist):
            if e["action"].startswith("post"):
                continue
            if pending is not None and e["seat"] != self.seat and e["phase"] == pending[0]:
                rec = self.folds.setdefault(pending, [0, 0])
                rec[0] += e["action"] == "fold"
                rec[1] += 1
                pending = None
            if e["seat"] == self.seat and e["action"] == "raise":
                size = (int(e["amount"]) - current) / max(pot + current, 1)
                kind = "shove" if size > 2.5 else "pot" if size > 0.7 else "small"
                pending = (e["phase"], kind)

    def decide(self, s):
        v, pot, phase = s["valid_actions"], s["pot"], s["phase"]
        facing = self._facing(s)
        x = self._strength(s)
        if phase == "preflop":
            strong, ok = x < 0.08, x < 0.45
            if facing == "shove":
                return self._act(s, "call") if x < 0.1 else self._act(s, "fold")
        else:
            strong, ok = x >= 0.7, x >= 0.5
        if facing in ("raise", "shove"):
            odds = s["to_call"] / max(pot + s["to_call"], 1)
            eq = (1 - x) if phase == "preflop" else x
            if strong and "raise" in v:
                return self._act(s, "raise", s["max_raise"] if facing == "shove" else 3 * (s["to_call"] + s["max_raise"] - s["your_stack"]))
            bluff = self._best_bluff(s)
            if bluff and not ok:
                return bluff
            return self._act(s, "call") if eq >= odds else self._act(s, "fold")
        if strong:
            return self._act(s, "raise", int(0.75 * pot) + s["to_call"] if phase != "preflop" else int(3 * self.bb))
        bluff = self._best_bluff(s)
        if bluff:
            return bluff
        if phase == "preflop" and ok:
            return self._act(s, "raise", int(2.5 * self.bb))
        return self._act(s, "check")

    def _best_bluff(self, s):
        """The bet with the best bluff value against the learned fold rates, or None."""
        if "raise" not in s["valid_actions"]:
            return None
        pot, phase = s["pot"], s["phase"]
        best, best_ev = None, 0.0
        for kind, frac in self.SIZES.items():
            risk = s["max_raise"] - (s["max_raise"] - s["your_stack"]) if frac is None else max(frac * pot, s["min_raise"])
            f = self._rate((phase, kind))
            ev = f * pot - (1 - f) * risk
            if ev > best_ev:
                best, best_ev = kind, ev
        if best is None and self.rng.random() < self.explore:
            best = ["small", "pot"][int(self.rng.integers(2))]
        if best is None:
            return None
        if best == "shove":
            return self._act(s, "raise", s["max_raise"])
        bet_to = (s["max_raise"] - s["your_stack"]) + s["to_call"] + int(self.SIZES[best] * (pot + s["to_call"]))
        return self._act(s, "raise", bet_to)


class EscalationTrap(Attacker):
    """Gets filed as a maniac that folds to shoves, then calls shoves in big pots.

    With fold_small=False it is a "rational maniac": min-raises everything and calls
    every shove the pot odds justify against a random hand.

    It re-raises every raise by the minimum. Facing a shove it folds while the pot is
    small, so the bot learns that shoving wins. Once the pot is big, it calls whenever
    the pot odds say it should against a random hand, which is exactly what the bot's
    escalate-then-shove line runs into."""

    def __init__(self, table, seed=0, big_pot_bb=12, fold_small=True):
        super().__init__(table, seed=seed, name="escalation trap" if fold_small else "rational maniac",
                         min_raises=True)
        self.big = big_pot_bb
        self.fold_small = fold_small

    def decide(self, s):
        if self._facing(s) == "shove":
            dead = [pot for _, pot, _ in _street_pots(s["action_history"])][-1]   # the pot before our shove
            if self.fold_small and dead < self.big * self.bb:
                return self._act(s, "fold")
            cards = [parse(c) for c in s["your_hole_cards"]]
            b = [parse(c) for c in s["board"]]
            bd = np.zeros(5, np.int64)
            bd[:len(b)] = b
            eq = float(equity_sampled(cards[0], cards[1], bd, len(b), 400))
            odds = s["to_call"] / max(s["pot"] + s["to_call"], 1)
            return self._act(s, "call") if eq >= odds else self._act(s, "fold")
        return super().decide(s)
