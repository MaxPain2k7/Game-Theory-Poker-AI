"""Playing heads up no-limit matches on an arena like Chipzen.

Arena matches differ from the game the blueprints were trained on in three ways:

  * Any blinds, any stacks and blinds that go up during the match. Every hand is
    rescaled so the big blind is 100 chips, and the effective stack (the smaller
    of the two) decides which blueprint plays: 25, 50, 100 or 200 big blinds.
  * Elimination. The match goes on until one bot has every chip, so all-in
    decisions against shove-heavy opponents maximise the chance of winning the
    match (allin.MatchValue), not chips.
  * Unknown opponents, some of which shove every hand. OpponentModel counts how
    often this one shoves in each kind of spot.

ArenaPlayer only works with plain values (dicts and lists in the arena's wire
format), so it can be tested without a server. chipzen_bot.py wraps it in the
Chipzen SDK's Bot class.

Routing for each decision:
  1. Under 10 big blinds before the flop, the small blind plays the push/fold
     equilibrium (or the match-value answer against a shover).
  2. Facing a shove, against a shover: call when calling wins the match more
     often than folding. Against an opponent that shoves more than normal: call
     when the equity against its estimated range beats the pot odds.
  3. First move on the button against a shover: fold, shove or a small open, by match value.
  4. After the flop against a calling station: no bluffs, big value bets.
  5. Everything else: the blueprint for this depth, with search on the river.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .allin import JAM_SHARE, OpponentModel, PreflopTable, ScaledMatchValue, describe, push_fold
from .betting import BB
from .cards import parse, preflop_class
from .engine import HandState
from .lbr import showdown_equity
from .search import COMBOS, _equity_all, _river_all, valid_mask

MODELS = Path(__file__).resolve().parents[2] / "models"
DEPTHS = (25, 50, 100, 200)           # blueprint depths in big blinds
PUSH_FOLD_BB = 10.0                   # at or below this the small blind only shoves or folds
_MV_CACHE = {}                        # solved match values and push/fold ranges, shared by every match
_PF_CACHE = {}
WEAK_RIVER = 0.45                     # a shown river hand beating less than this share of hands is weak
RIVER_MIN_SEEN = 3                    # shown river bets before the river catcher acts
RIVER_WEAK = 0.4                      # share of weak ones that makes it act
CALLER_MIN_SEEN = 8                   # our bets it has faced before the no-bluff rule trusts its fold rate
CALLER_MARGIN = 0.05                  # how far below break even its fold rate must be before bluffs stop


def depth_for(stack_bb):
    """The blueprint depth to use at this effective stack."""
    for lo, d in ((35, 25), (70, 50), (140, 100)):
        if stack_bb <= lo:
            return d
    return 200


def blueprint_path(depth):
    return MODELS / ("holdem_bot.npz" if depth == 200 else f"holdem_bot_{depth}bb.npz")


@dataclass
class Hand:
    """What the player knows about the hand in progress, in the arena's own chips."""
    number: int
    dealer: int
    hole: list
    stacks: list          # both seats' stacks before the blinds
    bb: int
    sb: int


class ArenaPlayer:
    def __init__(self, agents: dict, table: PreflopTable, seed: int = 0, shover_defense: bool = True,
                 match_value: bool = True, prior: OpponentModel | None = None):
        """agents: {depth in big blinds: agent with new_hand() and act(state, seat)}.
        shover_defense=False plays the blueprint everywhere (for comparisons)."""
        self.agents = agents
        self.table = table
        self.rng = np.random.default_rng(seed)
        self.defense = shover_defense
        self.use_match_value = match_value
        self.model = copy.deepcopy(prior) if prior is not None else OpponentModel()   # memory + finished hands
        self.this_match = OpponentModel()     # finished hands of this match only, for the memory
        self.prior = prior                    # the remembered part, until this match contradicts it
        self.live = self.model                # plus the hand in progress, while deciding
        self.me = 0
        self.hand: Hand | None = None
        self.config = {}
        self.small_shown = (0, 0)             # showdowns after small-bet defense calls: (count, strong hands)
        self.small_call_hand = None
        self.last_board = []
        self.decisions = []
        self.stats = {"blueprint": 0, "push_fold": 0, "match_value": 0, "exploit_call": 0, "station": 0, "fallback": 0}

    # ---- match and hand events
    def set_prior(self, prior: OpponentModel | None):
        """Start from what past matches showed about this opponent."""
        self.model = copy.deepcopy(prior) if prior is not None else OpponentModel()
        self.this_match = OpponentModel()
        self.prior = prior

    def match_start(self, game_config: dict, your_seat: int):
        self.config = dict(game_config or {})
        self.me = int(your_seat)
        self.bb_level = 0

    def round_start(self, state: dict):
        stacks = [int(s) for s in state.get("stacks", [])]
        posted = [a - b for a, b in zip(stacks, state.get("post_blind_stacks", stacks) or stacks)]
        bb, sb = self._blind_level(max(posted) if posted else 0)
        self.hand = Hand(int(state.get("hand_number", 0)), int(state.get("dealer_seat", 0)),
                         list(state.get("your_hole_cards", [])), stacks, bb, sb)
        for a in self.agents.values():
            a.new_hand()
        self.decisions = []

    def round_result(self, result: dict):
        """Learn from the finished hand. Like decide, it never lets an error escape."""
        try:
            self._round_result(result)
        except Exception:
            self.stats["error"] = self.stats.get("error", 0) + 1

    def _round_result(self, result: dict):
        if self.hand is None:
            return
        if self.small_call_hand == self.hand.number:
            # we called a small bet: if it went to showdown, was the bettor strong?
            self.small_call_hand = None
            shown = [x for x in (result.get("showdown") or []) if int(x.get("seat", -1)) != self.me]
            if shown and len(self.last_board) == 5 and shown[0].get("hole_cards"):
                opp = [parse(c) for c in shown[0]["hole_cards"]]
                bd = np.array([parse(c) for c in self.last_board], np.int64)
                mask = valid_mask(list(bd))
                for c in opp:
                    mask &= (COMBOS[:, 0] != c) & (COMBOS[:, 1] != c)
                strength = _river_all(COMBOS, mask, bd).astype(np.float64)
                from .evaluator import river_strength
                theirs = river_strength(opp[0], opp[1], bd)
                beats = float((strength[mask] < theirs).mean())
                n, strong = self.small_shown
                self.small_shown = (n + 1, strong + (beats >= 0.7))
        try:
            replay = self._replay(result.get("action_history", []), board=[], hole=None)
        except ValueError:
            return
        if replay is None:
            return
        state, pairs, eff = replay
        opp_e = 1 - self._hero_engine_seat()
        moves = describe(pairs, state.stack)
        self.model.record_hand(moves, opp_e)
        self.this_match.record_hand(moves, opp_e)
        self._record_river_bet(result)
        self._check_prior()

    def _record_river_bet(self, result):
        """If the opponent bet the river and showed its hand, note whether it was weak."""
        bet_river = any(int(e.get("seat", -1)) != self.me and e.get("phase") == "river" and e.get("action") == "raise"
                        for e in result.get("action_history", []))
        shown = [x for x in (result.get("showdown") or []) if int(x.get("seat", -1)) != self.me]
        if not bet_river or not shown or not shown[0].get("hole_cards") or len(self.last_board) != 5:
            return
        from .evaluator import river_strength
        opp = [parse(c) for c in shown[0]["hole_cards"]]
        st = river_strength(opp[0], opp[1], np.array([parse(c) for c in self.last_board], np.int64))
        for m in (self.model, self.this_match):
            m.river_shown[0] += st < WEAK_RIVER
            m.river_shown[1] += 1

    def _check_prior(self):
        """Drop the remembered prior once this match says the opponent has changed.

        For each rate the modes are built on (preflop shoves, re-raises and folds when
        facing a raise, calls when shoved on), it asks how likely this match's counts
        would be if the opponent still had the remembered rate. If any is below 2%,
        the opponent is judged on this match alone. A bot that shoved every hand last
        match and hasn't shoved in two hands now fails at once; a 30% shover that
        hasn't shoved in three hands is nothing unusual and keeps its prior."""
        if self.prior is None:
            return
        old, new = self.prior, self.this_match
        pre = ("open", "vs_limp", "vs_raise")
        tests = [
            (sum(old.spots[k]["jam"] for k in pre), sum(old.spots[k]["n"] for k in pre),
             sum(new.spots[k]["jam"] for k in pre), sum(new.spots[k]["n"] for k in pre)),
            (old.vs_bet[1], old.vs_bet[2], new.vs_bet[1], new.vs_bet[2]),
            (old.vs_bet[0], old.vs_bet[2], new.vs_bet[0], new.vs_bet[2]),
            (old.vs_jam[0], old.vs_jam[1], new.vs_jam[0], new.vs_jam[1]),
        ]
        for k0, n0, k1, n1 in tests:
            if n0 < 3 or n1 < 1:
                continue
            rate = (k0 + 0.5) / (n0 + 1.0)
            if _two_sided_binomial(int(round(k1)), int(round(n1)), rate) < 0.02:
                self.model = copy.deepcopy(new)
                self.prior = None
                self.stats["prior_dropped"] = self.stats.get("prior_dropped", 0) + 1
                return

    # ---- the hand on the bot's own engine
    def _hero_engine_seat(self):
        return 0 if self.me == self.hand.dealer else 1

    def _blind_level(self, posted_big=0, posted_small=0):
        """(big blind, small blind) right now.

        Nothing in the protocol states the current level: it shows up only in the posts,
        and a big blind short of chips posts less than the level (it is all-in for what
        it has). Blinds only ever go up, so the level is the largest post seen this match,
        with the small blind's post scaled up by the configured ratio."""
        cfg_bb = int(self.config.get("big_blind", 0) or 0)
        cfg_sb = int(self.config.get("small_blind", 0) or 0)
        ratio = cfg_bb / cfg_sb if cfg_bb and cfg_sb else 2.0
        level = max(getattr(self, "bb_level", 0), cfg_bb, int(posted_big), int(round(posted_small * ratio)))
        if level <= 0:
            level = BB
        self.bb_level = level
        return level, max(1, int(round(level / ratio)))

    def _blinds(self, history):
        sb = bb = 0
        for e in history:
            if e.get("action") == "post_small_blind":
                sb = int(e.get("amount", 0))
            elif e.get("action") == "post_big_blind":
                bb = int(e.get("amount", 0))
        big, small = self._blind_level(bb, sb)
        return small, big

    def _effective(self):
        h = self.hand
        opp = [s for i, s in enumerate(h.stacks) if i != self.me]
        return min([h.stacks[self.me]] + opp) if opp else h.stacks[self.me]

    def _replay(self, history, board, hole):
        """Replay the hand so far on the engine, rescaled to a 100 chip big blind.

        Returns (engine state, [(state before, token)], effective stack in arena chips),
        or None if the hand can't be followed (for example a seat posted less than a
        full blind)."""
        h = self.hand
        eff = self._effective()
        scale = BB / h.bb
        stack = int(round(eff * scale))
        if stack <= BB:
            return None
        hero_e = self._hero_engine_seat()
        mine = [parse(c) for c in (hole or h.hole)]
        used = set(mine) | {parse(c) for c in board}
        filler = [c for c in range(52) if c not in used]
        other = filler[:2]
        full_board = [parse(c) for c in board] + filler[2:2 + 5 - len(board)]
        holes = (mine, other) if hero_e == 0 else (other, mine)
        state = HandState(holes[0], holes[1], full_board, stack)
        pairs = []
        dealer = h.dealer
        for e in history:
            act = e.get("action")
            if act in ("post_small_blind", "post_big_blind", "post_ante"):
                continue
            if state.over:
                break
            seat_e = 0 if int(e.get("seat", -1)) == dealer else 1
            if seat_e != state.to_act:
                self.stats["desync"] = self.stats.get("desync", 0) + 1
                return None
            if act == "fold":
                token = "f" if state.to_call() > 0 else "k"
            elif act == "check":
                token = "k" if state.to_call() == 0 else "c"
            elif act == "call":
                token = "c" if state.to_call() > 0 else "k"
            elif act == "raise":
                bounds = state.raise_bounds()
                if bounds is None:
                    token = "c" if state.to_call() > 0 else "k"
                else:
                    n = int(round(int(e.get("amount", 0)) * scale))
                    token = f"b{min(max(n, bounds[0]), bounds[1])}"
            else:
                self.stats["desync"] = self.stats.get("desync", 0) + 1
                return None
            before = _snapshot(state)
            state.apply(token)
            pairs.append((before, token))
        return state, pairs, eff

    # ---- deciding
    def decide(self, s: dict):
        """s: the turn state (phase, board, your_hole_cards, pot, your_stack, to_call,
        min_raise, max_raise, action_history) plus valid_actions. Returns (action, amount)."""
        valid = list(s.get("valid_actions", []))
        start = time.time()
        before = dict(self.stats)
        searches = sum(getattr(a, "searches", 0) for a in self.agents.values())
        try:
            out = self._decide(s, valid)
        except Exception:                      # never lose a match to a bug: play it safe
            self.stats["fallback"] += 1
            self.stats["error"] = self.stats.get("error", 0) + 1
            out = ("check", 0) if "check" in valid else ("fold", 0)
        try:
            self._note(s, out, before, searches, time.time() - start)
        except Exception:
            pass
        return out

    def _note(self, s, out, before, searches, took):
        """One record per decision for the hand log: the spot, what we did and why."""
        rules = [k for k, v in self.stats.items() if v != before.get(k, 0)]
        if sum(getattr(a, "searches", 0) for a in self.agents.values()) > searches:
            rules.append("river_search")
        try:
            mode = self.live.mode() if self.live is not None else None
        except Exception:
            mode = None
        self.decisions.append({
            "phase": s.get("phase"), "board": list(s.get("board", [])), "pot": s.get("pot"),
            "to_call": s.get("to_call"), "stack": s.get("your_stack"), "action": out[0], "amount": out[1],
            "rules": rules or ["blueprint"], "opp_mode": mode, "seconds": round(took, 3)})

    def _decide(self, s, valid):
        h = self.hand
        history = s.get("action_history", [])
        sb, bb = self._blinds(history)
        if bb != h.bb:
            h.bb, h.sb = bb, sb
        board = list(s.get("board", []))
        self.last_board = board
        hole = list(s.get("your_hole_cards", h.hole))
        replay = self._replay(history, board, hole)
        eff = self._effective()
        eff_bb = eff / h.bb
        if replay is None:
            self.stats["tiny"] = self.stats.get("tiny", 0) + 1
            return self._tiny_stack(s, valid, hole)
        state, pairs, _ = replay
        hero = self._hero_engine_seat()
        if state.over or state.to_act != hero:
            self.stats["fallback"] += 1
            self.stats["desync"] = self.stats.get("desync", 0) + 1
            return self._safe(valid)
        facing = describe(pairs + [(_snapshot(state), "k")], state.stack)[-1][3]
        # what the opponent has done earlier in this hand counts too
        self.live = copy.deepcopy(self.model)
        self.live.record_hand(describe(pairs, state.stack), 1 - hero)
        cls = preflop_class(*[parse(c) for c in hole])

        if self.defense:
            # 1. push/fold before the flop when short
            if state.street == 0 and eff_bb <= PUSH_FOLD_BB and hero == 0 and not state.actions:
                if self._shover_mode():
                    return self._button_vs_shover(s, valid, state, cls)
                self.stats["push_fold"] += 1
                push, _ = self._push_fold(eff_bb)
                return self._shove(s, valid) if self.rng.random() < push[cls] else self._fold(valid)
            # 2. facing a shove, or any raise from a bot whose raises always end all-in
            if facing == "jam" or (facing == "raise" and self.live.mode() == "maniac"):
                spot = self._their_spot(pairs)
                d = self._vs_shove(s, valid, state, hole, cls, spot, eff_bb, facing)
                if d is not None:
                    return d
            # 3. first move on the button against a shover
            if state.street == 0 and hero == 0 and not state.actions and self._shover_mode():
                return self._button_vs_shover(s, valid, state, cls)

        # 4. the blueprint
        self.stats["blueprint"] += 1
        agent = self.agents[self._depth(eff_bb)]
        token = agent.act(state, hero)
        if (self.defense and state.street > 0 and token.startswith("b") and state.to_call() == 0
                and self.live.mode() not in ("station", "maniac", "jam")):
            token = self._vs_caller(token, state, hole, s)
        if self.defense and state.street > 0 and self.live.mode() == "station":
            token = self._vs_station(token, state, hole, s)
        if self.defense and token == "f" and facing == "raise" and state.street > 0:
            token = self._bluff_catch(token, state, hole, s)
        if self.defense and token == "f" and facing == "raise" and state.street > 0:
            token = self._small_bet_defense(token, state, hole, s)
        if self.defense and token == "f" and facing == "raise" and state.street == 3:
            token = self._river_catch(token, state, hole, s)
        return self._to_wire(token, state, s, valid)

    def _river_catch(self, token, state, hole, s):
        """Call river bets from a bot whose shown river bets keep turning out weak.

        Its river betting range is taken as weak hands (beating under 45% of hands) in the
        share its shown river bets were weak, and strong hands (beating 70% or more) otherwise.
        A fold becomes a call when the chance of beating that range beats the pot odds by 3
        points. Against G5PokerBot live: 8 of its 15 river bets shown down were weak, our 18 river
        calls won 10, and 8 of our 24 river folds held hands that beat its bluffs."""
        m = self.live
        if m.river_shown[1] < RIVER_MIN_SEEN:
            return token
        w = m.weak_river_share()
        if w < RIVER_WEAK:
            return token
        board = s.get("board", [])
        if len(board) != 5:
            return token
        from .evaluator import river_strength
        c = [parse(x) for x in hole]
        mine = float(river_strength(c[0], c[1], np.array([parse(x) for x in board], np.int64)))
        win = w * min(mine / WEAK_RIVER, 1.0) + (1 - w) * min(max((mine - 0.7) / 0.3, 0.0), 1.0)
        odds = state.to_call() / (state.pot + state.to_call())
        if win >= odds + 0.03:
            self.stats["river_catch"] = self.stats.get("river_catch", 0) + 1
            return "c"
        return token

    def _small_bet_defense(self, token, state, hole, s):
        """Don't fold too much to small bets.

        The smallest bet in the blueprint's tree is half the pot, so a bet of a tenth of
        the pot gets read as a half-pot bet, and the bot folded 15% of the time to it
        where 9% is the break-even for a pure bluff. Against bets of 40% of the pot or
        less, a fold becomes a call when the equity beats the pot odds by 5 points against
        the top half of hands (the top three quarters for bets of a fifth of the pot or less),
        or the opponent's own betting share if it bets more often than that."""
        to_call = state.to_call()
        if to_call > 0.4 * (state.pot - to_call):
            return token
        n, strong = self.small_shown
        if n >= 4 and (strong + 0.5) / (n + 1) >= 0.75:
            return token                 # its small bets keep turning out to be strong hands: stop paying them off
        odds = to_call / state.pot
        share = 0.75 if to_call <= 0.2 * (state.pot - to_call) else 0.5     # tiny bets are rarely pure value
        share = max(share, self.live.raise_rate("post"))
        if self._equity_vs(hole, s.get("board", []), share) >= odds + 0.05:
            self.stats["small_bet_call"] = self.stats.get("small_bet_call", 0) + 1
            self.small_call_hand = self.hand.number
            return "c"
        return token

    def _bluff_catch(self, token, state, hole, s):
        """Against an opponent that bets most of the time after the flop, its betting range is
        wide, so a fold the blueprint makes against a balanced range gives it free bluffs. Call
        instead when the equity against its estimated range beats the pot odds."""
        m = self.live
        x = m.spots["post"]
        if x["n"] < 10 or m.raise_rate("post") < 0.45:
            return token
        e = self._equity_vs(hole, s.get("board", []), m.raise_rate("post"))
        odds = state.to_call() / (state.pot + state.to_call())
        if e >= odds + 0.03:
            self.stats["bluff_catch"] = self.stats.get("bluff_catch", 0) + 1
            return "c"
        return token

    def _vs_caller(self, token, state, hole, s):
        """Don't bluff a bot that folds to bets less often than the bluff needs.

        A bet of b into a pot p breaks even as a bluff when it folds more than b/(p+b) of
        the time: half for a pot-sized bet, a third for a half-pot one. The blueprint bluffs
        at the rate that works against a bot folding exactly that much. Against one that
        folds less (Chipzen's G5PokerBot folds a third of the time and calls half), every
        bluff loses chips, so a bet that isn't ahead of the hands it calls with becomes a
        check. Value bets are left alone. Pure calling stations are handled by _vs_station."""
        m = self.live
        if m.vs_bet[2] < CALLER_MIN_SEEN:
            return token
        bet = int(token[1:]) - state.street_in[state.to_act]
        need = bet / max(state.pot + bet, 1)
        fold = m.fold_rate()
        if fold >= need - CALLER_MARGIN:
            return token
        if self._equity_vs(hole, s.get("board", []), max(0.05, 1.0 - fold)) >= 0.5:
            return token
        self.stats["no_bluff"] = self.stats.get("no_bluff", 0) + 1
        return "k"

    def _vs_station(self, token, state, hole, s):
        """After the flop against a bot that calls everything: never bluff, bet big for value.

        It calls with any hand, so its range is close to every hand, and a bet makes money
        exactly when our equity against that range is over one half. The bigger the better
        then, so strong hands bet the pot, very strong ones (or a pot already near the
        stacks) go all-in."""
        if state.to_call() > 0:
            return token
        e = self._equity_vs(hole, s.get("board", []), 1.0)
        bounds = state.raise_bounds()
        if e < 0.5 or bounds is None:
            self.stats["station"] = self.stats.get("station", 0) + (token != "k")
            return "k"
        if e < 0.6:
            return token
        self.stats["station"] = self.stats.get("station", 0) + 1
        left = state.stack - state.contrib[state.to_act]
        if e >= 0.8 or state.pot >= left:
            return f"b{bounds[1]}"
        return f"b{min(max(state.pot, bounds[0]), bounds[1])}"

    def _depth(self, eff_bb):
        d = depth_for(eff_bb)
        if d in self.agents:
            return d
        return min(self.agents, key=lambda k: abs(k - d))

    def _shover_mode(self):
        return self.use_match_value and self.live.is_shover()

    def _their_spot(self, pairs):
        """The kind of spot the opponent was in when it shoved."""
        opp = 1 - self._hero_engine_seat()
        for (seat, kind, street, facing, jam, _) in reversed(describe(pairs, pairs[0][0].stack if pairs else 0)):
            if seat == opp and kind == "b":
                if street > 0:
                    return "post"
                return {"none": "open", "limp": "vs_limp", "raise": "vs_raise", "jam": "vs_raise"}[facing]
        return "open"

    def _range_rate(self, spot, eff_bb):
        """Estimated share of hands the opponent shoves with in this spot."""
        if self._shover_mode():
            return self.live.aggression(spot)
        if spot == "open" and eff_bb <= PUSH_FOLD_BB:
            # short stacks: start from the equilibrium push range instead of the deep-stack prior
            push, _ = self._push_fold(eff_bb)
            prior = float(push @ self.table.p)
            x = self.live.spots["open"]
            return (x["jam"] + prior * 5.0) / (x["n"] + 5.0)
        return self.live.rate(spot)

    def _equity_vs(self, hole, board, f):
        cards = [parse(c) for c in hole]
        if not board:
            return self.table.equity(preflop_class(*cards), self.table.top(f))
        b = [parse(c) for c in board]
        bd = np.zeros(5, np.int64)
        bd[:len(b)] = b
        mask = valid_mask(b)
        for c in cards:
            mask &= (COMBOS[:, 0] != c) & (COMBOS[:, 1] != c)
        if len(b) == 5:
            strength = _river_all(COMBOS, mask, bd).astype(np.float64)
        else:
            strength = _equity_all(COMBOS, mask, bd, len(b), 200).astype(np.float64)
        idx = np.nonzero(mask)[0]
        keep = idx[np.argsort(-strength[idx], kind="stable")][:max(1, int(round(f * len(idx))))]
        w = np.zeros(len(COMBOS))
        w[keep] = 1.0
        return float(showdown_equity(cards[0], cards[1], bd, len(b), COMBOS, w))

    def _vs_shove(self, s, valid, state, hole, cls, spot, eff_bb, facing="jam"):
        """Call or fold against a shove, or None to leave it to the blueprint.
        Against a maniac's raise, continuing means shoving."""
        f = self._range_rate(spot, eff_bb)
        short = state.street == 0 and eff_bb <= PUSH_FOLD_BB
        if facing == "raise" and self._escalate():
            d = self._escalate_move(s, valid, state, hole)
            if d is not None:
                return d
        if self._shover_mode():
            f = self.live.aggression(spot) if facing == "raise" else f
            e = self._equity_vs(hole, s.get("board", []), f)
            mv = self._match_value()
            n0, invested, on_button = self._stack_terms(s)
            fold_eq = 1.0 - self._calls_vs_shove(state.pot / BB) if facing == "raise" else 0.0
            theirs = 2.0 * int(s.get("pot", 0)) / self.hand.bb - invested
            go, fold = mv.all_in_or_fold(n0, invested, e, on_button, fold_equity=fold_eq, their_chips=theirs)
            self.stats["match_value"] += 1
            if go <= fold:
                return self._fold(valid)
            return self._shove(s, valid) if facing == "raise" else self._call(valid)
        if facing != "jam":
            return None
        if short or self.live.shoves_more_than_normal(spot):
            e = self._equity_vs(hole, s.get("board", []), f)
            to_call = int(s.get("to_call", 0))
            pot = int(s.get("pot", 0))
            self.stats["exploit_call" if not short else "push_fold"] += 1
            return self._call(valid) if e >= to_call / max(pot + to_call, 1) else self._fold(valid)
        return None

    def _calls_vs_shove(self, pot_bb):
        """How often it calls a shove in a pot this size, for the decision at hand.

        Against a maniac the bot often has no data on this, and the average of the prior
        says wait for a big hand, so it would fold forever and never find out that the
        maniac folds to shoves. So it draws the rate from what it knows (Thompson sampling):
        while it knows little, some draws are low and it shoves to find out; as evidence
        comes in, the draws settle on the real rate."""
        m = self.live
        if m.mode() != "maniac":
            return m.continues_vs_shove(pot_bb)
        from .allin import POT_PRIORS, pot_bucket
        k, n = m.vs_jam_pot[pot_bucket(pot_bb)]
        mean, w = POT_PRIORS[pot_bucket(pot_bb)]
        return float(self.rng.beta(k + mean * w, n - k + (1 - mean) * w))

    def _escalate(self):
        """Is this a bot that re-raises nearly every raise but folds to shoves? Then the best
        play is to keep raising big until the pot is fat, then shove into its fold."""
        m = self.live
        return (self.use_match_value and m.mode() == "maniac" and m.vs_jam[1] >= 2
                and m.continues_vs_shove() <= 0.4)

    def _escalate_move(self, s, valid, state, hole):
        """Raise to three times its bet while that commits under 40% of the stack, else shove.
        Its shove-calling range is its best hands, so with a share c of calls over 25% only
        hands with a fair chance against that range play."""
        # the shove at the end of an escalation lands in a big pot, so what counts is whether it
        # folds big pots. Until it has, only hands that are happy to be called escalate.
        c = self.live.continues_vs_shove(40.0)
        if c > 0.4:
            if self._equity_vs(hole, s.get("board", []), c) < 0.5:
                return None
        elif c > 0.25 and self._equity_vs(hole, s.get("board", []), c) < 0.35:
            return self._fold(valid)
        self.stats["escalate"] = self.stats.get("escalate", 0) + 1
        bounds = state.raise_bounds()
        if bounds is None:
            return self._call(valid)
        me, opp = state.to_act, 1 - state.to_act
        to = max(3 * state.street_in[opp], bounds[0], 3 * BB)
        committed = state.contrib[me] + (to - state.street_in[me])
        if committed >= 0.4 * state.stack or to >= bounds[1]:
            return self._shove(s, valid)
        return self._to_wire(f"b{int(to)}", state, s, valid)

    def _button_vs_shover(self, s, valid, state, cls):
        """First move on the button against a shover: fold, shove, or a small open that
        steals the blinds whenever it folds."""
        if self._escalate():
            d = self._escalate_move(s, valid, state, [c for c in s.get("your_hole_cards", [])])
            if d is not None:
                return d
        if self.live.mode() == "maniac":
            # first in against a maniac: shove when the chance of a fold makes it worth it
            c = self._calls_vs_shove(state.pot / BB)
            e = self.table.equity(cls, self.table.top(max(c, 0.05)))
            mv = self._match_value()
            n0, invested, on_button = self._stack_terms(s)
            go, fold = mv.all_in_or_fold(n0, invested, e, on_button, fold_equity=1 - c)
            self.stats["match_value"] += 1
            return self._shove(s, valid) if go > fold else self._fold(valid)
        mv = self._match_value()
        n0, _, _ = self._stack_terms(s)
        self.stats["match_value"] += 1
        choice = mv.button_choice(n0, cls)
        if choice == "shove":
            return self._shove(s, valid)
        if choice == "open" and "raise" in valid:
            lo = min(int(s.get("min_raise", 0)), int(s.get("max_raise", 0)))
            return ("raise", int(min(max(round(2.5 * self.hand.bb), lo), int(s.get("max_raise", 0)))))
        return self._fold(valid)

    def _stack_terms(self, s):
        """(our stack at the start of the hand, what we've put in, are we on the button), half big blinds."""
        h = self.hand
        start = h.stacks[self.me]
        now = int(s.get("your_stack", start))
        return 2.0 * start / h.bb, 2.0 * (start - now) / h.bb, self.me == h.dealer

    def _match_value(self):
        h = self.hand
        total_bb = sum(h.stacks) / h.bb
        m = self.live
        r = lambda x: max(round(x * 10) / 10, 0.05)
        f, c, g = r(m.aggression("open")), r(m.continues_vs_shove()), r(m.aggression("vs_raise"))
        ff, fg = round(m.fold_share("open") * 4) / 4, round(m.fold_share("vs_raise") * 4) / 4
        key = (int(round(total_bb * 2)), f, c, g, ff, fg)
        if key not in _MV_CACHE:
            near = [k for k in _MV_CACHE if k[0] == key[0]]
            start = None
            if near:
                best = min(near, key=lambda k: sum(abs(a - b) for a, b in zip(k[1:], key[1:])))
                start = (_MV_CACHE[best].v_sb, _MV_CACHE[best].v_bb)
            if total_bb > ScaledMatchValue.MAX_TOTAL_BB:
                start = None
            _MV_CACHE[key] = ScaledMatchValue(self.table, total_bb, f, c, g=g, fold_f=ff, fold_g=fg, start=start)
        return _MV_CACHE[key]

    def _push_fold(self, eff_bb):
        key = round(max(eff_bb, 1.0) * 2) / 2
        if key not in _PF_CACHE:
            _PF_CACHE[key] = push_fold(self.table, key, iters=1500)
        return _PF_CACHE[key]

    def _tiny_stack(self, s, valid, hole):
        """Under one big blind effective: get it in with anything better than average.
        Against an opponent that is already all-in, calling risks only what it can match,
        which the pot more than pays for, so it always calls."""
        opp = s.get("opponent_stacks") or [1]
        if opp[0] == 0 and "call" in valid:
            return ("call", 0)
        cls = preflop_class(*[parse(c) for c in hole])
        if self.table.vs_random[cls] >= 0.5 or int(s.get("to_call", 0)) == 0:
            return self._shove(s, valid) if "raise" in valid else self._call(valid)
        return self._call(valid) if self.table.vs_random[cls] >= 0.4 else self._fold(valid)

    # ---- actions in the arena's format
    def _to_wire(self, token, state, s, valid):
        if token == "f":
            return self._fold(valid)
        if token in ("k", "c"):
            return self._call(valid)
        n = int(token[1:])
        bounds = state.raise_bounds()
        if "raise" not in valid:
            return self._call(valid)
        if bounds is not None and n >= bounds[1]:
            return self._shove(s, valid)
        amount = int(round(n * self.hand.bb / BB))
        lo = min(int(s.get("min_raise", 0)), int(s.get("max_raise", 0)))
        hi = int(s.get("max_raise", 0))
        return ("raise", int(min(max(amount, lo), hi)))

    @staticmethod
    def _safe(valid):
        return ("check", 0) if "check" in valid else ("fold", 0) if "fold" in valid else ("call", 0)

    @staticmethod
    def _fold(valid):
        return ("check", 0) if "check" in valid else ("fold", 0)

    @staticmethod
    def _call(valid):
        if "call" in valid:
            return ("call", 0)
        return ("check", 0) if "check" in valid else ("fold", 0)

    @staticmethod
    def _shove(s, valid):
        if "raise" in valid:
            return ("raise", int(s.get("max_raise", 0)))
        return ArenaPlayer._call(valid)


def _two_sided_binomial(k, n, p):
    """Chance of a count at least as far from n*p as k is, for Binomial(n, p)."""
    from math import lgamma, log, log1p
    p = min(max(p, 1e-6), 1 - 1e-6)
    probs = np.exp([lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log1p(-p)
                    for i in range(n + 1)])
    return float(min(1.0, probs[probs <= probs[k] * (1 + 1e-9)].sum()))


def _snapshot(state):
    """A copy of the engine state, cheap enough to keep one per action."""
    c = HandState.__new__(HandState)
    c.__dict__.update(state.__dict__)
    c.contrib = list(state.contrib)
    c.street_in = list(state.street_in)
    c.actions = list(state.actions)
    return c


_LOADED = {}


def load_agents(depths=DEPTHS, search=True, seed=0):
    """Blueprints that exist on disk, keyed by depth. Files are read once; every call
    returns new agents that share the read-only strategy arrays."""
    import copy
    from .agents import CFRAgent
    from .search import SearchAgent
    cls = SearchAgent if search else CFRAgent
    out = {}
    for d in depths:
        p = blueprint_path(d)
        if not p.exists():
            continue
        key = (str(p), cls)
        if key not in _LOADED:
            _LOADED[key] = cls.from_file(p)
        a = copy.copy(_LOADED[key])
        a.rng = np.random.default_rng(seed + d)
        a.fallbacks = a.decisions = 0
        a.new_hand()
        out[d] = a
    if not out:
        raise FileNotFoundError(f"no blueprints found in {MODELS}")
    return out
