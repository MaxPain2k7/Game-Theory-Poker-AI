"""A local heads up dealer that speaks the Chipzen poker protocol (Layer 2).

It plays elimination matches between two players and builds the same frames the
platform sends: match_start, round_start, turn_request (with valid_actions,
to_call, min_raise and max_raise as the protocol defines them) and round_result.
Raises are "raise to" a street total, out of range amounts are clamped like the
server does and the dealer posts both blinds, small blind first.

A player is anything with match_start(game_config, seat), round_start(state),
decide(turn_state) -> (action, amount) and round_result(result). Wrap an SDK bot
with SDKSeat to drive it through the Chipzen SDK's own parsing instead.

Also here: simple opponents an arena is full of, including bots that shove
every hand.
"""

from __future__ import annotations

import numpy as np

from .cards import RANK_CHARS, SUIT_CHARS, preflop_class
from .evaluator import eval7


def card_str(c):
    return RANK_CHARS[c // 4] + SUIT_CHARS[c % 4]


class Dealer:
    def __init__(self, players, stack=10_000, sb=50, bb=100, blind_schedule=None, hand_cap=None, seed=0):
        """blind_schedule: [(from hand number, sb, bb)], replaces the blinds as the match goes."""
        self.players = players
        self.start_stack = stack
        self.blinds = [(1, sb, bb)] + sorted(blind_schedule or [])
        self.hand_cap = hand_cap
        self.rng = np.random.default_rng(seed)

    def _blinds_for(self, n):
        sb, bb = self.blinds[0][1:]
        for start, s, b in self.blinds:
            if n >= start:
                sb, bb = s, b
        return sb, bb

    def play(self):
        """Play one match. Returns (winning seat, hands played)."""
        stacks = [self.start_stack, self.start_stack]
        sb0, bb0 = self._blinds_for(1)
        config = {"variant": "nlhe", "starting_stack": self.start_stack, "small_blind": sb0, "big_blind": bb0,
                  "ante": 0, "num_players": 2}
        for seat, p in enumerate(self.players):
            p.match_start(dict(config), seat)
        n = 0
        dealer = int(self.rng.integers(2))
        while min(stacks) > 0 and (self.hand_cap is None or n < self.hand_cap):
            n += 1
            stacks = self._hand(n, dealer, stacks)
            dealer = 1 - dealer
        if min(stacks) > 0:
            return (0 if stacks[0] > stacks[1] else 1 if stacks[1] > stacks[0] else -1), n
        return (0 if stacks[0] > 0 else 1), n

    def _hand(self, number, dealer, stacks):
        sb, bb = self._blinds_for(number)
        deck = [int(c) for c in self.rng.permutation(52)]
        hole = {0: deck[0:2], 1: deck[2:4]}
        board_cards = deck[4:9]
        start = list(stacks)
        stack = list(stacks)
        bet = [0, 0]                       # this street
        total = [0, 0]                     # this hand
        history = []
        bigb = 1 - dealer
        for seat, amt, name in ((dealer, sb, "post_small_blind"), (bigb, bb, "post_big_blind")):
            a = min(amt, stack[seat])
            stack[seat] -= a
            bet[seat] += a
            total[seat] += a
            history.append({"seat": seat, "action": name, "amount": a, "phase": "preflop", "is_timeout": False})
        for seat, p in enumerate(self.players):
            p.round_start({"hand_number": number, "dealer_seat": dealer,
                           "your_hole_cards": [card_str(c) for c in hole[seat]], "pot": sum(total),
                           "post_blind_stacks": list(stack), "stacks": list(start), "deck_commitment": ""})
        folded = None
        phases = ("preflop", "flop", "turn", "river")
        for street, phase in enumerate(phases):
            board = [card_str(c) for c in board_cards[:(0, 3, 4, 5)[street]]]
            if street > 0:
                bet = [0, 0]
            to_act = dealer if street == 0 else bigb
            current = bb if street == 0 else 0           # the bet to match
            last_inc = bb
            acted = [False, False]
            while True:
                if stack[0] == 0 and stack[1] == 0:
                    break
                me, opp = to_act, 1 - to_act
                to_call = max(current - bet[me], 0)
                if stack[me] == 0 or (acted[me] and to_call == 0 and acted[opp]):
                    break
                if to_call == 0 and acted[me]:
                    break
                can_raise = stack[me] > to_call and stack[opp] > 0
                valid = (["fold", "call"] if to_call > 0 else ["check"]) + (["raise"] if can_raise else [])
                min_raise = current + last_inc
                max_raise = bet[me] + stack[me]
                msg = {"type": "turn_request", "seat": me, "valid_actions": valid,
                       "state": {"hand_number": number, "phase": phase, "board": board,
                                 "your_hole_cards": [card_str(c) for c in hole[me]], "pot": sum(total),
                                 "your_stack": stack[me], "opponent_stacks": [stack[opp]],
                                 "to_call": min(to_call, stack[me]) if to_call else 0,
                                 "min_raise": min_raise, "max_raise": max_raise,
                                 "action_history": [dict(h) for h in history]}}
                action, amount = self.players[me].decide_message(msg) if hasattr(self.players[me], "decide_message") \
                    else self.players[me].decide({**msg["state"], "valid_actions": valid})
                if action not in valid:
                    action = "check" if "check" in valid else "fold"
                acted[me] = True
                if action == "fold":
                    history.append({"seat": me, "action": "fold", "amount": 0, "phase": phase, "is_timeout": False})
                    folded = me
                    break
                if action == "check":
                    history.append({"seat": me, "action": "check", "amount": 0, "phase": phase, "is_timeout": False})
                elif action == "call":
                    add = min(to_call, stack[me])
                    stack[me] -= add
                    bet[me] += add
                    total[me] += add
                    history.append({"seat": me, "action": "call", "amount": add, "phase": phase, "is_timeout": False})
                else:
                    to = int(min(max(int(amount), min(min_raise, max_raise)), max_raise))
                    add = to - bet[me]
                    inc = to - current
                    if inc >= last_inc:
                        last_inc = inc
                    stack[me] -= add
                    bet[me] = to
                    total[me] += add
                    current = max(current, to)
                    acted[opp] = False
                    history.append({"seat": me, "action": "raise", "amount": to, "phase": phase, "is_timeout": False})
                to_act = opp
                if to_call > 0 and action == "call" and acted[opp]:
                    break
            if folded is not None:
                break
            if stack[0] == 0 or stack[1] == 0:
                # someone is all in: refund what can't be matched and run the board out
                break
        # settle: uncalled chips go back
        matched = min(total)
        for s in (0, 1):
            if total[s] > matched:
                stack[s] += total[s] - matched
                total[s] = matched
        pot = sum(total)
        showdown = []
        if folded is not None:
            winners = [1 - folded]
        else:
            b = np.array(board_cards, np.int64)
            score = [eval7(hole[s][0], hole[s][1], b) for s in (0, 1)]
            winners = [0] if score[0] > score[1] else [1] if score[1] > score[0] else [0, 1]
            showdown = [{"seat": s, "hole_cards": [card_str(c) for c in hole[s]], "hand_rank": "",
                         "best_hand": []} for s in (0, 1)]
        share = pot // len(winners)
        payouts = []
        for i, w in enumerate(sorted(winners, key=lambda s: s != bigb)):
            amt = share + (pot - share * len(winners) if i == 0 else 0)
            stack[w] += amt
            payouts.append({"seat": w, "amount": amt})
        result = {"hand_number": number, "winner_seats": winners, "pot": pot, "payouts": payouts,
                  "showdown": showdown, "action_history": history, "stacks": list(stack),
                  "deck_commitment": "", "deck_reveal": None}
        for p in self.players:
            p.round_result(dict(result))
        return stack


def run_matches(make_a, make_b, matches, seed=0, **dealer_kw):
    """Play `matches` elimination matches, swapping seats each match. Returns (wins of a, hands per match)."""
    wins = 0
    hands = []
    for m in range(matches):
        a, b = make_a(), make_b()
        players = [a, b] if m % 2 == 0 else [b, a]
        winner, n = Dealer(players, seed=seed * 100_003 + m, **dealer_kw).play()
        a_seat = 0 if m % 2 == 0 else 1
        wins += winner == a_seat
        hands.append(n)
    return wins, np.array(hands)


# ---- players

class SimplePlayer:
    """Base for test opponents: keeps the match config, ignores results."""
    name = "simple"

    def match_start(self, config, seat):
        self.seat = seat

    def round_start(self, state):
        self.hole = state["your_hole_cards"]

    def round_result(self, result):
        pass


class AlwaysAllIn(SimplePlayer):
    """Shoves every decision: raises to its whole stack if it can, otherwise calls."""
    name = "always all-in"

    def decide(self, s):
        if "raise" in s["valid_actions"]:
            return "raise", s["max_raise"]
        return ("call", 0) if "call" in s["valid_actions"] else ("check", 0)


class ShoveOrFold(SimplePlayer):
    """Shoves its best `share` of hands before the flop and folds the rest.
    Calls a shove with the same hands."""
    def __init__(self, table, share=0.4):
        self.share = share
        self.name = f"shove top {share:.0%}"
        self.ok = set(table.order[:int(np.searchsorted(np.cumsum(table.count[table.order]), share * 1326) + 1)].tolist())

    def decide(self, s):
        from .cards import parse
        cls = preflop_class(*[parse(c) for c in s["your_hole_cards"]])
        good = cls in self.ok
        if good and "raise" in s["valid_actions"]:
            return "raise", s["max_raise"]
        if good and "call" in s["valid_actions"]:
            return "call", 0
        return ("check", 0) if "check" in s["valid_actions"] else ("fold", 0)


class CallingStation(SimplePlayer):
    name = "calling station"

    def decide(self, s):
        return ("call", 0) if "call" in s["valid_actions"] else ("check", 0)


class PotRaiser(SimplePlayer):
    """Raises the pot every time it can, never folds."""
    name = "pot raiser"

    def decide(self, s):
        if "raise" in s["valid_actions"]:
            return "raise", s["pot"] + 2 * s["to_call"] + (s["max_raise"] - s["your_stack"])
        return ("call", 0) if "call" in s["valid_actions"] else ("check", 0)


class RandomPlayer(SimplePlayer):
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def decide(self, s):
        v = s["valid_actions"]
        a = v[int(self.rng.integers(len(v)))]
        if a == "raise":
            lo = min(s["min_raise"], s["max_raise"])
            return a, int(self.rng.integers(lo, s["max_raise"] + 1))
        return a, 0


class SDKSeat:
    """Drives a chipzen.Bot through the SDK's own message parsing and hooks."""

    def __init__(self, bot, opponent_name="opponent"):
        self.bot = bot
        self.opponent_name = opponent_name

    def match_start(self, config, seat):
        self.seat = seat
        self.bot.on_match_start({"type": "match_start", "game_config": config, "your_seat": seat,
                                 "seats": [{"seat": i, "is_self": seat == i, "display_name": "me" if seat == i else
                                            self.opponent_name, "participant_id": f"p_{i}"} for i in (0, 1)]})

    def round_start(self, state):
        self.dealer = state["dealer_seat"]
        self.bot.on_round_start({"type": "round_start", "round_id": "r", "state": state})

    def decide_message(self, msg):
        from chipzen.models import GameState
        gs = GameState.from_turn_request(msg, your_seat=self.seat, dealer_seat=self.dealer)
        a = self.bot.decide(gs)
        return a.action, int(a.amount or 0)

    def round_result(self, result):
        self.bot.on_round_result({"type": "round_result", "round_id": "r", "result": result})

    def match_end(self):
        self.bot.on_match_end({"type": "match_end"})
