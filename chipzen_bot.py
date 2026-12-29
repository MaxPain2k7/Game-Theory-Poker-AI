"""The hold'em bot as a Chipzen remote bot.

    pip install -e .            (once, from this folder)
    pip install chipzen-bot
    chipzen run-external chipzen_bot.py

`chipzen run-external` reads your bot id and token from a chipzen.toml in this
folder:

    [external_api]
    bot_id = "<your bot's id from chipzen.ai>"
    token = "cz_extbot_..."

chipzen.toml is in .gitignore so the token never ends up on GitHub.

Every match gets a fresh GameTheoryBot. What it learns about an opponent is
saved when the match ends, keyed by the opponent's name, to
opponent_memory.json next to this file (CHIPZEN_MEMORY overrides the path), so a
rematch starts already knowing what that bot did last time. The blueprints and
the preflop table load once, when this file is imported, and the compiled code
is warmed up before the first match so no early decision runs into the clock.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from chipzen import Action, Bot, GameState

from poker_cfr.holdem.allin import PreflopTable
from poker_cfr.holdem.arena import ArenaPlayer, load_agents
from poker_cfr.holdem.memory import OpponentMemory

TABLE = PreflopTable.load()
HAND_LOG = Path(os.environ.get("CHIPZEN_HAND_LOG") or Path(__file__).resolve().parent / "hands_log.jsonl")
MATCH_LOG = HAND_LOG.with_name("matches_log.jsonl")
SEARCH = os.environ.get("CHIPZEN_SEARCH", "1") != "0"   # river search on; set CHIPZEN_SEARCH=0 to turn it off
MEMORY = OpponentMemory(os.environ.get("CHIPZEN_MEMORY") or Path(__file__).resolve().parent / "opponent_memory.json")


def _agents():
    # a fresh set of agents per match (they keep per-hand state), sharing the loaded strategies.
    # River search re-solves every river spot for the exact bets made, so off-size bets can't
    # trick it: +20.7 bb/100 over 8,000 paired hands at 100bb. Each search stops at 1.5 seconds,
    # and three searches over 2.5 seconds switch it off for the session, so it can't hit the
    # 5 second clock.
    return load_agents(search=SEARCH, seed=int(time.time() * 1000) % 2**31)


def _warm_up():
    """Run one of each kind of decision so numba compiles everything now, not mid-match."""
    from poker_cfr.holdem.arena_sim import AlwaysAllIn, CallingStation, Dealer
    p = ArenaPlayer(_agents(), TABLE)
    Dealer([p, AlwaysAllIn()], stack=2_000, sb=50, bb=100, hand_cap=6, seed=1).play()
    Dealer([p, AlwaysAllIn()], stack=10_000, sb=50, bb=100, hand_cap=3, seed=2).play()
    Dealer([p, CallingStation()], stack=10_000, sb=50, bb=100, hand_cap=6, seed=3).play()   # reaches the river


class GameTheoryBot(Bot):
    def __init__(self):
        self.player = ArenaPlayer(_agents(), TABLE, seed=int(time.time() * 1000) % 2**31)
        self.dealer = 0
        self.opponent = None

    def on_match_start(self, match_info: dict) -> None:
        seat = match_info.get("your_seat")
        if seat is None:
            seat = next((s["seat"] for s in match_info.get("seats", []) if s.get("is_self")), 0)
        others = [s for s in match_info.get("seats", []) if not s.get("is_self")]
        if len(others) == 1:
            self.opponent = str(others[0].get("display_name") or others[0].get("participant_id") or "") or None
        try:
            self.player.set_prior(MEMORY.prior(self.opponent) if self.opponent else None)
        except Exception:
            self.player.set_prior(None)
        self.player.match_start(match_info.get("game_config", {}), int(seat))

    def on_match_end(self, results: dict) -> None:
        try:                                # keep the whole end-of-match message: it may reveal the decks
            with open(MATCH_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "opponent": self.opponent,
                                    "seat": self.player.me, "stats": dict(self.player.stats),
                                    "message": results}, default=str) + "\n")
        except Exception:
            pass
        if self.opponent:
            try:
                MEMORY.update(self.opponent, self.player.this_match)
            except OSError:
                pass                    # memory is a bonus: never let a disk problem break a match

    def on_reconnected(self, message: dict) -> None:
        seat = message.get("your_seat")
        if seat is None:
            seat = next((s["seat"] for s in message.get("seats", []) if s.get("is_self")), 0)
        self.player.match_start(message.get("game_config", {}), int(seat))

    def on_round_start(self, message: dict) -> None:
        state = message.get("state", {}) or {}
        try:
            self.dealer = int(state.get("dealer_seat", 0))
            self.player.round_start(state)
        except Exception:               # a bad frame must not take the bot down: decide() copes
            pass

    def on_round_result(self, message: dict) -> None:
        result = message.get("result", {}) or {}
        self.player.round_result(result)
        self._log_hand(result)

    def _log_hand(self, result):
        """One line per hand in hands_log.jsonl: our cards, the board and everything the
        server sent about the result, so lost matches can be gone through afterwards."""
        try:
            h = self.player.hand
            board = list(self.player.last_board or [])
            for x in result.get("showdown") or []:          # the full board, when a showdown shows it
                cards = [c for c in (x.get("best_hand") or []) if c not in (x.get("hole_cards") or [])]
                board += [c for c in cards if c not in board]
            line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "opponent": self.opponent,
                    "seat": self.player.me, "hand": getattr(h, "number", None),
                    "hole": list(getattr(h, "hole", []) or []), "board": board,
                    "decisions": list(getattr(self.player, "decisions", [])),
                    "result": result}
            with open(HAND_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, default=str) + "\n")
        except Exception:
            pass                        # the log is a bonus: never let it break a match

    def decide(self, state: GameState) -> Action:
        if self.player.hand is None or self.player.hand.number != state.hand_number:
            # joined mid-hand after a reconnect: rebuild what round_start would have said
            me = state.your_seat
            now = {me: state.your_stack, 1 - me: state.opponent_stacks[0] if state.opponent_stacks else 0}
            self.player.round_start({"hand_number": state.hand_number, "dealer_seat": state.dealer_seat,
                                     "your_hole_cards": [str(c) for c in state.hole_cards],
                                     "stacks": [now[i] + _put_in(state, i) for i in (0, 1)]})
        action, amount = self.player.decide({
            "phase": state.phase, "board": [str(c) for c in state.board],
            "your_hole_cards": [str(c) for c in state.hole_cards], "pot": state.pot,
            "your_stack": state.your_stack, "opponent_stacks": list(state.opponent_stacks),
            "to_call": state.to_call, "min_raise": state.min_raise, "max_raise": state.max_raise,
            "valid_actions": list(state.valid_actions), "action_history": list(state.action_history)})
        if action == "raise":
            return Action.raise_to(int(amount))
        return {"fold": Action.fold, "check": Action.check, "call": Action.call}[action]()


def _put_in(state, seat):
    """Chips a seat has put into the current hand, from the action history."""
    total = 0
    street_bet = {}
    for e in state.action_history:
        if int(e.get("seat", -1)) != seat:
            continue
        a, amt, ph = e.get("action"), int(e.get("amount", 0)), e.get("phase")
        if a in ("post_small_blind", "post_big_blind", "post_ante", "call"):
            total += amt
            street_bet[ph] = street_bet.get(ph, 0) + amt
        elif a == "raise":
            total += amt - street_bet.get(ph, 0)
            street_bet[ph] = amt
    return total


if __name__ != "__main__":
    _warm_up()
