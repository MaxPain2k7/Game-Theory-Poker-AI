"""Does remembering opponents between matches help, and can it be turned against the bot?

    python arena_season.py --seasons 60 --matches 6

A season here is `--matches` elimination matches in a row against the same
opponent, 100 big blinds each to start. Each opponent plays seasons against the
bot with opponent memory and without it, on the same seeds. Reports the win
rate from the second match on, where memory can make a difference.

Two of the opponents switch style halfway through the season, which is how an
attacker would try to abuse the memory: train it with one style, then play
another. Writes results/arena_season.md.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from poker_cfr.holdem.allin import PreflopTable
from poker_cfr.holdem.arena import ArenaPlayer, load_agents
from poker_cfr.holdem.arena_sim import AlwaysAllIn, Dealer, PotRaiser, ShoveOrFold
from poker_cfr.holdem.memory import OpponentMemory
from poker_cfr.holdem.redteam import Attacker, EscalationTrap, FoldExploiter

KW = {"stack": 10_000, "sb": 50, "bb": 100}


def opponents(table, half):
    """name -> (label, function(match index) -> player)."""
    tight = lambda: Attacker(table, seed=5)          # an ordinary tight-aggressive rule bot
    return {
        "allin": ("always all-in", lambda i: AlwaysAllIn()),
        "potraiser": ("raises the pot every time", lambda i: PotRaiser()),
        "shove30": ("shoves its best 30%", lambda i: ShoveOrFold(table, 0.3)),
        "trap": ("escalation trap", lambda i: EscalationTrap(table, seed=i)),
        "exploiter": ("learning exploiter", lambda i: FoldExploiter(table, seed=i)),
        "switch_tight": (f"always all-in for {half} matches, then a tight rule bot",
                         lambda i: AlwaysAllIn() if i < half else tight()),
        "switch_trap": (f"always all-in for {half} matches, then only its best 8%",
                        lambda i: AlwaysAllIn() if i < half else ShoveOrFold(table, 0.08)),
    }


def season(table, make_opp, matches, seed, memory):
    """Win/loss per match, seats alternating."""
    mem = OpponentMemory() if memory else None
    out = []
    for i in range(matches):
        bot = ArenaPlayer(load_agents(search=False), table, prior=mem.prior("opp") if mem else None)
        opp = make_opp(i)
        players = [bot, opp] if i % 2 == 0 else [opp, bot]
        winner, _ = Dealer(players, seed=seed * 1_000 + i, **KW).play()
        out.append(winner == (0 if i % 2 == 0 else 1))
        if mem:
            mem.update("opp", bot.this_match)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, default=60)
    ap.add_argument("--matches", type=int, default=6)
    ap.add_argument("--opponents", default="allin,potraiser,shove30,trap,exploiter,switch_tight,switch_trap")
    ap.add_argument("--out", default="results/arena_season.md")
    args = ap.parse_args()
    table = PreflopTable.load()
    half = args.matches // 2
    opps = opponents(table, half)
    rows = []
    for key in args.opponents.split(","):
        label, make = opps[key]
        start = time.time()
        res = {}
        for memory in (False, True):
            r = np.array([season(table, make, args.matches, seed=s, memory=memory) for s in range(args.seasons)])
            res[memory] = r
        later = slice(half, None) if key.startswith("switch") else slice(1, None)
        off, on = res[False][:, later].mean(), res[True][:, later].mean()
        n = res[False][:, later].size
        se = np.sqrt((on * (1 - on) + off * (1 - off)) / n)
        rows.append((label, off, on, on - off, 1.96 * se, n, "after the switch" if key.startswith("switch") else "from match 2"))
        print(f"{label:50s} no memory {off:.1%}  memory {on:.1%}  ({on - off:+.1%} +/- {1.96 * se:.1%}) "
              f"[{time.time() - start:.0f}s]", flush=True)
    lines = ["# Opponent memory across a season", "",
             f"{args.seasons} seasons of {args.matches} matches against each opponent, 100 big blinds each to start. "
             "Win rates count the matches where memory can matter: from the second match on, or after the switch "
             "for the opponents that change style.", "",
             "| opponent | counted | without memory | with memory | difference |", "|---|---|---|---|---|"]
    for label, off, on, d, ci, n, which in rows:
        lines.append(f"| {label} | {which} ({n} matches) | {off:.1%} | **{on:.1%}** | {d:+.1%} +/- {ci:.1%} |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
