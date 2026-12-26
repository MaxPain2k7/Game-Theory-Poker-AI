"""How the arena bot does in elimination matches against the kinds of bots an arena is full of.

    python arena_eval.py --matches 400
    python arena_eval.py --matches 100 --opponents allin,potraiser --escalate

Every match starts at 100 big blinds each (10,000 chips at 50/100) and runs until
one bot has every chip, seats swapped from match to match. Each opponent plays
the full arena bot and the plain blueprint (no shove defense, the 200 big blind
strategy everywhere), on the same seeds. Writes results/arena_eval.md.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from poker_cfr.holdem.allin import PreflopTable
from poker_cfr.holdem.arena import ArenaPlayer, load_agents
from poker_cfr.holdem.arena_sim import (AlwaysAllIn, CallingStation, PotRaiser, RandomPlayer, ShoveOrFold,
                                        run_matches)


def opponents(table):
    return {
        "allin": ("always all-in", AlwaysAllIn),
        "potraiser": ("raises the pot every time, never folds", PotRaiser),
        "shove30": ("shoves its best 30%, folds the rest", lambda: ShoveOrFold(table, 0.3)),
        "shove60": ("shoves its best 60%, folds the rest", lambda: ShoveOrFold(table, 0.6)),
        "station": ("calling station", CallingStation),
        "random": ("random moves and sizes", lambda: RandomPlayer(7)),
        "plain": ("the plain blueprint bot", None),
    }


def ci(w, n):
    p = w / n
    return 1.96 * np.sqrt(p * (1 - p) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=400)
    ap.add_argument("--opponents", default="allin,potraiser,shove30,shove60,station,random,plain")
    ap.add_argument("--escalate", action="store_true", help="double the blinds every 25 hands")
    ap.add_argument("--search", action="store_true", help="river search on (slower)")
    ap.add_argument("--out", default="results/arena_eval.md")
    args = ap.parse_args()

    table = PreflopTable.load()
    opps = opponents(table)
    full = lambda: ArenaPlayer(load_agents(search=args.search), table)
    plain = lambda: ArenaPlayer(load_agents(depths=(200,), search=args.search), table, shover_defense=False)
    kw = {"stack": 10_000, "sb": 50, "bb": 100}
    if args.escalate:
        kw["blind_schedule"] = [(1 + 25 * k, 50 * 2 ** k, 100 * 2 ** k) for k in range(1, 8)]
    rows = []
    for key in args.opponents.split(","):
        label, make = opps[key]
        if key == "plain":
            make = lambda: ArenaPlayer(load_agents(depths=(200,), search=args.search, seed=99), table,
                                       shover_defense=False)
        start = time.time()
        wf, hf = run_matches(full, make, args.matches, seed=1, **kw)
        wp, hp = (None, None) if key == "plain" else run_matches(plain, make, args.matches, seed=1, **kw)
        rows.append((label, wf, hf, wp, hp))
        plain_txt = "" if wp is None else f" | plain bot {wp / args.matches:.1%}"
        print(f"{label:42s} arena bot {wf / args.matches:.1%} (+/- {ci(wf, args.matches):.1%}){plain_txt}  "
              f"[{time.time() - start:.0f}s]", flush=True)

    n = args.matches
    lines = ["# Arena bot in elimination matches", "",
             f"{n} matches per opponent, 100 big blinds each to start"
             + (", blinds doubling every 25 hands" if args.escalate else ", fixed blinds")
             + ", seats swapped every match" + (", river search on" if args.search else "") + ".", "",
             "| opponent | arena bot wins | 95% interval | hands per match | plain blueprint wins |",
             "|---|---|---|---|---|"]
    for label, wf, hf, wp, hp in rows:
        plain_txt = "(itself)" if wp is None else f"{wp / n:.1%}"
        lines.append(f"| {label} | **{wf / n:.1%}** | +/- {ci(wf, n):.1%} | {hf.mean():.0f} | {plain_txt} |")
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
