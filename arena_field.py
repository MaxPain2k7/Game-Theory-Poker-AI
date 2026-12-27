"""The arena bot against the real Chipzen field.

    python arena_field.py --matches 300

Each of the 11 Chipzen house bots is played by its clone (models/field_clones.json.gz,
fitted from the published hand histories by poker_cfr/holdem/field.py), in
Chipzen's own format: 10,000 chip stacks, 50/100 blinds going up every 20
hands, elimination. The arena bot and the plain blueprint each play every
clone on the same seeds. Writes results/arena_field.md.

To refit the clones from the dataset (data/chipzen/*.parquet, from Kaggle:
daveatchipzen/llm-poker-bots-248k-holdem-hands):

    python arena_field.py --refit
"""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np

from poker_cfr.holdem.allin import PreflopTable
from poker_cfr.holdem.arena import ArenaPlayer, load_agents
from poker_cfr.holdem.arena_sim import run_matches
from poker_cfr.holdem.field import (CLONES_PATH, FieldClone, build_features, chipzen_dealer_kw, fit_clones,
                                    load_clones, save_clones)

FIELD_WINS = {"Agent 01": 0.227, "Agent 02": 0.767, "Agent 03": 0.689, "Agent 04": 0.186, "Agent 05": 0.636,
              "Agent 06": 0.186, "Agent 07": 0.0, "Agent 08": 0.528, "Agent 09": 0.629, "Agent 10": 0.558,
              "Agent 11": 0.658}


def ci(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=300)
    ap.add_argument("--agents", default=",".join(FIELD_WINS))
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--plain", action="store_true", help="also play the plain blueprint")
    ap.add_argument("--out", default="results/arena_field.md")
    args = ap.parse_args()
    table = PreflopTable.load()
    if args.refit or not CLONES_PATH.exists():
        df = build_features("data/chipzen", table, out="data/chipzen/features.parquet")
        save_clones(fit_clones(df))
    clones = load_clones()
    kw = chipzen_dealer_kw()
    bot = lambda: ArenaPlayer(load_agents(search=False), table)
    plain = lambda: ArenaPlayer(load_agents(depths=(200,), search=False), table, shover_defense=False)
    rows = []
    for agent in args.agents.split(","):
        def make(seeds):
            return lambda: FieldClone(clones, agent, table, seed=next(seeds))
        start = time.time()
        w, h = run_matches(bot, make(itertools.count(1000)), args.matches, seed=11, **kw)
        wp = run_matches(plain, make(itertools.count(1000)), args.matches, seed=11, **kw)[0] if args.plain else None
        rows.append((agent, w / args.matches, h.mean(), None if wp is None else wp / args.matches))
        extra = "" if wp is None else f" | plain blueprint {wp / args.matches:.1%}"
        print(f"{agent} (wins {FIELD_WINS[agent]:.0%} of its real matches): arena bot {w / args.matches:.1%} "
              f"(+/- {ci(w / args.matches, args.matches):.1%}){extra}  [{time.time() - start:.0f}s]", flush=True)
    n = args.matches
    avg = np.mean([r[1] for r in rows])
    lines = ["# Arena bot against the Chipzen field", "",
             f"{n} elimination matches against the clone of each Chipzen house bot, in Chipzen's format "
             "(10,000 chips, 50/100 blinds going up every 20 hands). The clones are fitted from 248k real hands.", "",
             "| opponent | its real win rate | arena bot wins | 95% interval |" + (" plain blueprint wins |" if args.plain else ""),
             "|---|---|---|---|" + ("---|" if args.plain else "")]
    for agent, w, hands, wp in rows:
        lines.append(f"| {agent} | {FIELD_WINS[agent]:.0%} | **{w:.1%}** | +/- {ci(w, n):.1%} |"
                     + (f" {wp:.1%} |" if wp is not None else ""))
    lines += ["", f"Average over the field: {avg:.1%}."]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"average {avg:.1%}; wrote {args.out}")


if __name__ == "__main__":
    main()
