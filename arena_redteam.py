"""Red team: attack the arena bot and report what beats it.

    python arena_redteam.py                       # hand-written attacks plus a 60-attacker search
    python arena_redteam.py --search 120 --screen 40 --confirm 300

Two parts:
  1. The hand-written attacks in poker_cfr/holdem/redteam.py, each aimed at a
     specific piece of the bot (bait-and-switch shoving, fake maniac, fake
     station, min-raise wars, Local Best Response).
  2. A random search over the Attacker family: bait phases, shove, raise and
     call thresholds, bet sizes, bluff rates and calling margins. Every sampled
     attacker plays `--screen` matches, the best five play `--confirm` more, so
     a lucky screen doesn't count.

Writes results/redteam.md and results/redteam_best.json (the strongest
attackers found, which tests/test_redteam.py replays).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from poker_cfr.holdem.allin import PreflopTable
from poker_cfr.holdem.arena import ArenaPlayer, load_agents
from poker_cfr.holdem.arena_sim import run_matches
from poker_cfr.holdem.redteam import ArenaLBR, Attacker, named_attackers

KW = {"stack": 10_000, "sb": 50, "bb": 100}


def sample_params(rng):
    u = lambda a, b: float(rng.uniform(a, b))
    p = {}
    p["bait"] = [None, "shove", "call", "reraise"][rng.integers(4)]
    p["bait_hands"] = int(rng.integers(1, 13)) if p["bait"] else 0
    p["open_shove"] = u(0, 0.6) * (rng.random() < 0.5)
    p["open_raise"] = u(p["open_shove"], 1.0)
    p["open_call"] = u(p["open_raise"], 1.0)
    p["open_size"] = float(rng.choice([2.0, 2.5, 3.0, 4.0, 6.0]))
    p["vs_limp_shove"] = u(0, 0.5) * (rng.random() < 0.5)
    p["vs_limp_raise"] = u(p["vs_limp_shove"], 1.0)
    p["vs_limp_size"] = float(rng.choice([2.0, 3.0, 5.0]))
    p["vs_raise_shove"] = u(0, 0.4) * (rng.random() < 0.6)
    p["vs_raise_reraise"] = u(p["vs_raise_shove"], 1.0)
    p["vs_raise_call"] = u(p["vs_raise_reraise"], 1.0)
    p["reraise_mult"] = float(rng.choice([2.0, 2.5, 3.0, 4.0]))
    p["vs_shove_call"] = u(0.02, 0.6)
    p["post_bet_eq"] = u(0.3, 0.9)
    p["post_bluff"] = u(0, 0.6)
    p["post_size"] = float(rng.choice([0.25, 0.5, 0.75, 1.0, 1.5]))
    p["post_shove_eq"] = u(0.6, 1.0)
    p["post_raise_eq"] = u(0.5, 1.0)
    p["post_call_margin"] = u(-0.1, 0.3)
    p["post_vs_jam_eq"] = u(0.4, 0.9)
    p["min_raises"] = bool(rng.random() < 0.1)
    return p


def describe(p):
    parts = []
    if p.get("bait"):
        parts.append(f"bait {p['bait']} x{p['bait_hands']}")
    if p.get("min_raises"):
        parts.append("min-raises everything")
    parts.append(f"opens: shove {p['open_shove']:.0%} raise {p['open_raise']:.0%} to {p['open_size']:g}bb")
    parts.append(f"vs raise: shove {p['vs_raise_shove']:.0%} re-raise {p['vs_raise_reraise']:.0%} call {p['vs_raise_call']:.0%}")
    parts.append(f"calls shoves {p['vs_shove_call']:.0%}")
    parts.append(f"post: bluffs {p['post_bluff']:.0%}, {p['post_size']:g} pot")
    return "; ".join(parts)


def attacker_wins(table, make, n, seed, bot_kw=None):
    bot = lambda: ArenaPlayer(load_agents(search=False), table, **(bot_kw or {}))
    w, h = run_matches(make, bot, n, seed=seed, **KW)
    return w / n, h.mean()


def ci(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", type=int, default=60, help="attackers to sample")
    ap.add_argument("--screen", type=int, default=40, help="matches per sampled attacker")
    ap.add_argument("--confirm", type=int, default=300, help="matches for the best five and the named attacks")
    ap.add_argument("--lbr-matches", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/redteam.md")
    args = ap.parse_args()
    table = PreflopTable.load()
    rng = np.random.default_rng(args.seed)
    lines = ["# Red team against the arena bot", "",
             "Attacker win rates in elimination matches, 100 big blinds each to start. "
             "Above 50% means the attack beats the bot.", ""]

    print("hand-written attacks", flush=True)
    lines += ["## Hand-written attacks", "", "| attack | attacker wins | 95% interval | matches |", "|---|---|---|---|"]
    named = named_attackers(table)
    for key, (label, make) in named.items():
        start = time.time()
        w, _ = attacker_wins(table, make, args.confirm, seed=101)
        print(f"  {label:70s} {w:.1%}  [{time.time() - start:.0f}s]", flush=True)
        lines.append(f"| {label} | {w:.1%} | +/- {ci(w, args.confirm):.1%} | {args.confirm} |")
    start = time.time()
    w, _ = attacker_wins(table, lambda: ArenaLBR(table), args.lbr_matches, seed=102)
    print(f"  {'local best response':70s} {w:.1%}  [{time.time() - start:.0f}s]", flush=True)
    lines.append(f"| local best response, tracking the bot with its 100bb blueprint | {w:.1%} | "
                 f"+/- {ci(w, args.lbr_matches):.1%} | {args.lbr_matches} |")

    print(f"searching {args.search} attackers, {args.screen} matches each", flush=True)
    found = []
    for i in range(args.search):
        p = sample_params(rng)
        w, h = attacker_wins(table, lambda: Attacker(table, seed=i, **p), args.screen, seed=1000 + i)
        found.append((w, p))
        print(f"  {i + 1:3d}: {w:.0%}  {describe(p)}", flush=True)
    found.sort(key=lambda x: -x[0])
    lines += ["", f"## Search: {args.search} random attackers, {args.screen} matches each, best five replayed "
              f"for {args.confirm}", "",
              "| attacker | screen | replayed | 95% interval |", "|---|---|---|---|"]
    best = []
    for w_screen, p in found[:5]:
        w, _ = attacker_wins(table, lambda: Attacker(table, seed=1, **p), args.confirm, seed=202)
        best.append({"screen": w_screen, "confirmed": w, "params": p})
        print(f"  replayed {w:.1%} (screen {w_screen:.0%})  {describe(p)}", flush=True)
        lines.append(f"| {describe(p)} | {w_screen:.0%} | **{w:.1%}** | +/- {ci(w, args.confirm):.1%} |")
    screened = np.array([w for w, _ in found])
    lines += ["", f"Across all {args.search} sampled attackers the bot won {1 - screened.mean():.1%} of matches; "
              f"{(screened > 0.5).sum()} attackers won more than half of their {args.screen} screening matches."]
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    Path("results/redteam_best.json").write_text(json.dumps(best, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
