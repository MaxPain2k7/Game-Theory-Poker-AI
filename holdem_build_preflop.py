"""Build the 169 x 169 table of preflop all-in equities.

    python holdem_build_preflop.py

20,000 sampled boards per pair of starting hands, about a minute on two cores.
Writes models/preflop_equity.npz, used for push/fold play and all-in decisions.
"""

import argparse
import time

import numpy as np

from poker_cfr.holdem.allin import TABLE_PATH, PreflopTable, build_table, push_fold
from poker_cfr.holdem.cards import parse_many, preflop_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=20_000)
    args = ap.parse_args()
    start = time.time()
    eq, count = build_table(args.samples)
    np.savez_compressed(TABLE_PATH, eq=eq, count=count)
    t = PreflopTable(eq, count)
    print(f"wrote {TABLE_PATH} in {time.time() - start:.0f}s")
    for a, b in (("AsAh", "KsKh"), ("AsKs", "QhQd"), ("7c2d", "AhKh")):
        i, j = preflop_class(*parse_many(a)), preflop_class(*parse_many(b))
        print(f"  {a} vs {b}: {t.eq[i, j]:.3f}")
    for bb in (5, 10, 15):
        push, call = push_fold(t, bb)
        print(f"  push/fold at {bb}bb: small blind shoves {push @ t.p:.0%}, big blind calls {call @ t.p:.0%}")


if __name__ == "__main__":
    main()
