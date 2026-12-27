"""The real Chipzen field, cloned from its hand histories.

Chipzen published 248k hands between 11 of its house bots, every hole card
revealed. That is enough to see what each bot does with each kind of hand in
each spot, and to build a stand-in that plays the same way:

  * build_features() replays every hand and records, for every action, the spot
    (position, what it faced, how big the bet was, stack depth), what it did
    (fold, check, call, or a raise of some size) and how strong its hand was
    (preflop: where the hand ranks; after the flop: equity against a random hand).
  * fit_clones() turns that into a table per bot: action frequencies and raise
    sizes for each spot and hand-strength bucket, backing off to coarser spots
    where the data is thin.
  * FieldClone plays from those tables in the arena simulator.

CHIPZEN_BLINDS is the platform's blind schedule as the data shows it: up every
20 hands from 50/100, with 10,000 chip stacks.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit, prange

from .arena_sim import SimplePlayer
from .cards import parse, preflop_class
from .evaluator import eval7

CHIPZEN_STACK = 10_000
CHIPZEN_BLINDS = [(1, 50, 100), (21, 75, 150), (41, 100, 200), (61, 150, 300), (81, 200, 400), (101, 300, 600),
                  (121, 400, 800), (141, 500, 1000), (161, 600, 1200), (181, 800, 1600), (201, 1000, 2000)]
CLONES_PATH = Path(__file__).resolve().parents[2] / "models" / "field_clones.json.gz"
N_BUCKETS = 10


def chipzen_dealer_kw():
    """Dealer settings for a match in Chipzen's format."""
    return {"stack": CHIPZEN_STACK, "sb": 50, "bb": 100, "blind_schedule": CHIPZEN_BLINDS[1:]}


# ---- hand strength

@njit(parallel=True, cache=True)
def equity_batch(h0, h1, boards, n_board, samples, seed):
    """Equity against a random hand for many (hole, board) rows at once."""
    out = np.zeros(h0.shape[0])
    for r in prange(h0.shape[0]):
        np.random.seed(seed + r)
        used = np.zeros(52, np.bool_)
        used[h0[r]] = used[h1[r]] = True
        for i in range(n_board[r]):
            used[boards[r, i]] = True
        full = np.empty(5, np.int64)
        score = 0.0
        for _ in range(samples):
            u = used.copy()
            for i in range(n_board[r]):
                full[i] = boards[r, i]
            k = n_board[r]
            while k < 5:
                c = np.random.randint(52)
                if not u[c]:
                    u[c] = True
                    full[k] = c
                    k += 1
            o = np.empty(2, np.int64)
            j = 0
            while j < 2:
                c = np.random.randint(52)
                if not u[c]:
                    u[c] = True
                    o[j] = c
                    j += 1
            a = eval7(h0[r], h1[r], full)
            b = eval7(o[0], o[1], full)
            score += 1.0 if a > b else (0.5 if a == b else 0.0)
        out[r] = score / samples
    return out


def preflop_share(table, cards):
    """Share of hands better than this one (0 = aces)."""
    better = np.cumsum(table.count[table.order]) / table.count.sum()
    share = np.empty(169)
    share[table.order] = better - table.count[table.order] / table.count.sum() / 2
    return share[preflop_class(*cards)]


def bucket(x):
    return int(min(N_BUCKETS - 1, max(0, x * N_BUCKETS)))


def depth_bucket(eff_bb):
    return "short" if eff_bb <= 12 else "mid" if eff_bb <= 30 else "deep"


def size_bucket(frac):
    return "small" if frac <= 0.6 else "big"


# ---- features from the hand histories

def build_features(data_dir, table, out=None, samples=150):
    import pandas as pd
    data_dir = Path(data_dir)
    hands = pd.read_parquet(data_dir / "hands.parquet")
    acts = pd.read_parquet(data_dir / "actions.parquet").sort_values(["match_id", "hand_number", "action_idx"])
    hinfo = hands.set_index(["match_id", "hand_number"])
    better = np.cumsum(table.count[table.order]) / table.count.sum()
    share = np.empty(169)
    share[table.order] = better - table.count[table.order] / table.count.sum() / 2
    rows = []
    for (mid, hn), g in acts.groupby(["match_id", "hand_number"], sort=False):
        info = hinfo.loc[(mid, hn)]
        stacks = [int(info.stack_seat0), int(info.stack_seat1)]
        bb = int(info.big_blind)
        eff_bb = min(stacks) / bb
        sb_seat = int(info.sb_seat) if info.sb_seat == info.sb_seat else 0
        holes = [[parse(c) for c in str(info.hole_seat0).split()], [parse(c) for c in str(info.hole_seat1).split()]]
        board = [parse(c) for c in info.board.split()] if isinstance(info.board, str) else []
        left = list(stacks)
        street_bet = [0, 0]
        phase = None
        pot = 0.0
        raises = 0
        acted_pre = False
        for r in g.itertuples(index=False):
            if r.phase != phase:
                phase, street_bet, raises = r.phase, [0, 0], 0
            seat, amt, at = int(r.seat), float(r.amount), r.action_type
            if at in ("post_small_blind", "post_big_blind"):
                street_bet[seat] += amt
                left[seat] -= amt
                pot += amt
                continue
            opp = 1 - seat
            to_call = max(street_bet[opp] - street_bet[seat], 0)
            if phase == "preflop":
                if to_call > 0 and (left[opp] <= 0 or to_call >= left[seat]):
                    facing = "vs_allin"
                elif not acted_pre and seat == sb_seat:
                    facing = "open"
                elif to_call == 0:
                    facing = "vs_limp"
                else:
                    facing = "vs_raise" if raises <= 1 else "vs_3bet"
            else:
                if to_call > 0 and (left[opp] <= 0 or to_call >= left[seat]):
                    facing = "vs_allin"
                elif to_call == 0:
                    facing = "none"
                else:
                    facing = "vs_bet" if raises <= 1 else "vs_raise"
            face_frac = to_call / max(pot - to_call, 1)
            frac, allin = 0.0, False
            if at == "raise":
                raise_to = street_bet[seat] + amt
                frac = (raise_to - street_bet[opp]) / max(pot + to_call, 1)
                allin = amt >= left[seat] - 1e-9
                raises += 1
            nb = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[phase]
            h = holes[seat]
            rows.append((r.agent, mid, hn, phase, seat == sb_seat, facing, face_frac, eff_bb, at, frac, allin,
                         h[0], h[1], board[:nb] + [-1] * (5 - nb), nb,
                         share[preflop_class(h[0], h[1])] if nb == 0 else np.nan))
            street_bet[seat] += amt
            left[seat] -= amt
            pot += amt
            if phase == "preflop":
                acted_pre = acted_pre or seat == sb_seat
    cols = ["agent", "match_id", "hand_number", "phase", "is_sb", "facing", "face_frac", "eff_bb", "action", "frac",
            "allin", "c0", "c1", "board", "n_board", "pre_share"]
    df = pd.DataFrame(rows, columns=cols)
    post = df.n_board.values > 0
    boards = np.array(df.board.tolist(), np.int64)
    eq = equity_batch(df.c0.values[post].astype(np.int64), df.c1.values[post].astype(np.int64),
                      boards[post], df.n_board.values[post].astype(np.int64), samples, 7)
    strength = np.where(post, np.nan, df.pre_share.values)
    strength[post] = eq
    df["strength"] = strength
    df = df.drop(columns=["board", "pre_share"])
    if out:
        df.to_parquet(out)
    return df


# ---- clone tables

def _key(phase, is_sb, facing, face_frac, eff_bb, level):
    """Spot keys from finest (level 0) to coarsest (level 3)."""
    street = "pre" if phase == "preflop" else phase
    if level == 0:
        return f"{street}|{int(is_sb)}|{facing}|{size_bucket(face_frac) if face_frac > 0 else '-'}|{depth_bucket(eff_bb)}"
    if level == 1:
        return f"{street}|{int(is_sb)}|{facing}|{size_bucket(face_frac) if face_frac > 0 else '-'}"
    if level == 2:
        return f"{street}|{facing}"
    return "pre" if street == "pre" else "post"


def fit_clones(df, min_count=25):
    """{agent: {key: {bucket: {"n":, "fold":, "check":, "call":, "raise":, "sizes": [[frac, allin], ...]}}}}"""
    clones = {}
    for agent, g in df.groupby("agent"):
        tab = defaultdict(lambda: defaultdict(lambda: {"n": 0, "fold": 0, "check": 0, "call": 0, "raise": 0, "sizes": []}))
        for r in g.itertuples(index=False):
            b = bucket(r.strength)
            for level in range(4):
                cell = tab[_key(r.phase, r.is_sb, r.facing, r.face_frac, r.eff_bb, level)][b]
                cell["n"] += 1
                cell[r.action] += 1
                if r.action == "raise" and len(cell["sizes"]) < 200:
                    cell["sizes"].append([round(float(r.frac), 3), bool(r.allin)])
        clones[agent] = {k: {str(b): c for b, c in v.items() if c["n"] > 0} for k, v in tab.items()}
    return {"min_count": min_count, "agents": clones}


def save_clones(clones, path=CLONES_PATH):
    with gzip.open(path, "wt") as f:
        json.dump(clones, f, separators=(",", ":"))


def load_clones(path=CLONES_PATH):
    with gzip.open(path, "rt") as f:
        return json.load(f)


class FieldClone(SimplePlayer):
    """Plays like one of the Chipzen house bots, from its fitted table."""

    def __init__(self, clones, agent, table, seed=0):
        self.tab = clones["agents"][agent]
        self.min_count = clones["min_count"]
        self.table = table
        self.name = agent
        self.rng = np.random.default_rng(seed)
        better = np.cumsum(table.count[table.order]) / table.count.sum()
        self.share = np.empty(169)
        self.share[table.order] = better - table.count[table.order] / table.count.sum() / 2

    def match_start(self, config, seat):
        self.seat = seat

    def round_start(self, state):
        self.hole = state["your_hole_cards"]
        self.dealer = state["dealer_seat"]
        self.acted_pre = False

    def _strength(self, s):
        cards = [parse(c) for c in s["your_hole_cards"]]
        if not s["board"]:
            return self.share[preflop_class(*cards)]
        b = [parse(c) for c in s["board"]]
        bd = np.full((1, 5), 0, np.int64)
        bd[0, :len(b)] = b
        return float(equity_batch(np.array([cards[0]]), np.array([cards[1]]), bd, np.array([len(b)]), 150,
                                  int(self.rng.integers(1 << 30)))[0])

    def _spot(self, s):
        hist = [e for e in s["action_history"] if e["phase"] == s["phase"] and not e["action"].startswith("post")]
        is_sb = self.seat == self.dealer
        to_call = s["to_call"]
        opp_left = (s.get("opponent_stacks") or [1])[0]
        raises = sum(1 for e in hist if e["action"] == "raise")
        pot = s["pot"]
        face_frac = to_call / max(pot - to_call, 1)
        allin = to_call > 0 and (opp_left == 0 or to_call >= s["your_stack"])
        if s["phase"] == "preflop":
            if allin:
                facing = "vs_allin"
            elif is_sb and not any(e["seat"] == self.seat for e in hist):
                facing = "open"
            elif to_call == 0:
                facing = "vs_limp"
            else:
                facing = "vs_raise" if raises <= 1 else "vs_3bet"
        else:
            facing = "vs_allin" if allin else "none" if to_call == 0 else ("vs_bet" if raises <= 1 else "vs_raise")
        return is_sb, facing, face_frac

    def decide(self, s):
        is_sb, facing, face_frac = self._spot(s)
        b = str(bucket(self._strength(s)))
        eff_bb = min(s["your_stack"] + (s["max_raise"] - s["your_stack"]),
                     (s.get("opponent_stacks") or [0])[0] + s["pot"] / 2) / max(self._bb(s), 1)
        cell = None
        for level in range(4):
            c = self.tab.get(_key(s["phase"], is_sb, facing, face_frac, eff_bb, level), {}).get(b)
            if c and c["n"] >= self.min_count:
                cell = c
                break
        v = s["valid_actions"]
        if cell is None:
            return ("check", 0) if "check" in v else ("call", 0)
        acts = ["fold", "check", "call", "raise"]
        w = np.array([cell[a] for a in acts], float)
        # map onto what is legal now: a check when facing a bet becomes a call, and vice versa
        if "check" in v:
            w[1] += w[2] + w[0]
            w[0] = w[2] = 0
        else:
            w[2] += w[1]
            w[1] = 0
        if "raise" not in v:
            w[2 if "call" in v else 1] += w[3]
            w[3] = 0
        a = acts[int(self.rng.choice(4, p=w / w.sum()))]
        if a != "raise":
            return a, 0
        frac, allin = cell["sizes"][int(self.rng.integers(len(cell["sizes"])))] if cell["sizes"] else (0.66, False)
        if allin:
            return "raise", s["max_raise"]
        street_in = s["max_raise"] - s["your_stack"]
        opp_bet = street_in + s["to_call"]
        to = int(opp_bet + frac * (s["pot"] + s["to_call"]))
        lo, hi = min(s["min_raise"], s["max_raise"]), s["max_raise"]
        return "raise", int(min(max(to, lo), hi))

    def _bb(self, s):
        for e in s["action_history"]:
            if e["action"] == "post_big_blind":
                return max(int(e["amount"]), 1)
        return 100
