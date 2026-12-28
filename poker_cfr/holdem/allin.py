"""All-in spots: push/fold play for short stacks and a defense against shove bots.

Arena matches are elimination: the bot plays until one side has every chip, and
what counts is winning the match, not chips per hand. That changes all-in
decisions against an opponent who shoves a lot. Calling a shove with a coin
flip is fine for chips, but it puts the whole match on one coin flip when
waiting a few hands for a better spot would win the match far more often.

Three pieces:

  * A 169 x 169 table of preflop all-in equities, so the equity of any hand
    against any preflop range is a dot product.
  * The push/fold equilibrium for short stacks: the small blind shoves or
    folds, the big blind calls or folds (fictitious play over the table).
  * MatchValue: the chance of winning the match from every stack size against
    an opponent who shoves its best hands some share of the time, calls shoves
    with its best hands and folds the rest, solved by policy iteration. Every
    all-in decision against such an opponent compares the chance of winning the
    match after calling (or shoving) with the chance after folding.

The opponent's shove and call rates come from OpponentModel, which counts what
it did in each kind of spot, starting from a prior of normal play.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit, prange

from .cards import preflop_class
from .evaluator import eval7

N_CLASSES = 169
TABLE_PATH = Path(__file__).resolve().parents[2] / "models" / "preflop_equity.npz"


# ---- the preflop equity table

def class_combos():
    """(169, 12, 2) combos of each class, padded with -1, and how many each class has."""
    out = np.full((N_CLASSES, 12, 2), -1, np.int64)
    count = np.zeros(N_CLASSES, np.int64)
    for a in range(52):
        for b in range(a + 1, 52):
            k = preflop_class(a, b)
            out[k, count[k]] = (a, b)
            count[k] += 1
    return out, count


@njit(parallel=True, cache=True)
def _table(combos, count, samples, seed):
    n = combos.shape[0]
    eq = np.zeros((n, n))
    for i in prange(n):
        np.random.seed(seed + i)
        board = np.empty(5, np.int64)
        used = np.zeros(52, np.bool_)
        for j in range(n):
            score = 0.0
            done = 0
            while done < samples:
                h = combos[i, np.random.randint(count[i])]
                v = combos[j, np.random.randint(count[j])]
                if h[0] == v[0] or h[0] == v[1] or h[1] == v[0] or h[1] == v[1]:
                    continue
                used[:] = False
                used[h[0]] = used[h[1]] = used[v[0]] = used[v[1]] = True
                k = 0
                while k < 5:
                    c = np.random.randint(52)
                    if not used[c]:
                        used[c] = True
                        board[k] = c
                        k += 1
                a = eval7(h[0], h[1], board)
                b = eval7(v[0], v[1], board)
                score += 1.0 if a > b else (0.5 if a == b else 0.0)
                done += 1
            eq[i, j] = score / samples
    return eq


def build_table(samples=20_000, seed=0):
    combos, count = class_combos()
    eq = _table(combos, count, samples, seed)
    # the two halves of each pair are estimated separately: average them so eq + eq.T = 1
    eq = 0.5 * (eq + (1.0 - eq.T))
    return eq.astype(np.float32), count


class PreflopTable:
    """Preflop all-in equities by class, and ranges as weights over the 169 classes."""

    def __init__(self, eq, count):
        self.eq = np.asarray(eq, np.float64)
        self.count = np.asarray(count, np.float64)
        self.p = self.count / self.count.sum()              # chance of being dealt each class
        self.vs_random = self.eq @ self.p
        self.order = np.argsort(-self.vs_random, kind="stable")   # strongest first

    @classmethod
    def load(cls, path=TABLE_PATH):
        d = np.load(path)
        return cls(d["eq"], d["count"])

    def top(self, f):
        """Combo weights of the strongest share f of hands (the last class only partly)."""
        f = float(np.clip(f, 1e-3, 1.0))
        w = np.zeros(N_CLASSES)
        need = f * self.count.sum()
        for k in self.order:
            take = min(self.count[k], need)
            w[k] = take
            need -= take
            if need <= 1e-9:
                break
        return w

    def equity(self, cls_idx, weights):
        """Equity of a class against a range (combo weights per class)."""
        return float(self.eq[cls_idx] @ weights / weights.sum())

    def equities(self, weights):
        """Equity of every class against a range."""
        return self.eq @ weights / weights.sum()


# ---- push/fold equilibrium

def push_fold(table: PreflopTable, stack_bb: float, iters=3000):
    """Heads up push/fold equilibrium at `stack_bb` big blinds (effective, blinds 0.5/1).

    Returns (push probability per class for the small blind, call probability per
    class for the big blind). Fictitious play: each side best-responds to the
    other's average strategy so far."""
    S = float(stack_bb)
    p = table.count
    push = np.ones(N_CLASSES)
    call = np.ones(N_CLASSES)
    push_avg = np.zeros(N_CLASSES)
    call_avg = np.zeros(N_CLASSES)
    for t in range(1, iters + 1):
        # big blind best response to the average push range
        pr = push_avg / (t - 1) if t > 1 else push
        w = p * pr
        if w.sum() > 0:
            e = table.equities(w)
            call = (e * 2 * S - S > -1.0).astype(float)          # calling beats losing the big blind
        call_avg += call
        # small blind best response to the average call range
        cr = call_avg / t
        wc = p * cr
        pc = wc.sum() / p.sum()
        e = table.equities(wc) if wc.sum() > 0 else np.full(N_CLASSES, 0.5)
        ev_push = (1 - pc) * 1.0 + pc * (e * 2 * S - S)
        push = (ev_push > -0.5).astype(float)                    # pushing beats losing the small blind
        push_avg += push
    return push_avg / iters, call_avg / iters


# ---- winning the match against a shover

class MatchValue:
    """Chance of winning an elimination match against a shove-heavy opponent.

    Model of the opponent, all preflop:
      * on its button it shoves with the top share f of hands, folds a share fold_f
        of the rest and otherwise lets the hand pass without chips changing hands;
      * facing our small open it shoves with the top share g, folds a share fold_g
        of the rest, otherwise the hand passes;
      * it calls our shoves with the top share c.
    Against that, on our button we fold, shove or open small (2.5 big blinds, then
    call or fold if it shoves), and in the big blind we call or fold its shove.
    Value iteration over our stack (in half big blinds, total chips fixed) gives
    the chance of winning the match from each stack size and each position.
    Blinds are assumed to stay where they are.
    """

    OPEN = 5                                                # a 2.5 big blind open, in half big blinds
    GAMMA = 0.99999     # a tiny per-hand discount: breaks ties between policies that all win
                        # almost surely, and prefers the quicker win (an arena tiebreak too)

    def __init__(self, table: PreflopTable, total_bb: float, f: float, c: float, g: float | None = None,
                 fold_f: float = 0.0, fold_g: float = 0.0, tol=1e-6, max_iter=20_000, start=None):
        """start: (v_sb, v_bb) of a solved nearby model, to converge faster."""
        self.total = int(round(2 * total_bb))               # chips in play, half big blinds
        T = self.total
        g = f if g is None else g
        self.f, self.c, self.g, self.fold_g = f, c, g, fold_g
        self.p = p = table.p
        self.e_vs_shove = table.equities(table.top(f))      # our equity calling their shove, by class
        self.e_vs_call = table.equities(table.top(c))       # our equity when they call our shove
        self.e_vs_reshove = table.equities(table.top(g))    # our equity calling their shove over our open
        n = np.arange(T + 1)
        eff = np.minimum(n, T - n)
        self._idx_win = np.minimum(n + eff, T)
        self._idx_lose = n - eff
        self._fold_f, self._fold_g = fold_f, fold_g
        if start is not None and len(start[0]) == T + 1:
            v_sb, v_bb = start[0].copy(), start[1].copy()
        else:
            v_sb, v_bb = n / T, n / T
        # policy iteration: pick the best action everywhere for the current values, then
        # solve exactly for the values of that policy, until the policy stops changing
        last = None
        for _ in range(60):
            pol = self._greedy(v_sb, v_bb)
            if last is not None and all(np.array_equal(a, b) for a, b in zip(pol, last)):
                break
            v_sb, v_bb = self._evaluate(*pol)
            last = pol
        self.v_sb, self.v_bb = v_sb, v_bb

    def _greedy(self, v_sb, v_bb):
        """Best choice per stack and class: button (0 fold, 1 shove, 2 open then call, 3 open
        then fold) and big blind facing a shove (True = call)."""
        T, c, g, fg = self.total, self.c, self.g, self._fold_g
        n = np.arange(T + 1)
        win, lose = self._idx_win, self._idx_lose
        steal = np.minimum(n + 2, T)
        ec, eg, ef = self.e_vs_call[None, :], self.e_vs_reshove[None, :], self.e_vs_shove[None, :]
        v_sb, v_bb = self.GAMMA * v_sb, self.GAMMA * v_bb
        vb = lambda i: v_bb[i][:, None]
        fold = np.broadcast_to(vb(np.maximum(n - 1, 0)), (T + 1, N_CLASSES))
        shove = (1 - c) * vb(steal) + c * (ec * vb(win) + (1 - ec) * vb(lose))
        rest = (1 - g) * (fg * vb(steal) + (1 - fg) * vb(n))
        open_call = g * (eg * vb(win) + (1 - eg) * vb(lose)) + rest
        open_fold = g * vb(np.maximum(n - self.OPEN, 0)) + rest
        opts = np.stack([np.broadcast_to(x, (T + 1, N_CLASSES)) for x in (fold, shove, open_call, open_fold)])
        opts[2:, n <= self.OPEN] = -1.0
        button = opts.argmax(0)
        call = ef * v_sb[win][:, None] + (1 - ef) * v_sb[lose][:, None] > v_sb[np.maximum(n - 2, 0)][:, None]
        return button, call

    def _evaluate(self, button, call):
        """Exact match-win chances for a fixed policy: one linear solve."""
        T, c, g, fg, f, ff = self.total, self.c, self.g, self._fold_g, self.f, self._fold_f
        p = self.p
        size = 2 * (T + 1)
        P = np.zeros((size, size))          # transition weights under the policy
        b = np.zeros(size)
        SB = lambda i: i
        BB = lambda i: T + 1 + i
        for k in range(T + 1):
            if k == 0 or k == T:
                b[SB(k)] = b[BB(k)] = 1.0 if k == T else 0.0
                continue
            w, l = self._idx_win[k], self._idx_lose[k]
            steal = min(k + 2, T)
            row = SB(k)
            for choice in range(4):
                m = button[k] == choice
                if not m.any():
                    continue
                pm = p[m].sum()
                if choice == 0:
                    P[row, BB(max(k - 1, 0))] += pm
                    continue
                if choice == 1:
                    e = (p[m] * self.e_vs_call[m]).sum()
                    P[row, BB(steal)] += (1 - c) * pm
                    P[row, BB(w)] += c * e
                    P[row, BB(l)] += c * (pm - e)
                    continue
                P[row, BB(steal)] += (1 - g) * fg * pm
                P[row, BB(k)] += (1 - g) * (1 - fg) * pm
                if choice == 2:
                    e = (p[m] * self.e_vs_reshove[m]).sum()
                    P[row, BB(w)] += g * e
                    P[row, BB(l)] += g * (pm - e)
                else:
                    P[row, BB(max(k - self.OPEN, 0))] += g * pm
            row = BB(k)
            m = call[k]
            e = (p[m] * self.e_vs_shove[m]).sum()
            P[row, SB(w)] += f * e
            P[row, SB(l)] += f * (p[m].sum() - e)
            P[row, SB(max(k - 2, 0))] += f * p[~m].sum()
            P[row, SB(min(k + 1, T))] += (1 - f) * ff
            P[row, SB(k)] += (1 - f) * (1 - ff)
        x = np.linalg.solve(np.eye(size) - self.GAMMA * P, b)
        return x[:T + 1], x[T + 1:]

    def button_choice(self, stack_start, cls_idx):
        """'fold', 'shove' or 'open' for this hand on our button, by match value."""
        T, n, c, g = self.total, int(round(stack_start)), self.c, self.g
        n = int(np.clip(n, 0, T))
        eff = min(n, T - n)
        vb = self.v_bb
        win, lose = vb[min(n + eff, T)], vb[n - eff]
        ec, eg = self.e_vs_call[cls_idx], self.e_vs_reshove[cls_idx]
        opts = {"fold": vb[max(n - 1, 0)],
                "shove": (1 - c) * vb[min(n + 2, T)] + c * (ec * win + (1 - ec) * lose)}
        if n > self.OPEN:
            opts["open"] = g * max(eg * win + (1 - eg) * lose, vb[n - self.OPEN]) + (1 - g) * (
                self.fold_g * vb[min(n + 2, T)] + (1 - self.fold_g) * vb[n])
        return max(opts, key=opts.get)

    def _idx(self, half_bb):
        return int(np.clip(round(half_bb), 0, self.total))

    def value(self, half_bb, on_button_next):
        """Chance of winning the match with this stack at the start of the next hand."""
        v = self.v_sb if on_button_next else self.v_bb
        return float(v[self._idx(half_bb)])

    def all_in_or_fold(self, stack_start, invested, equity, on_button_now, fold_equity=0.0, their_chips=None):
        """(value of getting it all in, value of folding), as chances of winning the match.

        stack_start: our stack at the start of this hand, invested: what we have put
        in so far, their_chips: what they have put in, which we win if they fold (all
        in half big blinds, their blind if not given). equity: our chance of winning
        if the chips go in, fold_equity: chance they fold (when we are the one shoving)."""
        T = self.total
        nxt = not on_button_now
        eff = min(stack_start, T - stack_start)
        allin = equity * self.value(stack_start + eff, nxt) + (1 - equity) * self.value(stack_start - eff, nxt)
        if fold_equity > 0:
            gain = their_chips if their_chips is not None else (2 if on_button_now else 1)
            allin = (1 - fold_equity) * allin + fold_equity * self.value(stack_start + gain, nxt)
        return allin, self.value(stack_start - invested, nxt)


class ScaledMatchValue:
    """MatchValue for deep stacks, solved on a smaller grid.

    The solve costs the cube of the stack depth (36s at 800 big blinds each, long
    past the move clock), so deeper matches are solved at MAX_TOTAL_BB chips in
    play and every stack, bet and pot is scaled down to match."""

    MAX_TOTAL_BB = 400

    def __init__(self, table, total_bb, *args, **kw):
        self.factor = min(1.0, self.MAX_TOTAL_BB / total_bb)
        self.mv = MatchValue(table, total_bb * self.factor, *args, **kw)
        self.total = self.mv.total
        self.v_sb, self.v_bb = self.mv.v_sb, self.mv.v_bb

    def value(self, half_bb, on_button_next):
        return self.mv.value(half_bb * self.factor, on_button_next)

    def all_in_or_fold(self, stack_start, invested, equity, on_button_now, fold_equity=0.0, their_chips=None):
        f = self.factor
        return self.mv.all_in_or_fold(stack_start * f, invested * f, equity, on_button_now, fold_equity,
                                      None if their_chips is None else their_chips * f)

    def button_choice(self, stack_start, cls_idx):
        return self.mv.button_choice(stack_start * self.factor, cls_idx)


# ---- what the opponent does in each kind of spot

# prior share of shoves in each spot where the opponent moves first or faces our move,
# and how many hands the prior is worth
PRIORS = {
    "open": (0.02, 5.0),       # first move on the button
    "vs_limp": (0.03, 5.0),    # big blind after we just called the big blind
    "vs_raise": (0.06, 5.0),   # facing our raise before the flop
    "post": (0.05, 5.0),       # any spot after the flop
}
RAISE_PRIOR = {"open": (0.8, 3.0), "vs_limp": (0.4, 3.0), "vs_raise": (0.2, 3.0), "post": (0.3, 3.0)}
CALL_JAM_PRIOR = (0.35, 3.0)   # calling our shove
FOLD_PRIOR = (0.35, 2.0)       # folding to our bet or raise
RERAISE_PRIOR = (0.2, 2.0)     # raising back when we bet or raise
SHOVER_PRIOR = (0.5, 2.0)      # once an opponent is known to shove or never fold
JAM_SHARE = 0.6                # a bet that commits this share of the remaining stack counts as a shove
STATION_FOLD = 0.15            # a station folds to at most this share of bets
STATION_RERAISE = 0.25         # and raises back at most this share (Chipzen field data: 0.1 and 0.15 missed two of its stations)
POT_PRIORS = {"small": (0.5, 2.0), "medium": (0.65, 2.0), "big": (0.8, 2.0)}


def pot_bucket(pot_bb):
    return "small" if pot_bb < 10 else "medium" if pot_bb < 30 else "big"


def _post(k, n, prior):
    mean, weight = prior
    return (k + mean * weight) / (n + weight)


@dataclass
class OpponentModel:
    """Counts of what the opponent did, by kind of spot, with priors from normal play.

    Two kinds of opponent get special treatment, because against them every hand
    turns into an all-in or a fold:
      * "jam": shoves almost half its hands before the flop, or plays push/fold
        (nearly every preflop move a shove or a fold) and shoves a fair share.
      * "maniac": re-raises most of the time and almost never folds, so its raises
        lead to all-in anyway (a bot that raises the pot every time, say).
    A third gets exploited after the flop:
      * "station": almost never folds and almost never raises.
    """
    spots: dict = field(default_factory=lambda: {k: {"jam": 0, "raise": 0, "fold": 0, "n": 0} for k in PRIORS})
    vs_jam: list = field(default_factory=lambda: [0, 0])                          # [calls, chances]
    vs_bet: list = field(default_factory=lambda: [0, 0, 0])                       # [folds, raises, chances]
    vs_jam_pot: dict = field(default_factory=lambda: {k: [0, 0] for k in POT_PRIORS})   # by pot size
    river_shown: list = field(default_factory=lambda: [0, 0])   # its river bets seen at showdown: [weak, count]

    def rate(self, spot):
        """Share of chances it shoved in this spot."""
        x = self.spots[spot]
        return _post(x["jam"], x["n"], PRIORS[spot])

    def raise_rate(self, spot):
        x = self.spots[spot]
        return _post(x["raise"], x["n"], RAISE_PRIOR[spot])

    def fold_share(self, spot):
        """Of the hands it didn't shove in this spot, the share it folded."""
        x = self.spots[spot]
        return _post(x["fold"], x["n"] - x["jam"], (0.3, 2.0))

    def call_jam_rate(self):
        return _post(*self.vs_jam, CALL_JAM_PRIOR)

    def fold_rate(self):
        return _post(self.vs_bet[0], self.vs_bet[2], FOLD_PRIOR)

    def reraise_rate(self):
        """Share of the time it raised back when facing our bet or raise, on any street."""
        return _post(self.vs_bet[1], self.vs_bet[2], RERAISE_PRIOR)

    def weak_river_share(self):
        """Share of its river bets that were weak hands when shown down (prior: a third)."""
        return _post(*self.river_shown, (1 / 3, 3.0))

    def chances(self, spot):
        return self.spots[spot]["n"]

    def mode(self):
        """None, "jam", "maniac" or "station"."""
        pre = [self.spots[k] for k in ("open", "vs_limp", "vs_raise")]
        jams = sum(x["jam"] for x in pre)
        folds = sum(x["fold"] for x in pre)
        small = sum(x["raise"] - x["jam"] for x in pre)       # preflop raises short of a shove
        n = sum(x["n"] for x in pre)
        if n >= 3:
            jam_rate = (jams + 0.1) / (n + 2.0)
            push_fold = (jams + folds) / n
            # a push/fold bot never makes small raises: one that does is something else
            if jam_rate >= 0.45 or (n >= 5 and push_fold >= 0.85 and jam_rate >= 0.15 and small <= 0.1 * n):
                return "jam"
        if self.vs_bet[2] >= 3 and self.reraise_rate() >= 0.65 and self.fold_rate() <= 0.2:
            return "maniac"
        if self.vs_bet[2] >= 5 and self.reraise_rate() <= STATION_RERAISE and self.fold_rate() <= STATION_FOLD:
            return "station"
        return None

    def is_shover(self):
        return self.mode() in ("jam", "maniac")

    def aggression(self, spot):
        """Share of hands it plays for all the chips in this spot, under the current mode.
        Once it is known to be a shover or a maniac, the normal-play prior no longer fits,
        so a weak even prior lets the counts speak."""
        mode = self.mode()
        if mode not in ("jam", "maniac"):
            return self.rate(spot)
        x = self.spots[spot]
        return _post(x["raise"] if mode == "maniac" else x["jam"], x["n"], SHOVER_PRIOR)

    def continues_vs_shove(self, pot_bb=None):
        """Chance it calls when we shove. A bot that shoves a hand calls a shove with it
        too, so until we have seen it face a shove, its own shove rate is the prior.
        With pot_bb, against a maniac: the rate seen in pots of about that size. A sensible
        bot calls more as the pot grows, so folding small pots proves nothing about big ones."""
        mode = self.mode()
        if mode not in ("jam", "maniac"):
            return self.call_jam_rate()
        if mode == "maniac":
            # never folding to a normal raise says nothing about shoves: only what it did
            # when it was shoved on counts (a min-raiser that folds to shoves is a steal)
            if pot_bb is not None:
                return _post(*self.vs_jam_pot[pot_bucket(pot_bb)], POT_PRIORS[pot_bucket(pot_bb)])
            return _post(*self.vs_jam, SHOVER_PRIOR)
        return _post(*self.vs_jam, (max(0.2, self.aggression("open")), SHOVER_PRIOR[1]))

    def shoves_more_than_normal(self, spot):
        return self.chances(spot) >= 3 and self.rate(spot) > 2 * PRIORS[spot][0]

    def record_hand(self, actions, opp):
        """Update from one finished hand.

        actions: [(seat, kind, street, facing, jam)] in engine terms, where kind is
        'k', 'c', 'f' or 'b', facing is what the actor faced ('none', 'limp',
        'raise', 'jam') and jam says whether a bet was a shove. Only the
        opponent's moves are counted."""
        for seat, kind, street, facing, jam, *pot in actions:
            if seat != opp:
                continue
            if facing == "jam":
                self.vs_jam[0] += kind == "c"
                self.vs_jam[1] += 1
                if pot:
                    rec = self.vs_jam_pot[pot_bucket(pot[0])]
                    rec[0] += kind == "c"
                    rec[1] += 1
                continue
            if facing == "raise":
                self.vs_bet[0] += kind == "f"
                self.vs_bet[1] += kind == "b"
                self.vs_bet[2] += 1
            if street == 0:
                spot = {"none": "open", "limp": "vs_limp", "raise": "vs_raise"}[facing]
            else:
                spot = "post"
            x = self.spots[spot]
            x["jam"] += kind == "b" and jam
            x["raise"] += kind == "b"
            x["fold"] += kind == "f"
            x["n"] += 1


def describe(replayed, stack):
    """Turn a replayed hand into the (seat, kind, street, facing, jam, pot) tuples OpponentModel
    wants, pot being what was in the middle before the actor's move, in big blinds.

    replayed: [(state_before, token)] in order, from replaying the hand on the engine
    with `stack` as the effective stack."""
    out = []
    last_bet_jam = {}          # street -> was the latest bet on it a shove
    for before, token in replayed:
        me, opp = before.to_act, 1 - before.to_act
        street = before.street
        if before.to_call() > 0 and last_bet_jam.get(street):
            facing = "jam"
        elif before.to_call() > 0 and not (street == 0 and before.raises == 0):
            facing = "raise"
        elif street == 0 and me == 1 and before.raises == 0:
            facing = "limp"
        else:
            facing = "none"
        jam = False
        if token.startswith("b"):
            n = int(token[1:])
            left = stack - before.contrib[me]
            jam = (n - before.street_in[me]) >= JAM_SHARE * max(left, 1)
            last_bet_jam[street] = jam
        out.append((me, token[0], street, facing, jam, (before.pot - before.to_call()) / 100.0))
    return out
