"""Remembering opponents from one match to the next.

A season plays the same bots again and again, and the first hands of a match,
before the bot has seen what the opponent is, are where most of its losses to
shove bots come from. OpponentMemory keeps what each opponent did in past
matches, keyed by its name, and hands the next match a head start.

It is built so it can't be turned into a weapon (play like a shover for five
matches, then switch):
  * Capped: whatever the history, a prior is worth at most CAP chances per kind
    of spot, so a few hands of new behaviour outweigh it.
  * Fading: every finished match halves the weight of everything before it.
  * The match itself counts in full on top, and mode decisions look at the sum.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path

from .allin import OpponentModel

CAP = 12.0          # most chances a remembered prior counts for, per spot
DECAY = 0.5         # weight left on older matches after each new one


def to_dict(m: OpponentModel) -> dict:
    return {"spots": {k: dict(v) for k, v in m.spots.items()}, "vs_jam": list(m.vs_jam),
            "vs_bet": list(m.vs_bet), "vs_jam_pot": {k: list(v) for k, v in m.vs_jam_pot.items()},
            "river_shown": list(m.river_shown)}


def from_dict(d: dict) -> OpponentModel:
    m = OpponentModel()
    for k, v in d.get("spots", {}).items():
        if k in m.spots:
            m.spots[k].update({x: float(v.get(x, 0)) for x in ("jam", "raise", "fold", "n")})
    for name in ("vs_jam", "vs_bet", "river_shown"):
        if name in d and len(d[name]) == len(getattr(m, name)):
            setattr(m, name, [float(x) for x in d[name]])
    for k, v in d.get("vs_jam_pot", {}).items():
        if k in m.vs_jam_pot and len(v) == 2:
            m.vs_jam_pot[k] = [float(x) for x in v]
    return m


def _scale_group(values, n_index, cap):
    n = values[n_index]
    if n <= cap or n <= 0:
        return values
    f = cap / n
    return [x * f for x in values]


def capped(m: OpponentModel, cap=CAP) -> OpponentModel:
    """The same rates, worth at most `cap` chances per kind of spot."""
    out = OpponentModel()
    for k, v in m.spots.items():
        jam, rai, fold, n = _scale_group([v["jam"], v["raise"], v["fold"], v["n"]], 3, cap)
        out.spots[k] = {"jam": jam, "raise": rai, "fold": fold, "n": n}
    out.vs_jam = _scale_group(list(m.vs_jam), 1, cap)
    out.vs_bet = _scale_group(list(m.vs_bet), 2, cap)
    out.vs_jam_pot = {k: _scale_group(list(v), 1, cap) for k, v in m.vs_jam_pot.items()}
    out.river_shown = _scale_group(list(m.river_shown), 1, cap)
    return out


def merged(old: OpponentModel, new: OpponentModel, decay=DECAY) -> OpponentModel:
    """old faded by `decay`, plus new in full."""
    out = OpponentModel()
    for k in out.spots:
        out.spots[k] = {x: decay * old.spots[k][x] + new.spots[k][x] for x in ("jam", "raise", "fold", "n")}
    out.vs_jam = [decay * a + b for a, b in zip(old.vs_jam, new.vs_jam)]
    out.vs_bet = [decay * a + b for a, b in zip(old.vs_bet, new.vs_bet)]
    out.vs_jam_pot = {k: [decay * a + b for a, b in zip(old.vs_jam_pot[k], new.vs_jam_pot[k])] for k in out.vs_jam_pot}
    out.river_shown = [decay * a + b for a, b in zip(old.river_shown, new.river_shown)]
    return out


class OpponentMemory:
    """Per-opponent history, kept in memory and (with a path) in a JSON file."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.lock = threading.Lock()
        self.data = {}
        if self.path and self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
            except (OSError, ValueError):
                self.data = {}          # a broken file just means starting fresh

    def prior(self, name) -> OpponentModel | None:
        with self.lock:
            d = self.data.get(name)
        return capped(from_dict(d["model"])) if d else None

    def matches(self, name) -> int:
        return int(self.data.get(name, {}).get("matches", 0))

    def update(self, name, match_model: OpponentModel):
        """Fold one finished match into the history and save."""
        with self.lock:
            d = self.data.get(name)
            old = from_dict(d["model"]) if d else OpponentModel()
            self.data[name] = {"model": to_dict(merged(old, match_model)),
                               "matches": (d or {}).get("matches", 0) + 1}
            self._save()

    def _save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)          # atomic: a crash never leaves half a file
