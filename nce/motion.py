"""Movements that fit every character: the .motion.json format, see docs/formats.md."""

import base64
import json
from pathlib import Path
import numpy as np


def matrices(q):
    """turns x, y, z, w -> 3 x 3"""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    rows = (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w))
    rows += (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w))
    rows += (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))
    return np.stack(rows, -1).reshape(*q.shape[:-1], 3, 3)


def same(q, to):
    """q and -q are the same turn: the one closer to another"""
    return np.where((q * to).sum(-1, keepdims=True) < 0, -q, q)


def toward(a, b, t):
    """turns between a and b"""
    q = a * (1 - t) + same(b, a) * t
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


class Motion:
    """
    turns    pictures x bones x 4: how each bone is turned in the room (x, y, z, w), counted from the common pose
    hips     pictures x 3: where the hips are; 1 is as high as the hips of the character in the common pose
    bones    the roles these turns belong to
    parts    {'in': [0, 40], 'loop': [40, 100], 'out': [100, 140]}; a plain movement has none
    """

    def __init__(self, bones, turns, hips, fps=30, loop=False, name="", parts=None, about=None):
        self.bones, self.fps, self.loop, self.name, self.parts, self.about = list(bones), fps, bool(loop), name, parts or {}, about or {}
        self.turns, self.hips = np.array(turns, float), np.array(hips, float)
        self.known = None, None  # the last character it was asked for, and its `rows`
        if self.turns.shape != (len(self.hips), len(self.bones), 4):
            raise ValueError(f"{self.turns.shape} turns do not fit {len(self.hips)} pictures of {len(self.bones)} bones")
        for k in range(1, len(self.turns)):
            self.turns[k] = same(self.turns[k], self.turns[k - 1])

    @property
    def seconds(self):
        return len(self.hips) / self.fps if self.loop else (len(self.hips) - 1) / self.fps

    def at(self, t):
        """turns and hips after t seconds"""
        n, s = len(self.hips), t * self.fps
        s = s % n if self.loop else min(max(s, 0.0), n - 1)
        a = int(s) % n
        b, f = (a + 1) % n if self.loop else min(a + 1, n - 1), s - int(s)
        return toward(self.turns[a], self.turns[b], f), self.hips[a] * (1 - f) + self.hips[b] * f

    def on(self, c, t):
        """the same for one character: a 3 x 3 turn for every bone, and the place of the hips in metres"""
        q, h = self.at(t)
        if self.known[0] is not c:
            self.known = c, rows(c, self.bones)
        return np.concatenate((matrices(q), np.eye(3)[None]))[self.known[1]], h * c.tall

    # ---- files ----
    def save(self, path):
        pack = lambda a, kind: base64.b64encode(np.asarray(a).astype(kind).tobytes()).decode()
        q = self.turns / np.linalg.norm(self.turns, axis=-1, keepdims=True)
        d = dict(
            neural_motion=1, name=self.name, fps=self.fps, loop=self.loop, frames=len(self.hips), bones=self.bones, parts=self.parts, about=self.about
        )
        d.update(turns=pack(np.round(q * 32767), "<i2"), hips=pack(self.hips, "<f4"))
        Path(path).write_text(json.dumps(d))

    @classmethod
    def load(cls, file):
        """file: where it lies, or what is in it, as bytes"""
        inside = isinstance(file, (bytes, bytearray, memoryview))
        d = json.loads(bytes(file) if inside else Path(file).read_text())
        if not isinstance(d, dict) or d.get("neural_motion") != 1:
            raise ValueError(f"{'this' if inside else file} is no movement of this series")
        n, get = d["frames"], lambda k, kind: np.frombuffer(base64.b64decode(d[k]), kind).astype(float)
        turns = get("turns", "<i2").reshape(n, len(d["bones"]), 4) / 32767
        return cls(d["bones"], turns, get("hips", "<f4").reshape(n, 3), d["fps"], d["loop"], d["name"], d["parts"], d["about"])


def rows(c, roles):
    """which of the turns of some roles every bone of a character takes: its own, or that of the bone it hangs on, or the one after the last"""
    own = {c.roles[r]: k for k, r in enumerate(roles) if r in c.roles}
    out = np.full(len(c.parent), len(roles))
    for j, p in enumerate(c.parent):
        out[j] = own[j] if j in own else out[p] if p >= 0 else out[j]
    return out


def spread(c, turns):
    """turns by role -> turns of every bone of a character"""
    return np.stack((*turns.values(), np.eye(3)))[rows(c, turns)]
