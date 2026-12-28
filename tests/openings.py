"""Can anybody look into a character through its clothes? There is no skin under a suit that is part of the model, so a hole in it would show the
inside. Pictures are taken from all round, and every place counts where the nearest face shows its back: a face of the suit, or of the skin of
trunk, upper arms and thighs. The hems at neck, sleeves and legs count too: there the limb has to fill them."""

import numpy as np

from nce.rig import LEGS, SIDE
from nce.turns import rot

PIXEL = 0.0012  # metres
APART = 0.0009  # metres between the points that a face is made of, less than a pixel


def around(n):
    """so many directions, evenly all round"""
    k = np.arange(n) + 0.5
    high, a = 1 - 2 * k / n, np.pi * (1 + 5**0.5) * k
    return np.stack((np.sqrt(1 - high**2) * np.cos(a), high, np.sqrt(1 - high**2) * np.sin(a)), 1)


def poses(rig):
    """eleven poses that pull at a suit: (turns of thigh and shin about x and z in degrees, trunk about x)"""
    X, Z = (lambda a, axis=axis: rot(np.radians(a) * np.eye(3)[axis]) for axis in (0, 2))
    legs = {
        "sitting": lambda s: (X(-88), X(0)),
        "deep squat": lambda s: (Z(SIDE[s] * 18) @ X(-110), X(25)),
        "legs 35 degrees apart": lambda s: (Z(SIDE[s] * 35),) * 2,
        "legs 50 degrees apart": lambda s: (Z(SIDE[s] * 50),) * 2,
        "a long step": lambda s: (X(-40), X(-10)) if s else (X(30), X(55)),
        "one knee up": lambda s: (X(-100), X(10)) if s else (X(0), X(0)),
        "sitting, knees apart": lambda s: (rot(np.array([0, np.radians(35) * SIDE[s], 0])) @ X(-88), X(0)),
        "legs back": lambda s: (X(25), X(60)),
    }
    out = {"standing": rig.stand}
    for name, turned in legs.items():
        R = X(np.degrees(0.5) if name == "deep squat" else 0) @ rig.stand
        for s, l in enumerate(LEGS):
            thigh, shin = turned(s)
            R[l[0]], R[rig.kids(l[1])] = thigh @ rig.stand[l[0]], shin @ rig.stand[rig.kids(l[1])]
        out[name] = R
    return out | {"on the back": X(-90) @ rig.stand, "on the back, knees up": X(-90) @ out["sitting"]}


def points(V, F):
    """the faces as points. -> of which face each of them is, and where"""
    a, b, c = (V[F[:, k]] for k in range(3))
    many = np.ceil(np.max([np.linalg.norm(p - q, axis=1) for p, q in ((a, b), (b, c), (c, a))], 0) / APART).astype(int).clip(1)
    of, at = [], []
    for m in np.unique(many):
        some = np.flatnonzero(many == m)
        i, j = np.array([(i, j) for i in range(m + 1) for j in range(m + 1 - i)]).T[..., None] / m
        of.append(np.repeat(some, len(i)))
        at.append((a[some, None] * (1 - i - j) + b[some, None] * i + c[some, None] * j).reshape(-1, 3))
    return np.concatenate(of), np.concatenate(at).astype("f4")


def openings(c, V, ways, faces=None, size=3):
    """c: the character, V: its points in some pose. -> how many places of a picture from each of these directions show nothing but the inside for
    so many pixels in both directions"""
    F = c.faces if faces is None else faces
    suit = np.unique(c.faces[slice(*next((a, b) for n, a, b in c.parts if n == "suit"))])
    bone = c.bones[np.arange(len(V)), c.weights.argmax(1)]
    ours = np.isin(bone, bone[suit])[F].all(1)  # whatever hangs on the bones that carry the suit: trunk, upper arms, thighs
    out = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    of, at = points(V, F)
    at = at - at.min(0) - 0.5 * np.ptp(at, axis=0)
    wide = int(2 * np.linalg.norm(at, axis=1).max() / PIXEL) + 4
    found = []
    for z in ways:
        x = np.cross([0, 1.0, 0] if abs(z[1]) < 0.9 else [1.0, 0, 0], z)
        x /= np.linalg.norm(x)
        i, j = ((at @ axis.astype("f4") / PIXEL + wide / 2).astype(int) for axis in (x, np.cross(z, x)))
        near, pixel = at @ z.astype("f4"), j * wide + i
        nearest = np.full(wide * wide, -np.inf, "f4")
        np.maximum.at(nearest, pixel, near)
        top = near >= nearest[pixel] - 1e-6
        back = (out[of[top]] @ z <= 0) & ours[of[top]]
        inside = np.zeros(wide * wide, bool)
        inside[pixel[top][back]] = True
        inside[pixel[top][~back]] = False  # a face seen from the front lies just as near: an edge
        inside = inside.reshape(wide, wide)
        for k in range(1, size):  # what is left has so many more beside it and above it
            inside = inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]
        found.append(int(inside.sum()))
    return np.array(found)
