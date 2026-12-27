"""A whole way at once: poses, joints and skin for many moments in one go. That costs hardly more than for two or three of them one after
the other, so a way can be looked at from its beginning to its end between two pictures. The first axis always counts the moments."""

import numpy as np

from .limbs import JOINTS, Moment
from .rig import ARMS, CHEST, HEAD, HIPS, LEGS, NECK, SIDE, SPINE
from .turns import AHEAD


# ---- turns.py for many: the last one or two axes are a direction or a turn ----
def units(v, other=AHEAD):
    l = np.sqrt(dots(v, v))[..., None]
    return np.where(l > 1e-7, v / np.maximum(l, 1e-7), other)


def dots(a, b):
    x, y, z = (a[..., k] * b[..., k] for k in (0, 1, 2))
    return x + y + z  # a sum over so short an axis takes NumPy four times as long


def square(a, b):
    """the directions square to both"""
    x, y, z, u, v, w = a[..., 0], a[..., 1], a[..., 2], b[..., 0], b[..., 1], b[..., 2]
    return np.stack((y * w - z * v, z * u - x * w, x * v - y * u), -1)


def rots(v):
    """matrices of rotation vectors"""
    a = np.sqrt(dots(v, v))
    x, y, z = np.moveaxis(v / np.maximum(a, 1e-9)[..., None], -1, 0)
    c, s = np.cos(a), np.sin(a)
    k = 1 - c
    rows = (c + k * x * x, k * x * y - s * z, k * x * z + s * y, k * x * y + s * z, c + k * y * y, k * y * z - s * x)
    return np.stack((*rows, k * x * z - s * y, k * y * z + s * x, c + k * z * z), -1).reshape(*a.shape, 3, 3)


def eases(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10 + t * (6 * t - 15))


class Many(Moment):
    """many moments: every field of a Moment has one axis more, in front"""

    @classmethod
    def of(cls, moments):
        return cls(**{k: np.stack([getattr(m, k) for m in moments]) for k in vars(moments[0])})

    def pose(self, rig):
        """-> turns of all bones of the rig, and the hips"""
        r, T, at, many = rig.rest, self.turns, self.places, len(self.places)
        R, S = np.empty((many, len(rig.names), 3, 3)), np.empty((many, 4, 3))  # S: where the limbs begin
        R[:, [HIPS, SPINE, CHEST, NECK]] = T[:, :4]
        R[:, rig.kids(HEAD)] = T[:, 4:5]
        C = T[:, 2]
        chest = at[:, 0] + T[:, 0] @ (r[SPINE] - r[HIPS]) + T[:, 1] @ (r[CHEST] - r[SPINE])
        for s, (c, u, _, w) in enumerate(ARMS):
            S[:, s] = at[:, 0] + T[:, 0] @ (r[LEGS[s][0]] - r[HIPS])
            collar = chest + C @ (r[c] - r[CHEST])
            reach = np.einsum("ta,tab->tb", at[:, 3 + s] - collar, C) - (r[u] - r[c])
            lift = 0.35 * np.clip(reach[:, 1] / rig.arm[s] + 0.2, 0, 1)
            ahead = 0.35 * np.clip(reach[:, 2] / rig.arm[s], -0.5, 1)
            along = rots(np.stack((0 * lift, -SIDE[s] * ahead, SIDE[s] * lift), 1))  # the shoulder goes along with a hand that reaches out
            R[:, c] = C @ along @ rots(self.shrug[:, s])
            S[:, 2 + s] = collar + R[:, c] @ (r[u] - r[c])
            R[:, rig.kids(w)] = T[:, 7 + s : 8 + s]
        # both bones of all legs and arms, from where they begin to where their ends should be
        a, b = np.r_[rig.thigh, rig.upper], np.r_[rig.shin, rig.fore]
        d = at[:, 1:] - S
        D = np.clip(np.sqrt(dots(d, d)), 0.08 * (a + b), 0.9999 * (a + b))
        u = units(d)
        x = (a * a - b * b + D * D) / (2 * D)
        y = np.sqrt(np.maximum(a * a - x * x, 0))
        E = u * x[..., None] + units(self.poles - u * dots(self.poles, u)[..., None]) * y[..., None]  # knee or elbow, seen from S
        n = units(square(d, self.poles))  # both bones turn about this axis
        for i, v in enumerate((units(E), units(u * D[..., None] - E))):
            bones = [j[i] for j in JOINTS]
            A = np.stack([rig.axes[j] for j in bones])
            R[:, bones] = np.stack((v, n, square(v, n)), -1) @ A.swapaxes(1, 2) @ rots(A[:, :, 0] * self.twist[:, i::2, None])
        for s, l in enumerate(LEGS):
            R[:, l[2]] = F = T[:, 5 + s]
            R[:, rig.kids(l[3])] = (F @ rots(self.toes[:, s, None] * [-1.0, 0.0, 0.0]) if rig.bends[s] else F)[:, None]
        return R, at[:, 0].copy()


def joints(rig, R, hips):
    """where the bones begin"""
    return hips[:, None] + rig.line @ np.einsum("tkab,kb->tka", R[:, np.maximum(rig.up, 0)], rig.seg)


class Skin:
    """some points of the skin as one table: what every turn and every joint adds to each of them"""

    def __init__(self, rig, some):
        c, bones = rig.c, len(rig.names)
        self.K = np.zeros((len(some), bones, 4))
        for b, w in zip(c.bones[some].T, c.weights[some].T):
            p = np.einsum("nab,nb->na", c.made[b], c.file_points[some] - c.file_joints[b]) / rig.size + rig.far[b]
            np.add.at(self.K, (np.arange(len(some)), rig.own[b]), np.c_[p, np.ones(len(p))] * w[:, None])
        self.used = np.flatnonzero(np.abs(self.K).sum((0, 2)))  # few bones hold skin of their own
        self.K = self.K[:, self.used].reshape(len(some), -1).T

    def heights(self, R, P):
        """how high every point is"""
        X = np.concatenate((R[:, self.used, 1], P[:, self.used, 1:2]), 2)
        return X.reshape(len(X), -1) @ self.K

    def points(self, R, P, some=slice(None)):
        """where some of them are"""
        X = np.moveaxis(np.concatenate((R[:, self.used], P[:, self.used, :, None]), 3), 2, 1)
        return np.moveaxis((X.reshape(3 * len(X), -1) @ self.K[:, some]).reshape(len(X), 3, -1), 1, 2)
