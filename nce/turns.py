"""Small tools for turns and places. A turn is a 3 x 3 matrix that says how a bone is turned in the room, y is up, z is ahead."""

import math
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import matrices, toward

UP, AHEAD, ONE = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.eye(3)

length = lambda v: math.sqrt(v @ v)
unit = lambda v, other=None: v / l if (l := length(v)) > 1e-7 else AHEAD if other is None else other
level = lambda v: np.array([v[0], 0.0, v[2]])
heading = lambda M: float(np.arctan2(M[0, 2], M[2, 2]))
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
ease = lambda t: t * t * t * (10 + t * (6 * t - 15)) if 0 < t < 1 else float(t >= 1)  # starts and ends without a jolt
soft = lambda t: t * t * (3 - 2 * t) if 0 < t < 1 else float(t >= 1)
quats = lambda R: Rotation.from_matrix(R).as_quat()
vectors = lambda R: Rotation.from_matrix(R).as_rotvec()
turned = lambda v: Rotation.from_rotvec(v).as_matrix()


def yaw(a):
    """a turn about the upright axis"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def clip(x, low, high):
    """np.clip for one number, twenty times as quick"""
    return low if x < low else high if x > high else x


def crosses(a, b):
    """the same for many: 3 x n and one"""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def cross(a, b):
    """the direction square to both"""
    (x, y, z), (u, v, w) = a.tolist(), b.tolist()
    return np.array([y * w - z * v, z * u - x * w, x * v - y * u])


def rot(v):
    """matrix of a rotation vector"""
    x, y, z = float(v[0]), float(v[1]), float(v[2])  # plain numbers: for a single turn that is five times as quick as arrays
    a = math.sqrt(x * x + y * y + z * z)
    if a < 1e-9:
        return ONE
    x, y, z, c, s = x / a, y / a, z / a, math.cos(a), math.sin(a)
    k = 1 - c
    return np.array(
        [
            [c + k * x * x, k * x * y - s * z, k * x * z + s * y],
            [k * x * y + s * z, c + k * y * y, k * y * z - s * x],
            [k * x * z - s * y, k * y * z + s * x, c + k * z * z],
        ]
    )


def turn_of(M):
    """the rotation vector of one matrix"""
    v = 0.5 * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])  # the axis, as long as the sine of the angle
    c = 0.5 * (M[0, 0] + M[1, 1] + M[2, 2] - 1)
    if c < -0.99:
        return Rotation.from_matrix(M).as_rotvec()
    s = np.sqrt(v @ v)
    return v * (np.arctan2(s, c) / s) if s > 1e-9 else v


def twist_of(M, axis):
    """how far one matrix turns about an axis, whatever else it does"""
    v = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    c = 1 + M[0, 0] + M[1, 1] + M[2, 2]
    if c < 0.02:
        q = Rotation.from_matrix(M).as_quat()
        return wrap(2 * np.arctan2(q[:3] @ axis, q[3]))
    return 2 * np.arctan2(v @ axis, c)


def arc(a, b):
    """the shortest turn from one direction to another"""
    n = cross(a, b)
    s = length(n)
    if s < 1e-9:
        return ONE if a @ b > 0 else rot(np.pi * unit(cross(a, UP if abs(a[1]) < 0.9 else AHEAD)))
    return rot(n * (math.atan2(s, a @ b) / s))


def frame(d, pole):
    """axes along d, the second one across the plane of d and the pole"""
    (x, y, z), (u, v, w) = d.tolist(), unit(cross(d, pole)).tolist()
    return np.array([[x, u, y * w - z * v], [y, v, z * u - x * w], [z, w, x * v - y * u]])


def bend(S, d, D, pole, a, b):
    """a limb of two bones, a and b long, from S along d, D long, its joint on the side of `pole`. -> the joint and the end"""
    u = unit(d)
    x = (a * a - b * b + D * D) / (2 * D)
    y = math.sqrt(max(a * a - x * x, 0.0))
    return S + u * x + unit(pole - u * (pole @ u)) * y, S + u * D


def blend(A, B, t):
    """turns between two sets of turns, each bone on its shortest way through the room"""
    D = A.transpose(0, 2, 1) @ B
    S = 0.5 * (D - D.transpose(0, 2, 1))  # the axis from A to B, as long as the sine of the angle
    s, c = np.sqrt(0.5 * np.einsum("kab,kab->k", S, S)), 0.5 * (np.einsum("kaa->k", D) - 1)
    if c.min() < -0.99:  # half a turn has no such axis
        return matrices(toward(quats(A), quats(B), t))
    a, s = t * np.arctan2(s, c), np.maximum(s, 1e-9)
    return A @ (ONE + (np.sin(a) / s)[:, None, None] * S + ((1 - np.cos(a)) / (s * s))[:, None, None] * (S @ S))


@lru_cache(64)
def onward(w, dt):
    """what a Glide does in dt, as a matrix: from place, speed, where it is drawn to and the goal to the same a moment later"""
    e, near = math.exp(-w * dt), math.exp(-2.5 * w * dt)
    x, v, g = np.eye(4)[:3]
    g = near * g + [0, 0, 0, 1 - near]
    y = x - g
    t = (v + w * y) * dt
    return np.array([g + (y + t) * e, (v - w * t) * e, g, [0, 0, 0, 1]])


class Glide:
    """follows a goal without a jump in place, speed or push"""

    def __init__(self, x, fast):
        x = np.array(x, float)
        self.s, self.w = np.stack((x, np.zeros_like(x), x, x)), fast

    @property
    def x(self):
        return self.s[0]

    @property
    def v(self):
        return self.s[1]

    @v.setter
    def v(self, v):
        self.s[1] = v

    def to(self, goal, dt, fast=None):
        self.s[3] = goal
        self.s = onward(fast or self.w, dt) @ self.s
        return self.s[0]
