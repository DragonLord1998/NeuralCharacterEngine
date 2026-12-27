"""Small tools for turns and places. A turn is a 3 x 3 matrix that says how a bone is turned in the room, y is up, z is ahead."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import matrices, toward

UP, AHEAD, ONE = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.eye(3)

length = lambda v: float(np.sqrt(v @ v))
unit = lambda v, other=None: v / l if (l := length(v)) > 1e-7 else AHEAD if other is None else other
level = lambda v: np.array([v[0], 0.0, v[2]])
yaw = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
heading = lambda M: float(np.arctan2(M[0, 2], M[2, 2]))
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
ease = lambda t: t * t * t * (10 + t * (6 * t - 15)) if 0 < t < 1 else float(t >= 1)  # starts and ends without a jolt
soft = lambda t: t * t * (3 - 2 * t) if 0 < t < 1 else float(t >= 1)
quats = lambda R: Rotation.from_matrix(R).as_quat()
vectors = lambda R: Rotation.from_matrix(R).as_rotvec()
turned = lambda v: Rotation.from_rotvec(v).as_matrix()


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
    return rot(n / s * np.arctan2(s, a @ b))


def frame(d, pole):
    """axes along d, the second one across the plane of d and the pole"""
    n = unit(cross(d, pole))
    return np.stack((d, n, cross(d, n)), 1)


def bend(S, d, D, pole, a, b):
    """a limb of two bones, a and b long, from S along d, D long, its joint on the side of `pole`. -> the joint and the end"""
    u = unit(d)
    x = (a * a - b * b + D * D) / (2 * D)
    y = np.sqrt(max(a * a - x * x, 0))
    return S + u * x + unit(pole - u * (pole @ u)) * y, S + u * D


def blend(A, B, t):
    """turns between two sets of turns, each bone on its shortest way through the room"""
    return matrices(toward(quats(A), quats(B), t))


class Glide:
    """follows a goal without a jump in place, speed or push"""

    def __init__(self, x, fast):
        self.x = np.array(x, float)
        self.v = np.zeros_like(self.x)
        self.g = self.x.copy()
        self.w = fast

    def to(self, goal, dt, fast=None):
        w = fast or self.w
        self.g = self.g + (np.asarray(goal, float) - self.g) * (1 - np.exp(-2.5 * w * dt))
        y = self.x - self.g
        t = (self.v + w * y) * dt
        e = np.exp(-w * dt)
        self.x = self.g + (y + t) * e
        self.v = (self.v - w * t) * e
        return self.x
