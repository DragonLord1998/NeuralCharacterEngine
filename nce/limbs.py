"""A pose told by places: where hips, feet and hands are, how trunk, feet and hands are turned, and to which side knees and elbows point.

Between two such poses a foot that stands in both of them stays where it is. Legs and arms are worked out from the places, so knees and
elbows can only bend the way they do."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .motion import matrices, same
from .rig import ARMS, CHEST, HEAD, HIPS, LEGS, NECK, SIDE, SPINE
from .turns import UP, bend, cross, ease, length, level, quats, rot, turn_of, twist_of, unit

JOINTS = [l[:3] for l in LEGS] + [a[1:] for a in ARMS]  # hip, knee, ankle; shoulder, elbow, wrist
REST = dict(places=(5, 3), toes=(2,), twist=(8,), shrug=(2, 3))  # what a moment has besides turns


class Moment:
    """
    turns    of hips, spine, chest, neck, head, both feet, both hands, in the room
    places   of hips, both ankles, both wrists
    poles    to which side knees and elbows point
    toes     how far the toes of both feet are bent up
    twist    how far the bones of legs and arms are turned about themselves, beyond what knees and elbows say
    shrug    how the collar bones are turned, beyond what goes along with the hands
    """

    def __init__(self, turns, places, poles, toes=(0.0, 0.0), twist=None, shrug=None):
        self.turns, self.places, self.poles, self.toes = (np.array(v, float) for v in (turns, places, poles, toes))
        self.twist = np.zeros(8) if twist is None else twist
        self.shrug = np.zeros((2, 3)) if shrug is None else shrug

    @classmethod
    def of(cls, rig, R, hips):
        """from a pose of the rig"""
        P = rig.joints(R, hips)
        poles = []
        for a, b, c in JOINTS:
            n = unit(P[c] - P[a])
            k = P[b] - P[a]
            k = k - n * (k @ n)
            side = R[a] @ rig.axes[a][:, 1]  # stretched out it does not show its side; the bone still knows it
            poles.append(unit(k) if length(k) > 0.015 else unit(cross(side, n)))
        toes = [-turn_of(R[l[2]].T @ R[l[3]])[0] for l in LEGS]
        turns = R[[HIPS, SPINE, CHEST, NECK, HEAD, LEGS[0][2], LEGS[1][2], ARMS[0][3], ARMS[1][3]]]
        m = cls(turns, P[[HIPS, LEGS[0][2], LEGS[1][2], ARMS[0][3], ARMS[1][3]]], poles, toes)
        m.shrug = np.stack([turn_of(m.collar(rig, P[a[0]], s).T @ R[a[0]]) for s, a in enumerate(ARMS)])
        plain, _ = m.pose(rig)
        for i, j in enumerate(j for l in JOINTS for j in l[:2]):
            m.twist[i] = twist_of(plain[j].T @ R[j], rig.axes[j][:, 0])
        return m

    def pose(self, rig):
        """-> turns of all bones of the rig, and the hips"""
        n = len(rig.names)
        R, r, up = np.empty((n, 3, 3)), rig.rest, rig.up
        R[[HIPS, SPINE, CHEST, NECK]] = self.turns[:4]
        R[rig.kids(HEAD)] = self.turns[4]
        P = {HIPS: self.places[0]}
        on = lambda j: P[up[j]] + R[up[j]] @ (r[j] - r[up[j]])
        for j in (SPINE, CHEST, NECK, HEAD):
            P[j] = on(j)
        for s in (0, 1):
            h, _, a, t = LEGS[s]
            P[h] = on(h)
            self.limb(rig, R, P[h], s)
            R[a] = self.turns[5 + s]
            R[rig.kids(t)] = R[a] @ rot(np.array([-self.toes[s], 0.0, 0.0])) if rig.bends[s] else R[a]
            c, u, _, w = ARMS[s]
            P[c] = on(c)
            R[c] = self.collar(rig, P[c], s) @ rot(self.shrug[s])
            P[u] = on(u)
            self.limb(rig, R, P[u], 2 + s)
            R[rig.kids(w)] = self.turns[7 + s]
        return R, self.places[0].copy()

    def collar(self, rig, at, s):
        """how a collar bone that begins there is turned: the shoulder goes along with a hand that reaches out"""
        (c, u, _, _), C = ARMS[s], self.turns[2]
        reach = C.T @ (self.places[3 + s] - at) - (rig.rest[u] - rig.rest[c])
        lift, ahead = 0.35 * min(max(reach[1] / rig.arm[s] + 0.2, 0.0), 1.0), 0.35 * min(max(reach[2] / rig.arm[s], -0.5), 1.0)
        return C @ rot(np.array([0.0, -SIDE[s] * ahead, SIDE[s] * lift]))

    def limb(self, rig, R, S, k):
        """both bones of a leg or an arm, from where it begins to where its end should be"""
        first, second, _ = JOINTS[k]
        a, b = (rig.thigh[k], rig.shin[k]) if k < 2 else (rig.upper[k - 2], rig.fore[k - 2])
        d, pole = self.places[1 + k] - S, self.poles[k]
        E, X = bend(S, d, float(np.clip(length(d), 0.08 * (a + b), 0.9999 * (a + b))), pole, a, b)
        n = unit(cross(d, pole))  # both bones turn about this axis
        for j, v, twist in ((first, unit(E - S), self.twist[2 * k]), (second, unit(X - E), self.twist[2 * k + 1])):
            R[j] = np.stack((v, n, cross(v, n)), 1) @ rig.axes[j].T
            if twist:
                R[j] = R[j] @ rot(rig.axes[j][:, 0] * twist)

    def frames(self, rig, pose=None):
        """how legs and arms are turned as a whole: along the way from hip to ankle, and across the plane in which the knee bends. pose: this
        moment as turns and hips, if they are known already"""
        R, h = pose or self.pose(rig)
        P, out = rig.joints(R, h), []
        for (a, _, c), pole in zip(JOINTS, self.poles):
            u = unit(P[c] - P[a])
            n = unit(cross(u, pole))
            out.append(np.stack((u, n, cross(u, n)), 1))
        return np.stack(out)


def low(rig, bones, R):
    """how far the skin of these bones reaches down from the first of them, turned like this as one piece"""
    p = rig.v[np.isin(rig.main, bones)] - rig.rest[bones[0]]
    return float(-(p @ R[1]).min())


class Way:
    """a movement through some moments, each at its time"""

    def __init__(self, rig, times, moments, loop=False, turns=None):
        """turns: those of every moment and the frames of its limbs, if they are known already"""
        self.rig, self.times, self.moments = rig, np.asarray(times, float), moments
        self.long = float(self.times[-1])
        # knees and elbows go round with the whole leg or arm; a side to point to would jump when it is passed on the way
        turns = quats(np.concatenate([np.concatenate((m.turns, m.frames(rig))) for m in moments]) if turns is None else np.concatenate(turns))
        turns = turns.reshape(len(moments), -1, 4)
        for k in range(1, len(turns)):
            turns[k] = np.where((turns[k] * turns[k - 1]).sum(-1, keepdims=True) < 0, -turns[k], turns[k])
        # one more moment at both ends: the same, so that it begins and ends without a jolt, or of the round before and after
        t = np.r_[self.times[0] - 0.2, self.times, self.long + 0.2]
        before, after = (turns[-2], turns[1]) if loop else (turns[0], turns[-1])
        if loop:
            t[0], t[-1] = self.times[-2] - self.long, self.long + self.times[1]
            before, after = (np.where((e * o).sum(-1, keepdims=True) < 0, -e, e) for e, o in ((before, turns[0]), (after, turns[-1])))
        rest = np.stack([np.concatenate([getattr(m, k).ravel() for k in REST]) for m in moments])
        ends = (rest[-2], rest[1]) if loop else (rest[0], rest[-1])
        rows = np.concatenate((np.stack((before, *turns, after)).reshape(len(t), -1), np.stack((ends[0], *rest, ends[1]))), 1)
        self.line = PchipInterpolator(t, rows)  # one for all of it: making it takes longer than what it does

    def moment(self, t):
        """after t seconds; or many of them, for many t"""
        a, many = self.line(t), np.shape(t)
        turns, rest = matrices(a[..., :52].reshape(*many, 13, 4)), {}
        k = 52
        for name, shape in REST.items():
            n = int(np.prod(shape))
            rest[name], k = a[..., k : k + n].reshape(*many, *shape), k + n
        return Moment(turns[..., :9, :, :], poles=-turns[..., 9:, :, 2], **rest)


class Fade:
    """From one movement into another, both going on. The trunk and the arms turn over; a foot that stands at another place is lifted
    and put there, first one, then the other, and a foot that stands where it should be stays"""

    def __init__(self, rig):
        self.rig, self.first, self.turns, self.sign = rig, None, None, None

    def mix(self, A, B, u):
        """A, B: turns of all bones and place of the hips in both movements; u: how far it is, 0 to 1"""
        if u >= 1:
            return B
        rig, (R0, h0), (R1, h1) = self.rig, A, B
        a, b = Moment.of(rig, R0, h0), Moment.of(rig, R1, h1)
        far = [length(level(b.places[1 + s] - a.places[1 + s])) for s in (0, 1)]
        if self.first is None:
            self.first = int(far[1] > far[0])  # the foot that has the longer way goes first
            self.steps = sum(f > 0.03 for f in far) > 1
        m, now = ease(u), [ease(u), ease(u)]
        if self.steps:
            now[self.first], now[1 - self.first] = ease(min(1.0, u / 0.55)), ease(max(0.0, (u - 0.45) / 0.55))
        # trunk, head and fingers through the room, the arms as they hang on the chest, the legs as a whole
        n, arms = len(R0), [j for a in ARMS for j in rig.kids(a[0])]
        on = [rig.up[j] for j in arms]
        go = self.between(*(np.concatenate((R, R[on].transpose(0, 2, 1) @ R[arms], M.frames(rig, (R, h))[:2])) for M, (R, h) in ((a, A), (b, B))))
        R = go(slice(n), m)
        for j, p, B in zip(arms, on, go(slice(n, n + len(arms)), m)):
            R[j] = R[p] @ B
        h = h0 * (1 - m) + h1 * m
        for s, l in enumerate(LEGS):
            v = now[s]
            F, feet = go([n + len(arms) + s, l[2]], v)
            place = a.places[1 + s] * (1 - v) + b.places[1 + s] * v + UP * min(0.07, 0.3 * far[s] * (far[s] > 0.02)) * np.sin(np.pi * v) ** 2
            leg = Moment(np.zeros((9, 3, 3)), np.stack([h, place, place, h, h]), [-F[:, 2]] * 4, twist=a.twist * (1 - v) + b.twist * v)
            H = h + R[HIPS] @ (rig.rest[l[0]] - rig.rest[HIPS])
            leg.limb(rig, R, H, s)
            R[l[2]] = feet
            toes = a.toes[s] * (1 - v) + b.toes[s] * v
            R[rig.kids(l[3])] = feet @ rot(np.array([-toes, 0.0, 0.0])) if rig.bends[s] else feet
        return R, h

    def between(self, A, B):
        """-> what gives some of the turns, t of the way from A to B. Which way round each of them goes is chosen once: both movements go on
        meanwhile, and where they are half a turn apart, the shorter way can be another one a moment later. A turn is two quaternions, q and
        -q; the one that is closer to the moment before is the one that goes on"""
        q = quats(np.concatenate((A, B))).reshape(2, -1, 4)
        self.turns = q = q if self.turns is None else same(q, self.turns)
        if self.sign is None:
            self.sign = np.where((q[0] * q[1]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
        return lambda some, t: matrices(q[0, some] * (1 - t) + self.sign[some] * q[1, some] * t)
