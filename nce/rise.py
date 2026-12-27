"""Getting up from the floor, for any body: no recorded movement, only a few moments that everybody goes through, worked out from the
lengths and the thickness of this body.

From the back: sit up, pull the feet in, lean forward over them into a squat, stand. From the belly: push up onto hands and knees, trunk
up, one foot forward, push off from the front knee, the other foot beside it.

A moment is given by places: hips, ankles and wrists, how trunk, feet and hands are turned, and to which side knees and elbows point.
What lies between two moments is interpolated in these terms, so that a foot or a hand on the floor stays where it is, and the legs and
arms are worked out from that. Before it begins the whole way is looked at, and whatever would go through the floor is lifted."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .motion import matrices
from .rig import ARMS, CHEST, HEAD, HIPS, LEGS, NECK, SIDE, SPINE
from .turns import UP, bend, cross, ease, length, level, quats, rot, turn_of, unit, vectors, wrap, yaw

LOOKS = 40  # so many moments of the way are checked beforehand
MOST = 0.20  # metres that anything is lifted at most to keep it out of the floor
LEFT = np.array([1.0, 0.0, 0.0])


JOINTS = [l[:3] for l in LEGS] + [a[1:] for a in ARMS]  # hip, knee, ankle; shoulder, elbow, wrist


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
        plain, _ = m.pose(rig)
        m.shrug = vectors(np.stack([plain[a[0]].T @ R[a[0]] for a in ARMS]))
        plain, _ = m.pose(rig)
        for i, j in enumerate(j for l in JOINTS for j in l[:2]):
            q = quats(plain[j].T @ R[j])
            m.twist[i] = wrap(2 * np.arctan2(q[:3] @ rig.axes[j][:, 0], q[3]))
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
            C = self.turns[2]
            reach = (C.T @ (self.places[3 + s] - P[c]) - (r[u] - r[c])) * [SIDE[s], 1, 1]
            lift, ahead = 0.35 * np.clip(reach[1] / rig.arm[s] + 0.2, 0, 1), 0.35 * np.clip(reach[2] / rig.arm[s], -0.5, 1)
            R[c] = C @ rot(np.array([0.0, -SIDE[s] * ahead, SIDE[s] * lift])) @ rot(self.shrug[s])  # the shoulder goes along with a hand that reaches out
            P[u] = on(u)
            self.limb(rig, R, P[u], 2 + s)
            R[rig.kids(w)] = self.turns[7 + s]
        return R, self.places[0].copy()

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

    def frames(self, rig):
        """how legs and arms are turned as a whole: along the way from hip to ankle, and across the plane in which the knee bends"""
        R, h = self.pose(rig)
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


class Up:
    """the way from lying to standing"""

    def __init__(self, rig, R, hips, things=()):
        """R, hips: how the body lies now. things: rows of x, y, z, width, height, depth, angle that are in the way"""
        self.rig, self.t = rig, 0.0
        # points of the skin that are watched, and what is changed when they are too low: 0 the hips, 1 to 4 where a foot or a hand is,
        # 5 to 8 to which side a knee or an elbow points
        self.some = np.arange(len(rig.v))[:: max(1, len(rig.v) // 2500)]
        main, x = rig.main[self.some], rig.v[self.some]
        self.group = np.zeros(len(x), int)
        for k, (a, b, c) in enumerate([l[:3] for l in LEGS] + [a[1:] for a in ARMS]):
            half = lambda i, j: (x - rig.rest[i]) @ (rig.rest[j] - rig.rest[i]) > 0.5 * length(rig.rest[j] - rig.rest[i]) ** 2
            self.group[(main == a) & half(a, b) | (main == b) & ~half(b, c)] = 5 + k
            self.group[(main == b) & half(b, c) | np.isin(main, rig.kids(c))] = 1 + k
        self.first = Moment.of(rig, R, hips)
        routes = {"back": self.from_back(), "belly": self.from_belly(R)}
        self.name, psi, at = self.choose(routes, R, hips, things)
        times, moments = routes[self.name]
        self.times = np.r_[0.0, np.cumsum(times)]
        self.long = float(self.times[-1])
        self.moments = [self.first] + [self.moved(m, psi, at) for m in moments]
        x = self.moments[-1].places[0] - yaw(psi) @ rig.J[HIPS]
        self.spot = float(x[0]), float(x[2]), float(psi)
        self.string()
        self.fingers = [j for a in ARMS for j in rig.kids(a[3])[1:]]  # they are straight in all moments; how they lie now fades
        self.curl = vectors(R[rig.up[self.fingers]].transpose(0, 2, 1) @ R[self.fingers]) if self.fingers else None
        self.lift, self.swing = np.zeros((LOOKS, 9)), np.zeros((LOOKS, 4))
        self.clear()

    # ---- the moments, looking ahead, the hips above the middle ----
    def hands_down(self, s, out, ahead, fingers):
        """a hand flat on the floor, seen from the hips -> its turn and place"""
        point = unit(np.array([SIDE[s] * fingers[0], 0.0, fingers[1]]))
        H = np.stack((point * SIDE[s], UP, np.cross(point * SIDE[s], UP)), 1)
        return H, np.array([SIDE[s] * out, low(self.rig, self.rig.kids(ARMS[s][3]), H), ahead])

    def moment(self, hips, trunk, feet, hands, seat=False):
        """hips: height and how far ahead; trunk: how far hips, spine, chest, neck and head are bent ahead; feet: (out, ahead, height or
        None: on the floor, bent down, toes bent up, pole); hands: (turn, place, pole)"""
        rig = self.rig
        turns, places, poles, toes = [rot(LEFT * a) for a in trunk], [np.array([0.0, hips[0], hips[1]])], [], []
        for s, (out, ahead, high, down, toe, pole) in enumerate(feet):
            F = rot(np.array([0.0, SIDE[s] * 0.12, 0.0])) @ rot(LEFT * down) @ rig.stand[LEGS[s][2]]
            turns.append(F)
            high = self.sole(s, F, toe) if high is None else high
            places.append(np.array([SIDE[s] * out, high, ahead]))
            poles.append(np.array(pole, float) * [SIDE[s], 1, 1])
            toes.append(toe)
        for s, (H, at, pole) in enumerate(hands):
            turns.append(H)
            places.append(at)
            poles.append(np.array(pole, float) * [SIDE[s], 1, 1])
        m = Moment(turns, places, poles, toes)
        if seat:  # the hips as high as the flesh below them is thick
            for _ in range(4):
                R, h = m.pose(rig)
                m.places[0][1] -= rig.skin(R, rig.joints(R, h), self.some[self.group == 0])[:, 1].min()
        return m

    def sole(self, s, F, toe):
        """how high the ankle is when the foot touches the floor"""
        rig, (_, _, a, t) = self.rig, LEGS[s]
        if not rig.bends[s]:
            return low(rig, rig.kids(a), F)
        ball = F @ (rig.rest[t] - rig.rest[a])
        return max(low(rig, [a], F), low(rig, rig.kids(t), F @ rot(np.array([-toe, 0.0, 0.0]))) - ball[1])

    def from_back(self):
        rig = self.rig
        L, wide = float(rig.leg.mean()), abs(rig.J[LEGS[0][2]][0]) + 0.02
        free = lambda s, *at: (rot(np.array([-0.5, 0.0, 0.0])) @ rot(np.array([0.0, 0.0, -SIDE[s] * 1.0])), np.array([SIDE[s] * at[0], at[1], at[2]]))
        behind = [(*self.hands_down(s, 0.30, -0.16, (0.9, -0.3)), (0.5, 0.2, -1.0)) for s in (0, 1)]
        beside = (*self.hands_down(1, 0.27, -0.10, (0.9, 0.2)), (0.6, 0.3, -1.0))
        knees = (0.25, 1.0, 0.2)
        sit = self.moment((0.1, 0.0), (-0.30, -0.12, 0.05, 0.15, 0.20), [(wide + 0.02, 0.62 * L, None, 0.0, 0.0, knees)] * 2, behind, True)
        gather = self.moment(
            (0.1, 0.0), (0.25, 0.45, 0.62, 0.35, 0.10), [(wide + 0.03, 0.36 * L, None, 0.0, 0.0, knees)] * 2, [(*free(0, 0.20, 0.45, 0.52), (1, 0, -0.3)), beside], True
        )
        feet = [(wide + 0.03, 0.36 * L, None, 0.0, 0.0, (0.3, 0.6, 1.0))] * 2
        reach = [(*free(s, 0.21, 0.66, 0.36 * L + 0.36), (1, -0.2, -0.2)) for s in (0, 1)]
        squat = self.moment((0.42 * L, 0.36 * L - 0.17), (0.66, 0.78, 0.74, 0.42, 0.10), feet, reach)
        half = [(*free(s, 0.21, 0.72 * L, 0.36 * L + 0.24), (1, -0.2, -0.6)) for s in (0, 1)]
        rising = self.moment((0.74 * L + 0.05, 0.36 * L - 0.12), (0.52, 0.58, 0.52, 0.30, 0.12), feet, half)
        return (1.5, 0.75, 0.75, 0.55, 0.85), [sit, gather, squat, rising, self.standing(0.36 * L)]

    def from_belly(self, R):
        rig = self.rig
        L, thigh, shin, wide = float(rig.leg.mean()), float(rig.thigh.mean()), float(rig.shin.mean()), abs(rig.J[LEGS[0][2]][0])
        s = 0 if R[CHEST][1, 0] > 0 else 1  # the leg that lies higher goes first
        high = low(rig, [LEGS[0][1]], rot(LEFT * 1.4)) + thigh * 0.995
        both = lambda a, b: [a, b] if s == 0 else [b, a]
        hang = lambda k, *at: (rot(np.array([-0.35, 0.0, 0.0])) @ rot(np.array([0.0, 0.0, -SIDE[k] * 1.3])), np.array([SIDE[k] * at[0], at[1], at[2]]))
        # hands and knees
        back = (wide, -shin * 0.99, None, 2.55, 0.0, (0.0, -0.5, 1.0))
        shoulder = rig.rest[ARMS[0][1]] - rig.rest[HIPS]
        far = float((rot(LEFT * 1.48) @ shoulder)[2])
        arms = [(*self.hands_down(k, shoulder[0] + 0.04, far + 0.02, (0.15, 1.0)), (0.5, 0.0, -1.0)) for k in (0, 1)]
        four = self.moment((high, 0.0), (1.42, 1.50, 1.46, 1.05, 0.70), [back, back], arms)
        # the trunk up
        beside = [(*hang(k, 0.25, high + 0.02, 0.10), (0.6, 0.0, -1.0)) for k in (0, 1)]
        tucked = (wide, -shin * 0.97, None, 1.75, 0.70, (0.0, -0.5, 1.0))
        kneel = self.moment((high - 0.03, -0.05), (0.18, 0.22, 0.16, 0.10, 0.05), [tucked, tucked], beside)
        # one foot forward, a hand on that knee
        front = (wide + 0.01, 0.42 * L, None, 0.0, 0.0, (0.15, 0.8, 0.6))
        half = self.moment((high - 0.01, 0.04), (0.20, 0.26, 0.24, 0.16, 0.08), both(front, tucked), beside)
        self.on_knee(half, s)
        rear = (wide, 0.42 * L - 0.45, None, 0.80, 0.70, (0.0, 0.3, 1.0))
        out = [(*hang(k, 0.29, 0.80 * L, 0.42 * L - 0.12), (0.8, 0.0, -0.8)) for k in (0, 1)]
        push = self.moment((0.76 * L + 0.05, 0.42 * L - 0.18), (0.44, 0.50, 0.46, 0.26, 0.12), both(front, rear), out)
        self.on_knee(push, s)
        return (1.5, 0.95, 0.9, 0.85, 1.0), [four, kneel, half, push, self.standing(0.42 * L)]

    def on_knee(self, m, s):
        """a hand on the front knee, from above"""
        rig = self.rig
        R, h = m.pose(rig)
        P = rig.joints(R, h)
        k, hip = P[LEGS[s][1]], P[LEGS[s][0]]
        point = unit(np.array([-0.15 * SIDE[s], -0.45, 0.9]))
        back = unit(np.cross(np.cross(point, UP), point))  # away from the palm
        m.turns[7 + s] = np.stack((point * SIDE[s], back, np.cross(point * SIDE[s], back)), 1)
        m.places[3 + s] = k - unit(k - hip) * 0.09 + [0.02 * SIDE[s], 0.115, -0.03]
        m.poles[2 + s] = np.array([SIDE[s], 0.0, -0.6])

    def standing(self, ahead):
        """as the character always stands"""
        m = Moment.of(self.rig, self.rig.stand, self.rig.base)
        m.places += [0.0, 0.0, ahead - 0.5 * (m.places[1][2] + m.places[2][2])]
        return m

    @staticmethod
    def moved(m, psi, at):
        """a moment seen in the room"""
        Y = yaw(psi)
        return Moment(Y @ m.turns, m.places @ Y.T + at, m.poles @ Y.T, m.toes, m.twist, m.shrug)

    def choose(self, routes, R, hips, things):
        """which way, in which direction and from where: as little turning as possible, and nothing that stands around in the way"""
        P = self.rig.joints(R, hips)
        ways = np.arange(24) * np.pi / 12
        near = [(0.0, 0.0)] + [(d * np.sin(a), d * np.cos(a)) for d in (0.2, 0.4, 0.7, 1.0) for a in np.arange(8) * np.pi / 4] * bool(len(things))
        options, shapes = [], {}
        for name, (_, moments) in routes.items():
            K, h = moments[0].pose(self.rig)
            shapes[name] = np.concatenate([self.rig.joints(*m.pose(self.rig))[: LEGS[1][3] + 1] for m in moments])
            for psi in ways:
                Y = yaw(psi)
                turn = sum(m * length(turn_of(Y @ K[j] @ R[j].T)) ** 2 for j, m in ((HIPS, 1.0), (CHEST, 1.0), (LEGS[0][0], 0.4), (LEGS[1][0], 0.4)))
                options += [(turn + 12 * np.hypot(a, b), name, psi, np.array([hips[0] + a, 0.0, hips[2] + b])) for a, b in near]
        options.sort(key=lambda o: o[0])
        if not len(things):
            return options[0][1:]
        best = None
        for _, name, psi, at in options:
            line = np.linspace(P[HIPS], at, 8) * [1, 0, 1] + [0, 0.3, 0]  # not through a wall
            deep = depth(np.concatenate((shapes[name] @ yaw(psi).T + at, line)), things)
            if best is None or deep < best[0]:
                best = deep, name, psi, at
            if deep < -0.05:
                break
        return best[1:]

    # ---- between the moments ----
    def string(self):
        """smooth curves through all moments that rest nowhere on the way, but stay where two moments are the same"""
        M = self.moments
        # knees and elbows go round with the whole leg or arm; a side to point to would jump when it is passed on the way
        turns = np.stack([quats(np.concatenate((m.turns, m.frames(self.rig)))) for m in M])
        for k in range(1, len(turns)):
            turns[k] = np.where((turns[k] * turns[k - 1]).sum(-1, keepdims=True) < 0, -turns[k], turns[k])
        # the ends are doubled, so that it begins and ends without a jolt
        t = np.r_[self.times[0] - 0.2, self.times, self.times[-1] + 0.2]
        line = lambda a: PchipInterpolator(t, np.concatenate((a[:1], a, a[-1:])))
        put = lambda name: line(np.stack([getattr(m, name) for m in M]))
        self.turning, self.rest = line(turns), {k: put(k) for k in ("places", "toes", "twist", "shrug")}
        self.hops = []  # a foot or a hand that is put somewhere else goes there through the air
        for a, b, t0, t1 in zip(M, M[1:], self.times, self.times[1:]):
            for k in range(1, 5):
                far = length(level(b.places[k] - a.places[k]))
                if far > 0.05:
                    high = min(0.07, 0.35 * far)
                    self.hops.append((k, t0, t1, UP * high if k < 3 else UP * high + yaw(self.spot[2])[:, 0] * SIDE[k - 3] * min(0.17, 0.3 * far)))  # hands go round the knees

    def at(self, t, raw=False):
        """the pose after t seconds. raw: as a moment"""
        t = min(max(t, 0.0), self.long)
        turns = matrices(self.turning(t))
        m = Moment(turns[:9], poles=-turns[9:, :, 2], **{k: c(t) for k, c in self.rest.items()})
        for k, t0, t1, high in self.hops:
            if t0 < t < t1:
                m.places[k] += high * np.sin(np.pi * (t - t0) / (t1 - t0)) ** 2
        u = t / self.long * (LOOKS - 1)
        lift = [np.interp(u, np.arange(LOOKS), self.lift[:, k]) for k in range(9)]
        m.places[:, 1] += lift[:5]
        for k in range(4):
            if abs(a := np.interp(u, np.arange(LOOKS), self.swing[:, k])) > 1e-4:
                m.poles[k] = rot(self.from_up(m, k)[0] * a) @ m.poles[k]
        if raw:
            return m
        R, h = m.pose(self.rig)
        u = 1 - ease(min(1.0, t / 0.9))
        if self.fingers and u > 0:
            for j, v in zip(self.fingers, self.curl):
                R[j] = R[self.rig.up[j]] @ rot(v * u)
        return R, h

    def from_up(self, m, k):
        """how far a knee or an elbow is from pointing up, as a turn round the line from hip to ankle; None if that line is upright itself"""
        S = m.places[0] + m.turns[2 * (k > 1)] @ (self.rig.rest[JOINTS[k][0]] - self.rig.rest[HIPS])
        d = unit(m.places[1 + k] - S)
        e = UP - d * d[1]
        return d, np.arctan2(cross(m.poles[k], e) @ d, m.poles[k] @ e) if length(e) > 0.15 else np.nan

    def clear(self):
        """what is too low is lifted, softly before and after"""
        rig, t = self.rig, np.linspace(0, self.long, LOOKS)
        ways = np.array([[self.from_up(m, k)[1] for k in range(4)] for m in (self.at(s, True) for s in t)])
        for k in range(4):  # without jumps from one half turn to the other
            ok = np.isfinite(ways[:, k])
            ways[ok, k] = np.unwrap(ways[ok, k])
            ways[~ok, k] = 0
        for _ in range(6):
            under = np.zeros((LOOKS, 9))
            for i in range(LOOKS):
                R, h = self.at(t[i])
                y = rig.skin(R, rig.joints(R, h), self.some)[:, 1]
                under[i] = [y[self.group == k].min() for k in range(9)]
            allowed = np.minimum(0.0, under[0]) * np.maximum(0.0, 1 - 2.5 * t[:, None] / self.long)  # as deep as it lies now, less and less
            need = np.clip(allowed - under, 0, MOST)
            if need.max() < 0.002:
                break
            need = np.max([np.roll(need, k, 0) for k in (-1, 0, 1)], axis=0)
            need[[0, -1]] = 0
            wide = np.pad(need, ((2, 2), (0, 0)), "edge")
            need = sum(wide[k : k + LOOKS] * w for k, w in enumerate((0.1, 0.24, 0.32, 0.24, 0.1)))
            need[[0, -1]] = 0
            self.lift = np.minimum(self.lift + need, MOST)
            for k in range(4):  # a knee or an elbow swings up, always round the same way
                way = ways[:, k] - 2 * np.pi * np.round(ways[self.lift[:, 5 + k].argmax(), k] / (2 * np.pi))
                self.swing[:, k] = np.clip(way, -9 * self.lift[:, 5 + k], 9 * self.lift[:, 5 + k])
        self.under = under

    def run(self, dt):
        self.t += dt
        return self.at(self.t)

    @property
    def over(self):
        return self.t >= self.long


def depth(P, boxes):
    """how deep the deepest of these points lies inside one of the boxes; less than 0: how far it is from all of them, at least"""
    worst = -9.0
    for x, y, z, w, h, d, turn in boxes:
        c, k = np.cos(turn), np.sin(turn)
        a, b = P[..., 0] - x, P[..., 2] - z
        inside = np.minimum(np.minimum(w / 2 - abs(c * a - k * b), d / 2 - abs(k * a + c * b)), h / 2 - abs(P[..., 1] - y))
        worst = max(worst, float(inside.max()))
    return worst


