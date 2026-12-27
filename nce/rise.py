"""Getting up from the floor, for any body: no recorded movement, only a few moments that everybody goes through, worked out from the
lengths and the thickness of this body.

From the back: sit up, pull the feet in, lean forward over them into a squat, stand. From the belly: push up onto hands and knees, trunk
up, one foot forward, push off from the front knee, the other foot beside it.

A moment is given by places: hips, ankles and wrists, how trunk, feet and hands are turned, and to which side knees and elbows point.
What lies between two moments is interpolated in these terms, so that a foot or a hand on the floor stays where it is, and the legs and
arms are worked out from that. Bodies lie in many ways, so before it begins several routes are tried roughly, and the best is looked at
closely: whatever would go through the floor is lifted, and a leg or an arm that would go through another part of the body swings aside.

That is thinking, and it is spread over the time that somebody lies there anyway: so many small pieces of it a second, however many
pictures a second there are. Nothing depends on how quick the computer is."""

import numpy as np

from .body import PART
from .limbs import JOINTS, Moment, Way, low
from .living import around
from .many import Many, Skin, dots, eases, joints, rots, square, units
from .motion import matrices, toward
from .rig import ARMS, CHEST, HIPS, LEGS, SIDE, SPINE
from .turns import UP, cross, length, level, quats, rot, unit, vectors, yaw

REST, PIECES = 2.0, 24  # seconds that somebody lies there at least, and so many pieces of thinking in each of them
PATIENCE = 3.2  # seconds after which the best way found so far is taken
LOOKS = 40  # so many moments of the way are checked beforehand
MOST = 0.20  # metres that anything is lifted at most to keep it out of the floor
FLESH = 0.10  # metres between the bones and the things around
NEAR = 2.4  # metres: things farther away than this cannot be in the way
LEFT = np.array([1.0, 0.0, 0.0])
# what is tried for the first bit of the way: after which share of it the places count and no longer the joints, and how far, in radians,
# the legs open and stretch meanwhile
TRIES = ((0.55, 0.0), (0.1, 0.0), (0.55, 0.45), (0.1, 0.45))
LIMBS = [(PART[f"thigh_{s}"], PART[f"shin_{s}"], PART[f"foot_{s}"]) for s in "lr"] + [
    (PART[f"upper_arm_{s}"], PART[f"forearm_{s}"], PART[f"hand_{s}"]) for s in "lr"
]
SHOULDERS = [l[0] for l in LIMBS[2:]]  # they always touch the trunk
ROOTS = [l[0] for l in LEGS] + [a[1] for a in ARMS]  # the joints that a whole limb turns about
ROUNDS = 6  # so often what is in the way is pushed a little farther
AROUND, FAR_AROUND = 0.5, 1.6  # how far outwards an arm swings on its way round the trunk, and if that was not enough
FINE = 0.03  # a route as good as this is taken at once
ROUTES, SAMPLES = 5, 15  # so many ways and directions are tried, at so many moments each
SIDES, AT_ONCE = 24, 32  # directions to get up in; so many places and directions are held against the things around in one piece
WIDE = 0.7  # radians that a leg or an arm swings aside at most


class Fold:
    """The first bit of the way, from however it lies. Legs that lie crossed or on top of each other would go through each other if feet
    and knees took the straight way to their places, and an arm under the body through the trunk that rolls over it; so the joints turn
    there, and only at the end the places count"""

    def __init__(self, rig, a, b, late, wide, around=AROUND):
        """a, b: the pose at the beginning and at the end, each as (moment, turns)"""
        self.rig, self.late, self.wide = rig, late, wide
        on, bones = [k for l in LEGS for k in (HIPS, l[0], l[1])], [k for l in LEGS for k in l[:3]]
        self.ends = [R[on].transpose(0, 2, 1) @ R[bones] for _, R in (a, b)]
        self.bent = [quats(e) for e in self.ends]
        self.hips = []  # how a thigh swings from one to the other by the shortest way, and how it turns about itself meanwhile
        for s, (l, _, _, _) in enumerate(LEGS):
            A, B = (e[3 * s] @ rig.axes[l] for e in self.ends)
            self.hips.append(self.swing(A, B))
        self.arms = []  # the same for whole arms, from shoulder to wrist, as the chest sees them, and how long they are
        for s in (0, 1):
            (A, long), (B, long2) = (self.arm(m, s) for m, _ in (a, b))
            swing, turn = self.swing(A, B)
            self.arms.append((A, swing, turn, long, long2 - long, SIDE[s] * around * min(1.0, length(swing))))
        self.off, self.round = np.zeros((2, 3)), np.zeros(2)
        places, poles, _ = (x[0] for x in self.at(Many.of([a[0]]), np.zeros(1)))
        for s, l in enumerate(LEGS):  # at the beginning it must be exactly as it lies
            n = unit(a[0].places[1 + s] - a[0].places[0] - a[0].turns[0] @ (rig.rest[l[0]] - rig.rest[HIPS]))
            self.round[s] = np.arctan2(cross(poles[s], a[0].poles[s]) @ n, poles[s] @ a[0].poles[s])
        self.off = a[0].places[1:3] - places

    @staticmethod
    def swing(A, B):
        """from one set of axes to another: the first axis by the shortest way, and how far the rest turns about it"""
        n = cross(A[:, 0], B[:, 0])
        swing = unit(n, A[:, 1]) * np.arctan2(length(n), A[:, 0] @ B[:, 0])
        C = rot(swing) @ A
        return swing, np.arctan2(cross(C[:, 1], B[:, 1]) @ B[:, 0], C[:, 1] @ B[:, 1])

    def at(self, m, u):
        """-> where the ankles are, to which side the knees point, how the feet are turned"""
        r, O = self.rig.rest, m.turns[:, 0]
        bent, open_ = matrices(toward(*self.bent, u[:, None, None])), 4 * u * (1 - u)
        places, poles, turns = np.empty((len(u), 2, 3)), np.empty((len(u), 2, 3)), np.empty((len(u), 2, 3, 3))
        for s, (a, b, c, _) in enumerate(LEGS):
            swing, turn = self.hips[s]
            A = rots(swing * u[:, None]) @ self.ends[0][3 * s]
            A = rots(open_[:, None] * [0.0, 0.0, SIDE[s] * self.wide]) @ rots(A @ self.rig.axes[a][:, 0] * (turn * u)[:, None]) @ A
            A = O @ A
            B = A @ rots(vectors(bent[:, 3 * s + 1]) * (1 - min(0.8, 1.6 * self.wide) * open_)[:, None])
            H = m.places[:, 0] + O @ (r[a] - r[HIPS])
            places[:, s], turns[:, s] = H + A @ (r[b] - r[a]) + B @ (r[c] - r[b]), B @ bent[:, 3 * s + 2]
            n = units(places[:, s] - H)
            side = units(square(A @ self.rig.axes[a][:, 1], n))  # not from where the knee is: a stretched one points nowhere
            poles[:, s] = turned(n * (self.round[s] * (1 - u))[:, None], side)
        return places, poles, turns

    def shoulder(self, m, s):
        r, on = self.rig.rest, (HIPS, SPINE, CHEST, ARMS[s][1])
        return m.places[..., 0, :] + sum(m.turns[..., k, :, :] @ (r[b] - r[a]) for k, (a, b) in enumerate(zip(on, on[1:])))

    def arm(self, m, s):
        """an arm as the chest sees it: how it is turned as a whole, from shoulder to wrist and across, and how long it is"""
        d = m.places[3 + s] - self.shoulder(m, s)
        a = unit(d)
        n = unit(cross(a, m.poles[2 + s]))
        return m.turns[2].T @ np.stack((a, n, cross(a, n)), 1), length(d)

    def reach(self, m, s, u):
        """-> where the wrist is and to which side the elbow points, when the arm swings round its shoulder, a little outwards on the way"""
        A, swing, turn, long, more, wide = self.arms[s]
        D = rots(swing * u[:, None]) @ A
        D = rots(D[:, :, 0] * (turn * u)[:, None]) @ D
        out = D[:, :, 0] + (wide * 4 * u * (1 - u))[:, None] * LEFT
        n = square(D[:, :, 0], out)
        D = m.turns[:, 2] @ rots(units(n, D[:, :, 1]) * np.arctan2(np.sqrt(dots(n, n)), dots(D[:, :, 0], out))[:, None]) @ D
        return self.shoulder(m, s) + D[:, :, 0] * (long + more * u)[:, None], -D[:, :, 2]

    def bend(self, m, u):
        """changes moments that are `u` of this bit from its beginning"""
        w, v = 1 - eases((u - self.late) / (1 - self.late)), eases(u)
        places, poles, turns = self.at(m, v)
        for s in (0, 1):
            between = np.interp(u, self.when, self.apart[s]) * (1 - w)
            m.poles[:, s] = turned(self.along(m, s, places) * between[:, None], poles[:, s])
        m.places[:, 1:3] += w[:, None, None] * (places + self.off * (1 - v)[:, None, None] - m.places[:, 1:3])
        m.turns[:, 5:7] = turns  # both ways end alike; between them a foot could turn over
        for s in (0, 1):
            wrist, m.poles[:, 2 + s] = self.reach(m, s, v)
            m.places[:, 3 + s] += w[:, None] * (wrist - m.places[:, 3 + s])

    def along(self, m, s, places):
        """from the hip to the ankle"""
        r = self.rig.rest
        return units(places[:, s] - m.places[:, 0] - m.turns[:, 0] @ (r[LEGS[s][0]] - r[HIPS]))

    def look_ahead(self, way, long):
        """how far the knees of the two ways point apart, followed back from the end, where they are one: so a knee never turns the long way"""
        self.when, self.apart = np.linspace(self.late, 1, 20), np.zeros((2, 20))
        m = Many(**vars(way.moment(self.when * long)))
        places, poles, _ = self.at(m, eases(self.when))
        for s in (0, 1):
            n = self.along(m, s, places)
            p = m.poles[:, s] - n * dots(m.poles[:, s], n)[:, None]
            self.apart[s] = np.arctan2(dots(square(poles[:, s], p), n), dots(poles[:, s], p))
        self.apart = np.unwrap(self.apart[:, ::-1], axis=1)[:, ::-1]


class Limbs:
    """what goes through what on a way? pieces: the round pieces that the body consists of: (part, bone, end, end, thick)"""

    def __init__(self, pieces):
        part, self.bone, self.a, self.b, self.thick = (np.array(v) for v in zip(*pieces))
        limb = np.array([next((k for k, l in enumerate(LIMBS) if p in l), 4) for p in part])  # 0, 1 the legs, 2, 3 the arms, 4 the trunk
        pairs = []
        for i, a in enumerate(limb):
            for j, b in enumerate(limb):
                if a == 0 and b == 1 or a in (2, 3) and (b < a or b == 4) and not (b == 4 and part[i] in SHOULDERS and part[j] < 3):
                    pairs.append((i, j))  # the first one of the two is moved out of the other
        self.i, self.j = np.array(pairs).T
        self.limb = np.stack((limb[self.i], limb[self.j]), 1)
        self.legs = self.limb[:, 0] == 0
        # an upper arm that leans on a leg may press into it a little: turned away about the near shoulder, the hand would fly up
        self.soft = 0.03 * (np.isin(part[self.i], SHOULDERS) & (self.limb[:, 1] < 2))
        self.both = self.thick[self.i] + self.thick[self.j]

    def look(self, R, P):
        """R, P: turns and joints, one moment after the other. -> of every moment and every pair: how deep one is in the other, the way out for
        the first, and the two places. A limb that came out on the other side is still in: it went through"""
        T = R[:, self.bone]
        a = P[:, self.bone] + np.einsum("tkab,kb->tka", T, self.a)
        b = np.einsum("tkab,kb->tka", T, self.b - self.a)
        p, d, q, e = a[:, self.i], b[:, self.i], a[:, self.j], b[:, self.j]
        r, dd, de, ee = p - q, dots(d, d), dots(d, e), dots(e, e)
        f, g = dots(d, r), dots(e, r)
        s = np.clip((de * g - ee * f) / np.maximum(dd * ee - de * de, 1e-6), 0, 1)
        t = np.clip((de * s + g) / ee, 0, 1)
        s = np.clip((de * t - f) / dd, 0, 1)
        x, y = p + s[..., None] * d, q + t[..., None] * e
        gap = x - y
        far = np.sqrt(dots(gap, gap))
        way = gap / np.maximum(far, 1e-6)[..., None]
        # did they pass each other between one look and the next?
        step = gap[1:] - gap[:-1]
        u = np.clip(-dots(gap[:-1], step) / np.maximum(dots(step, step), 1e-9), 0, 1)
        near = gap[:-1] + u[..., None] * step
        passed = (dots(near, near) < (0.6 * self.both) ** 2) & (dots(gap[1:], gap[:-1]) < 0)
        wrong, now = np.zeros(far.shape, bool), np.zeros(len(self.i), bool)
        for k in range(1, len(far) if passed.any() else 0):
            wrong[k] = now ^ passed[k - 1]
            now = wrong[k] & (far[k] <= self.both)  # farther out it stays where it is: from now on that is its side
        return np.where(wrong, self.both + np.minimum(far, self.both), self.both - far), np.where(wrong[..., None], -way, way), x, y

    def apart(self, P, deep, way, x, y):
        """how the four limbs have to turn about hip and shoulder to get out of whatever each of them is deepest in"""
        out, every = np.zeros((len(P), 4, 3)), np.arange(len(P))
        for k in range(4):
            # a leg minds only the other leg: arms get out of the way of legs, not the other way round
            own = np.flatnonzero((self.limb == k).any(1) & (self.legs if k < 2 else ~self.legs))
            n = own[deep[:, own].argmax(1)]
            far, first = deep[every, n], self.limb[n, 0] == k
            arm = np.where(first[:, None], x[every, n], y[every, n]) - P[:, ROOTS[k]]
            share = np.where(np.isin(self.limb[n].sum(1), (1, 5)), 0.55, 1.0) * np.where(first, 1, -1)
            out[:, k] = square(arm, way[every, n]) * (share * np.minimum(far, 0.12) * (far >= 0.004) / np.maximum(dots(arm, arm), 0.06))[:, None]
        return out


class Routes:
    """what is the same however somebody lies, worked out once for every character: the moments of the ways up"""

    def __init__(self, rig, pieces):
        """pieces: the round ones that the body consists of, see Limbs"""
        self.rig, self.limbs = rig, Limbs(pieces)
        # points of the skin that are watched, and what is changed when they are too low: 0 the hips, 1 to 4 where a foot or a hand is,
        # 5 to 8 to which side a knee or an elbow points
        some = np.arange(len(rig.v))[:: max(1, len(rig.v) // 1600)]
        main, x = rig.main[some], rig.v[some]
        group = np.zeros(len(x), int)
        for k, (a, b, c) in enumerate([l[:3] for l in LEGS] + [a[1:] for a in ARMS]):
            half = lambda i, j: (x - rig.rest[i]) @ (rig.rest[j] - rig.rest[i]) > 0.5 * length(rig.rest[j] - rig.rest[i]) ** 2
            group[(main == a) & half(a, b) | (main == b) & ~half(b, c)] = 5 + k
            group[(main == b) & half(b, c) | np.isin(main, rig.kids(c))] = 1 + k
        order = np.argsort(group, kind="stable")
        self.some, self.starts = some[order], np.searchsorted(group[order], np.arange(9))
        self.skin = Skin(rig, self.some)
        self.fingers = [j for a in ARMS for j in rig.kids(a[3])[1:]]  # they are straight in all moments
        self.all = {}
        for name, made in (("back", self.from_back()), ("belly left", self.from_belly(0)), ("belly right", self.from_belly(1))):
            times, moments = made
            R, h = Many.of(moments).pose(rig)
            P = joints(rig, R, h)[:, : LEGS[1][3] + 1]
            turned = np.stack([np.concatenate((m.turns, m.frames(rig))) for m in moments])
            self.all[name] = times, moments, turned, R[0], P

    def lowest(self, R, P):
        """how low the skin comes in every moment, for each of the things that can be changed"""
        return np.minimum.reduceat(self.skin.heights(R, P), self.starts, 1)

    # ---- the moments, looking ahead, the hips above the middle ----
    def hands_down(self, s, out, ahead, fingers):
        """a hand flat on the floor, seen from the hips -> its turn and place"""
        point = unit(np.array([SIDE[s] * fingers[0], 0.0, fingers[1]]))
        H = np.stack((point * SIDE[s], UP, np.cross(point * SIDE[s], UP)), 1)
        return H, np.array([SIDE[s] * out, low(self.rig, self.rig.kids(ARMS[s][3]), H), ahead])

    def moment(self, hips, trunk, feet, hands, seat=False):
        """hips: height and how far ahead; trunk: how far hips, spine, chest, neck and head are bent ahead; feet: (out, ahead, height or
        None: on the floor, bent down, toes bent up, pole, how far turned out); hands: (turn, place, pole)"""
        rig = self.rig
        turns, places, poles, toes = [rot(LEFT * a) for a in trunk], [np.array([0.0, hips[0], hips[1]])], [], []
        for s, (out, ahead, high, down, toe, pole, *aside) in enumerate(feet):
            F = rot(np.array([0.0, SIDE[s] * (aside[0] if aside else 0.12), 0.0])) @ rot(LEFT * down) @ rig.stand[LEGS[s][2]]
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
                R, h = Many.of([m]).pose(rig)
                m.places[0][1] -= self.lowest(R, joints(rig, R, h))[0, 0]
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
        knees = (0.25, 1.0, 0.2)
        sit = self.moment((0.1, 0.0), (-0.30, -0.12, 0.05, 0.15, 0.20), [(wide + 0.02, 0.62 * L, None, 0.0, 0.0, knees)] * 2, behind, True)
        knee = float(np.mean([rig.J[l[1]][1] for l in LEGS]))  # the arms go over the knees, however high those are
        ahead = [(*free(0, 0.20, knee, 0.54), (1, 0, -0.3)), (*free(1, 0.23, knee - 0.07, 0.48), (1, 0, -0.3))]
        reach = [(*free(s, 0.19, knee + 0.04, 0.40 * L + 0.36), (1, -0.2, -0.2)) for s in (0, 1)]
        near = [(wide + 0.03, 0.40 * L, None, 0.0, 0.0, (0.2, 1.0, 0.2))] * 2
        gather = self.moment((0.1, 0.0), (0.25, 0.45, 0.62, 0.35, 0.10), near, ahead, True)
        apart = [(wide + 0.03, 0.40 * L, None, 0.0, 0.0, (0.7, 0.6, 1.0), 0.28)] * 2  # the shoulders come up between the knees
        squat = self.moment((0.42 * L, 0.40 * L - 0.18), (0.66, 0.78, 0.74, 0.42, 0.10), apart, reach)
        half = [(*free(s, 0.21, 0.72 * L, 0.40 * L + 0.24), (1, -0.2, -0.6)) for s in (0, 1)]
        feet = [(wide + 0.03, 0.40 * L, None, 0.0, 0.0, (0.5, 0.6, 1.0), 0.28)] * 2
        rising = self.moment((0.74 * L + 0.05, 0.40 * L - 0.12), (0.52, 0.58, 0.52, 0.30, 0.12), feet, half)
        return (1.5, 0.75, 0.75, 0.55, 0.85), [sit, gather, squat, rising, self.standing(0.40 * L)]

    def from_belly(self, s):
        """s: the leg that goes first"""
        rig = self.rig
        L, thigh, shin, wide = float(rig.leg.mean()), float(rig.thigh.mean()), float(rig.shin.mean()), abs(rig.J[LEGS[0][2]][0])
        high = low(rig, [LEGS[0][1]], rot(LEFT * 1.4)) + thigh * 0.995
        both = lambda a, b: [a, b] if s == 0 else [b, a]
        hang = lambda k, *at: (
            rot(np.array([-0.35, 0.0, 0.0])) @ rot(np.array([0.0, 0.0, -SIDE[k] * 1.3])),
            np.array([SIDE[k] * at[0], at[1], at[2]]),
        )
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
        m.places[3 + s] = k - unit(k - hip) * 0.09 + [0.02 * SIDE[s], 0.13, -0.03]
        m.poles[2 + s] = np.array([SIDE[s], 0.0, -0.6])

    def standing(self, ahead):
        """as the character always stands"""
        m = Moment.of(self.rig, self.rig.stand, self.rig.base)
        m.places += [0.0, 0.0, ahead - 0.5 * (m.places[1][2] + m.places[2][2])]
        return m


class Up:
    """the way from lying to standing"""

    def __init__(self, routes, R, hips, things=()):
        """R, hips: how the body lies now. things: rows of x, y, z, width, height, depth, angle that are in the way"""
        self.routes, self.rig, self.t, self.lain, self.done = routes, routes.rig, 0.0, 0.0, 0
        self.lies, self.first = (R, hips), Moment.of(self.rig, R, hips)
        self.lying = np.concatenate((self.first.turns, self.first.frames(self.rig)))
        fingers = routes.fingers  # how they lie now fades
        self.curl = vectors(R[self.rig.up[fingers]].transpose(0, 2, 1) @ R[fingers]) if fingers else None
        self.long, self.ready, self.work = np.inf, False, self.plan(np.array(around(things, hips, NEAR, len(things))))

    def plan(self, things):
        """tries some routes roughly, then makes the best one clean, and the next ones too if that did not go well. Pauses again and again"""
        options, tried = (yield from self.choose(things)), []
        for option in options:
            for how in TRIES:
                if tried and (min(tried)[0] < FINE or self.late):
                    break
                self.lay(option, how)
                yield
                tried.append((self.rough() + 0.002 * (option[0] - options[0][0]), len(tried), option, how))
                yield
        best = None
        ways = [(option, how) for _, _, option, how in sorted(tried)[:2]]
        for option, how in (ways[0], (ways[0][0], (*ways[0][1], FAR_AROUND)), *((o, (*h, FAR_AROUND)) for o, h in ways[1:])):
            self.lay(option, how)
            yield
            yield from self.clear()
            if best is None or self.bad < best[0]:
                best = self.bad, option, how, self.lift, self.spread, self.swing
            if best[0] < FINE or self.late:
                break
        if best[1] is not option or best[2] != how:
            yield
            self.lay(*best[1:3])
        self.bad, self.lift, self.spread, self.swing = best[0], *best[3:]

    @property
    def late(self):
        return self.lain > PATIENCE

    def think(self, pieces=10**6):
        """so many more pieces of thinking about the way, each of a few milliseconds"""
        for _ in range(pieces):
            if self.ready or next(self.work, "done") == "done":
                self.ready = True
                break

    def lay(self, option, how):
        """one route: its moments in the room and what lies between them"""
        _, self.name, psi, at = option
        times, moments, turned, R, _ = self.routes.all[self.name]
        Y = yaw(psi)
        self.times = np.r_[0.0, np.cumsum(times)]
        self.long = float(self.times[-1])
        M = self.moments = [self.first] + [Moment(Y @ m.turns, m.places @ Y.T + at, m.poles @ Y.T, m.toes, m.twist, m.shrug) for m in moments]
        x = M[-1].places[0] - Y @ self.rig.J[HIPS]
        self.spot = float(x[0]), float(x[2]), float(psi)
        self.lift, self.swing, self.spread = np.zeros((LOOKS, 9)), np.zeros((LOOKS, 4)), np.zeros((LOOKS, 4, 3))
        self.way = Way(self.rig, self.times, M, turns=(self.lying[None], (Y @ turned)))
        self.fold = Fold(self.rig, (M[0], self.lies[0]), (M[1], Y @ R), *how)
        self.fold.look_ahead(self.way, self.times[1])
        self.hops = []  # a foot or a hand that is put somewhere else goes there through the air
        for a, b, t0, t1 in zip(M, M[1:], self.times, self.times[1:]):
            for k in range(1, 5):
                far = length(level(b.places[k] - a.places[k]))
                if far > 0.05:
                    aside = Y[:, 0] * SIDE[k - 3] * min(0.17, 0.3 * far) if k > 2 else 0.0  # hands go round the knees
                    self.hops.append((k, t0, t1, UP * min(0.07, 0.35 * far) + aside))

    def rough(self):
        """how bad the first bit of a route is: legs in each other, joints in the floor, and haste"""
        t, limbs = np.linspace(0, 1.15 * self.times[1], SAMPLES), self.routes.limbs
        R, h = self.changed(self.plain(t), t).pose(self.rig)
        P = joints(self.rig, R, h)
        deep = np.maximum(0.0, limbs.look(R, P)[0] - limbs.soft)
        legs, arms = deep[:, limbs.legs].max(1), deep[:, ~limbs.legs].max(1)
        y = P[:, [j for l in LEGS for j in l[1:]] + [j for a in ARMS for j in a[2:]], 1]
        under = np.maximum(0.0, (np.minimum(y[0], 0.03) - y).max(1))  # as low as they lie now they may be
        fast = np.r_[0.0, np.sqrt((np.diff(P, axis=0) ** 2).sum(-1)).max(1) / (t[1] - t[0])]
        legs[0] = 0.0
        return float((legs + arms - arms[0] + 0.3 * under + np.maximum(0.0, under - 0.12) + 0.04 * np.maximum(0.0, fast - 2.0)).max())

    def choose(self, things):
        """some ways, directions and places to begin with: as little turning as possible, and nothing that stands around in the way"""
        R, hips = self.lies
        P = self.rig.joints(R, hips)[: LEGS[1][3] + 1]
        first = "belly left" if R[CHEST][1, 0] > 0 else "belly right"  # the leg that lies higher goes first
        ways, Y = np.arange(SIDES) * 2 * np.pi / SIDES, np.stack([yaw(2 * np.pi * k / SIDES) for k in range(SIDES)])
        near = [(0.0, 0.0)] + [(d * np.sin(a), d * np.cos(a)) for d in (0.2, 0.4, 0.7, 1.0) for a in np.arange(8) * np.pi / 4] * bool(len(things))
        options, bones, weigh = [], [HIPS, CHEST, LEGS[0][0], LEGS[1][0]], np.array([1.0, 1.0, 0.4, 0.4])
        for name in ("back", first):
            turn = vectors((Y[:, None] @ self.routes.all[name][3][bones] @ R[bones].transpose(0, 2, 1)).reshape(-1, 3, 3)).reshape(SIDES, 4, 3)
            for k, cost in enumerate(dots(turn, turn) @ weigh):
                options += [(float(cost + 12 * np.hypot(a, b)), name, float(ways[k]), np.array([hips[0] + a, 0.0, hips[2] + b])) for a, b in near]
        options.sort(key=lambda o: o[0])
        if not len(things):
            return [*options[: ROUTES - 1], next(o for o in options if o[1] != options[0][1])]
        best, free, share = (np.inf, None), [], np.linspace(0, 1, 8)[:, None]
        for k in range(0, len(options), AT_ONCE):
            yield
            some, points = options[k : k + AT_ONCE], []
            for _, name, psi, at in some:
                way = self.routes.all[name][4] @ yaw(psi).T + at
                line = (P[HIPS] * (1 - share) + at * share) * [1, 0, 1] + [0, 0.3, 0]  # not through a wall
                points.append(np.concatenate((*way, 0.5 * (P + way[0]), line)))  # and on the way from lying to the first moment
            size = max(len(p) for p in points)
            deep = depth(np.stack([np.concatenate((p, p[: size - len(p)])) for p in points]), things)
            best = min(best, (deep.min(), k + deep.argmin()))
            free += [o for o, d in zip(some, deep) if d < -FLESH]
            if len(free) >= ROUTES or self.late:
                break
        return free[:ROUTES] or [options[best[1]]]

    # ---- between the moments ----
    def plain(self, t):
        """the moments after t seconds as the route has them, before anything is moved out of the way"""
        m = Many(**vars(self.way.moment(t)))
        early = t < self.times[1]
        if early.any():
            bit = Many(**{k: v[early] for k, v in vars(m).items()})
            self.fold.bend(bit, t[early] / self.times[1])
            for k, v in vars(bit).items():
                getattr(m, k)[early] = v
        for k, t0, t1, high in self.hops:
            m.places[:, k] += (np.sin(np.pi * np.clip((t - t0) / (t1 - t0), 0, 1)) ** 2)[:, None] * high
        return m

    def changed(self, m, t):
        """the same with everything lifted, turned aside and swung as `clear` has found"""
        u = np.clip(t / self.long, 0, 1) * (LOOKS - 1)
        i = np.minimum(u.astype(int), LOOKS - 2)
        lift, spread, swing = (a[i] + (u - i).reshape(-1, *[1] * (a.ndim - 1)) * (a[i + 1] - a[i]) for a in (self.lift, self.spread, self.swing))
        places, poles, turns = m.places.copy(), m.poles, m.turns.copy()
        places[:, :, 1] += lift[:, :5]
        if spread.any():  # the whole limb about its hip or shoulder
            A, S = rots(spread), self.roots(places, turns)
            places[:, 1:] = S + turn(A, places[:, 1:] - S)
            poles, turns[:, 5:] = turn(A, poles), A @ turns[:, 5:]
        m = Many(turns, places, poles, m.toes, m.twist, m.shrug)
        if swing.any():
            m.poles = turned(self.from_up(m)[0] * swing[..., None], poles)
        return m

    def roots(self, places, turns):
        """where the limbs begin"""
        r = self.rig.rest
        return places[:, :1] + np.stack([turns[:, 2 * (k > 1)] @ (r[l] - r[HIPS]) for k, l in enumerate(ROOTS)], 1)

    def from_up(self, m):
        """the line from hip to ankle, or shoulder to wrist; how far the knee or elbow is from pointing up, as a turn round that line; and
        how much that means: nothing if the line is upright itself"""
        r = self.rig.rest
        S = m.places[:, :1] + np.stack([m.turns[:, 2 * (k > 1)] @ (r[JOINTS[k][0]] - r[HIPS]) for k in range(4)], 1)
        d = units(m.places[:, 1:] - S)
        e = UP - d * d[..., 1:2]
        flat = np.clip((np.sqrt(dots(e, e)) - 0.15) / 0.35, 0, 1)
        return d, np.where(flat > 0, np.arctan2(dots(square(m.poles, e), d), dots(m.poles, e)), np.nan), flat

    def pose(self, m, t):
        """-> turns and hips"""
        R, h = m.pose(self.rig)
        u, fingers = 1 - eases(t / 0.9), self.routes.fingers
        if fingers and u.any():
            curl = rots(self.curl * u[:, None, None])
            for k, j in enumerate(fingers):
                R[:, j] = R[:, self.rig.up[j]] @ curl[:, k]
        return R, h

    def at(self, t):
        """the pose after t seconds"""
        t = np.array([min(max(t, 0.0), self.long)])
        R, h = self.pose(self.changed(self.plain(t), t), t)
        return R[0], h[0]

    def clear(self):
        """what is too low is lifted, softly before and after. Pauses after every look at the whole way"""
        t, limbs = np.linspace(0, self.long, LOOKS), self.routes.limbs
        plain = self.plain(t)
        _, ways, flat = self.from_up(plain)
        for k in range(4):  # without jumps from one half turn to the other
            ok = np.isfinite(ways[:, k])
            ways[:, k] = np.interp(t, t[ok], np.unwrap(ways[ok, k])) if ok.any() else 0
        fades = np.maximum(0.0, 1 - 2.5 * t / self.long)[:, None]  # what is too deep as it lies now may be so for a while, less and less
        best, since = None, 0
        for _ in range(ROUNDS):
            yield
            R, h = self.pose(self.changed(plain, t), t)
            P = joints(self.rig, R, h)
            under = self.routes.lowest(R, P)
            deep, *where = limbs.look(R, P)
            deep = deep - np.maximum(0.0, deep[0]) * fades - limbs.soft
            deep[np.ix_(t >= self.times[1], limbs.legs)] = 0  # the moments themselves keep the legs apart
            need = np.clip(np.minimum(0.0, under[0]) * fades - under, 0, MOST)
            bad = float(need.max() + max(0.0, deep.max() - 0.005))
            if best is None or bad < best[0]:
                best, since = (bad, self.lift, self.spread, self.swing.copy()), 0
            since += 1
            if bad < 0.008 or since > 2:
                break
            self.spread = np.clip(self.spread + softly(limbs.apart(P, deep, *where)), -WIDE, WIDE)
            need = np.max([np.roll(need, k, 0) for k in (-1, 0, 1)], axis=0)
            self.lift = np.minimum(self.lift + softly(need), MOST)
            for k in range(4):  # a knee or an elbow swings up, always round the same way
                way = ways[:, k] - 2 * np.pi * np.round(ways[self.lift[:, 5 + k].argmax(), k] / (2 * np.pi))
                self.swing[:, k] = flat[:, k] * np.clip(way, -9 * self.lift[:, 5 + k], 9 * self.lift[:, 5 + k])
        self.bad, self.lift, self.spread, self.swing = best  # pushing something out of one place can push it into another

    def run(self, dt):
        """goes on by dt seconds. -> the pose; as it lies, until it has rested and found a way"""
        self.lain += dt
        if not self.ready or self.lain < REST:
            pieces = int(self.lain * PIECES) - self.done
            self.done += pieces
            self.think(pieces)
            return self.lies
        self.t += dt
        return self.at(self.t)

    @property
    def over(self):
        return self.t >= self.long


def turn(A, v):
    """many turns of many directions"""
    return (A @ v[..., None])[..., 0]


def turned(by, v):
    """many directions, each turned by a rotation vector"""
    return turn(rots(by), v)


def softly(a):
    """what is needed at some moments comes and goes gently before and after; nothing at the beginning and at the end"""
    a[[0, -1]] = 0
    wide = np.pad(a, ((2, 2), *((0, 0),) * (a.ndim - 1)), "edge")
    a = sum(wide[k : k + LOOKS] * w for k, w in enumerate((0.1, 0.24, 0.32, 0.24, 0.1)))
    a[[0, -1]] = 0
    return a


def depth(P, boxes):
    """how deep the deepest of some points lies inside one of the boxes; less than 0: how far it is from all of them, at least. P: points x 3,
    or many such sets at once"""
    if not len(boxes):
        return np.full(np.shape(P)[:-2], -9.0)
    x, y, z, w, h, d, turn = np.asarray(boxes, float).T[:7, :, None]
    c, s, a, b = np.cos(turn), np.sin(turn), P[..., None, :, 0] - x, P[..., None, :, 2] - z
    aside = np.minimum(w / 2 - abs(c * a - s * b), d / 2 - abs(s * a + c * b))
    return np.minimum(aside, h / 2 - abs(P[..., None, :, 1] - y)).max((-1, -2))
