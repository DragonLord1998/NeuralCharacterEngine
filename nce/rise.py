"""Getting up from the floor, for any body: no recorded movement, only a few moments that everybody goes through, worked out from the
lengths and the thickness of this body.

From the back: sit up, pull the feet in, lean forward over them into a squat, stand. From the belly: push up onto hands and knees, trunk
up, one foot forward, push off from the front knee, the other foot beside it.

A moment is given by places: hips, ankles and wrists, how trunk, feet and hands are turned, and to which side knees and elbows point.
What lies between two moments is interpolated in these terms, so that a foot or a hand on the floor stays where it is, and the legs and
arms are worked out from that. Bodies lie in many ways, so before it begins several routes are tried roughly, and the best is looked at
closely. The body is tilted so that it rests on whatever of it is lowest, as a round thing rolls: nobody floats. Both arms look for a way
out (reach.py), whatever would go through the floor is lifted, and a leg or an arm that would go through another part swings aside.

That is thinking, and it is spread over the time that somebody lies there anyway: so many small pieces of it a second, however many
pictures a second there are. Nothing depends on how quick the computer is."""

import numpy as np

from .body import BONES, PART
from .limbs import JOINTS, Moment, Way, low
from .living import around, walls_solid
from .many import Many, Skin, dots, eases, joints, rots, square, units
from .motion import matrices, toward
from .reach import CLOSE, Arms, pose, smooth
from .rig import ARMS, CHEST, HEAD, HIPS, LEGS, SIDE, SPINE
from .turns import UP, cross, length, level, quats, rot, unit, vectors, yaw

REST, THOUGHT = 1.5, 100  # seconds that somebody lies there at least, and milliseconds of thinking in each of them
HARDER = 1.5  # times as many as soon as a way has gone wrong, until there is a good one
HURRY = 4.0  # times as many if it is time to get up and there is no way at all yet: between many things the first one takes long
PATIENCE, LONGER, BAD = 2.6, 4.0, 0.05  # seconds after which the best way found so far is taken, and if it is as bad as that
LONGEST, WORST = 4.3, 4.4  # seconds after which nobody lies there any longer, however long it took to come to rest, and if the way is bad
EARLY, LATER = 26, 22  # so many moments of the first bit of the way, and of the rest, are checked beforehand
LOOKS = EARLY + LATER
MOST = 0.35  # metres that anything is lifted at most to keep it out of the floor
FLESH = 0.10  # metres between the bones and the things around
THICK = np.array([0.06, 0.05, 0.04] * 2 + [0.05, 0.03, 0.02] * 2 + [0.10, 0.10, 0.10])  # around knee, ankle, toes; elbow, wrist, finger tip; trunk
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
ROUNDS = 12  # so often what is in the way is pushed a little farther
WAYS = 6  # so many of them are looked at closely, if the first ones do not go well
UNKNOWN = 0.04  # what one thinks of a way that has not been looked at: it is, if the others are worse
FINE = 0.03  # a route as good as this is taken at once
LAID = "name times long looks near soft edge moments spot lift swing spread slide tilt way fold hops carry net".split()  # what `lay` sets
ROUTES, SAMPLES, KNOTS = 5, 15, 11  # so many ways and directions are tried, at so many moments each; moments for which the arms look for a way
ASIDE, APART = np.cos(0.6), 0.45  # another way to try is turned at least so far from the ones before, or begins so far from them
SIDES, AT_ONCE, LOOKED = 24, 48, 8  # directions to get up in; so many places are held against the things around in one piece, in so many pieces
FLESHY, TILT = 0.006, 0.35  # metres that flesh gives way under more than twice the pressure; radians that the body is tilted at most to rest
SLOPE = 0.15  # metres beside a thing in which somebody who lay on it comes down
LOOSE = 0.05  # metres that a leg which is drawn in may lift the trunk; what is deeper is lifted itself
HASTE = 3.0  # metres a second: nobody who gets up moves a hand or a foot faster
ROUND = 0.13  # metres from the floor to the middle of a body that rolls over
WIDE = 0.7  # radians that a leg or an arm swings aside at most


class Fold:
    """The first bit of the way, from however it lies. Legs that lie crossed or on top of each other would go through each other if feet
    and knees took the straight way to their places, and an arm under the body through the trunk that rolls over it; so the joints turn
    there, and only at the end the places count"""

    def __init__(self, rig, a, b, over, late, wide):
        """a, b: the pose at the beginning and at the end, each as (moment, turns). over: how much it has to roll, 0 to 1"""
        self.rig, self.over, self.late, self.wide = rig, over, late, wide
        on, bones = [k for l in LEGS for k in (HIPS, l[0], l[1])], [k for l in LEGS for k in l[:3]]
        self.ends = [R[on].transpose(0, 2, 1) @ R[bones] for _, R in (a, b)]
        self.bent = [quats(e) for e in self.ends]
        self.hips = []  # how a thigh swings from one to the other by the shortest way, and how it turns about itself meanwhile
        for s, (l, _, _, _) in enumerate(LEGS):
            A, B = (e[3 * s] @ rig.axes[l] for e in self.ends)
            self.hips.append(self.swing(A, B))
        self.arms = [tuple(self.arm(m, s) for m in (a[0], b[0])) for s in (0, 1)]  # as they lie, and as they should come to lie
        self.reached = [smooth(np.stack(ends)) for ends in self.arms]  # the ways of both arms, as the chest sees them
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
        """wrist, which way the elbow points, elbow and finger tips, as the chest sees them from the shoulder"""
        wrist, pole = (m.places[3 + s] - self.shoulder(m, s)) @ m.turns[2], m.poles[2 + s] @ m.turns[2]
        return pose(wrist, pole, self.rig.upper[s], self.rig.fore[s])

    def trunk(self, u):
        """how far the trunk is. Whoever has to roll over first draws knees and arms in, and then rolls as one round piece"""
        return u + self.over * (u * u * u * (3 - 2 * u) - u)

    def limbs(self, u):
        return eases(u / (1 - 0.4 * self.over))

    def bend(self, m, u):
        """changes moments that are `u` of this bit from its beginning"""
        w, v = self.free(u), self.limbs(u)
        places, poles, turns = self.at(m, v)
        for s in (0, 1):
            between = np.interp(u, self.when, self.apart[s]) * (1 - w)
            m.poles[:, s] = turned(self.along(m, s, places) * between[:, None], poles[:, s])
        m.places[:, 1:3] += w[:, None, None] * (places + self.off * (1 - v)[:, None, None] - m.places[:, 1:3])
        m.turns[:, 5:7] = turns  # both ways end alike; between them a foot could turn over

    def free(self, u):
        """how much the joints count, and not the places"""
        return 1 - eases((u - self.late) / (1 - self.late))

    def bend_arms(self, m, u):
        for s, way in enumerate(self.reached):
            x = u * (len(way[0]) - 1)
            i = np.minimum(x.astype(int), len(way[0]) - 2)
            wrist, pole = (turn(m.turns[:, 2], a[i] + (x - i)[:, None] * (a[i + 1] - a[i])) for a in way)
            m.places[:, 3 + s], m.poles[:, 2 + s] = self.shoulder(m, s) + wrist, units(pole)

    def along(self, m, s, places):
        """from the hip to the ankle"""
        r = self.rig.rest
        return units(places[:, s] - m.places[:, 0] - m.turns[:, 0] @ (r[LEGS[s][0]] - r[HIPS]))

    def look_ahead(self, way, long):
        """how far the knees of the two ways point apart, followed back from the end, where they are one: so a knee never turns the long way"""
        self.when, self.apart = np.linspace(self.late, 1, 20), np.zeros((2, 20))
        m = Many(**vars(way.moment(self.trunk(self.when) * long)))
        places, poles, _ = self.at(m, self.limbs(self.when))
        for s in (0, 1):
            n = self.along(m, s, places)
            p = m.poles[:, s] - n * dots(m.poles[:, s], n)[:, None]
            self.apart[s] = np.arctan2(dots(square(poles[:, s], p), n), dots(poles[:, s], p))
        self.apart = np.unwrap(self.apart[:, ::-1], axis=1)[:, ::-1]


class Limbs:
    """what goes through what on a way? pieces: the round pieces that the body consists of: (part, bone, end, end, thick)"""

    def __init__(self, pieces):
        part, self.bone, self.a, self.b, self.thick = (np.array(v) for v in zip(*pieces))
        self.part = part
        self.own = limb = np.array([next((k for k, l in enumerate(LIMBS) if p in l), 4) for p in part])  # 0, 1 the legs, 2, 3 the arms, 4 the trunk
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

    def apart(self, P, deep, way, x, y, walls):
        """how the four limbs have to turn about hip and shoulder to get out of whatever each of them is deepest in. walls: how deep each limb is
        in the things around, where, and the way out"""
        out, every = np.zeros((len(P), 4, 3)), np.arange(len(P))
        for k in range(4):
            # a leg minds only the other leg: arms get out of the way of legs, not the other way round
            own = np.flatnonzero((self.limb == k).any(1) & (self.legs if k < 2 else ~self.legs))
            n = own[deep[:, own].argmax(1)]
            far, first = deep[every, n], self.limb[n, 0] == k
            arm = np.where(first[:, None], x[every, n], y[every, n]) - P[:, ROOTS[k]]
            share = np.where(np.isin(self.limb[n].sum(1), (1, 5)), 0.55, 1.0) * np.where(first, 1, -1)
            aside, wall = way[every, n], walls[0][:, k] > far
            if wall.any():
                far, share = np.where(wall, walls[0][:, k], far), np.where(wall, 1.0, share)
                arm, aside = np.where(wall[:, None], walls[1][:, k] - P[:, ROOTS[k]], arm), np.where(wall[:, None], walls[2][:, k], aside)
            out[:, k] = square(arm, aside) * (share * np.minimum(far, 0.12) * (far >= 0.004) / np.maximum(dots(arm, arm), 0.06))[:, None]
        return out


class Routes:
    """what is the same however somebody lies, worked out once for every character: the moments of the ways up"""

    def __init__(self, body):
        rig = body.rig
        head = rig.v[np.isin(rig.main, rig.kids(HEAD))] - rig.rest[HEAD]
        (left, *low_), (right, *high) = np.percentile(head, (3, 97), axis=0)
        self.head = middle = 0.5 * np.array([left + right, low_[0] + high[0], low_[1] + high[1]])
        self.limbs = Limbs(body.rounds() + [(PART["head"], HEAD, middle - 0.02 * UP, middle + 0.02 * UP, 0.5 * (right - left))])
        self.rig, self.arms, self.careful = rig, Arms(rig, self.limbs), Arms(rig, self.limbs, CLOSE)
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
        self.some, self.group = some[order], group[order]
        self.starts = np.searchsorted(self.group, np.arange(9))
        self.bears = np.flatnonzero(np.isin(self.group, (0, 1, 2, 5, 6)))[::3]  # trunk and legs carry the weight; hands only help
        self.mass, self.middle = body.mass / body.total, np.array([p[1] for p in body.parts])
        self.skin = Skin(rig, self.some)
        tips = [max(rig.kids(a[3]), key=lambda j: length(rig.rest[j] - rig.rest[a[3]])) for a in ARMS]
        self.ends = [(l[1], l[2], l[3]) for l in LEGS] + [(a[2], a[3], t) for a, t in zip(ARMS, tips)]  # what of each limb can get into a wall
        self.fingers = [j for a in ARMS for j in rig.kids(a[3])[1:]]  # they are straight in all moments
        self.all = {}
        for name, made in (("back", self.from_back()), ("belly left", self.from_belly(0)), ("belly right", self.from_belly(1))):
            times, moments, carry = made
            R, h = Many.of(moments).pose(rig)
            P = self.outline(R, joints(rig, R, h))
            turned = np.stack([np.concatenate((m.turns, m.frames(rig))) for m in moments])
            self.all[name] = times, moments, turned, R[0], P, carry

    def outline(self, R, P):
        """places all over the body that need as much room as flesh around the bones: the joints, the middle of the head and of the fingers"""
        out = P[:, [*range(LEGS[1][3] + 1), *(e[1] for e in self.ends[2:])]]
        out[:, HEAD] += turn(R[:, HEAD], self.head)
        for k, (_, wrist, tip) in enumerate(self.ends[2:]):
            far = P[:, tip] - P[:, wrist]
            out[:, k - 2] += far * np.maximum(0.0, 1 - (FLESH - 0.02) / np.sqrt(np.maximum(dots(far, far), 1e-12)))[:, None]
        return out

    def lowest(self, R, P):
        """how low the skin comes in every moment, for each of the things that can be changed"""
        return np.minimum.reduceat(self.skin.heights(R, P), self.starts, 1)

    def above(self, R, P, props, on=1.0):
        """how high the trunk and the legs are above the things that the body lies on. on: how much these still count"""
        x = self.skin.points(R, P, self.bears)
        return np.minimum.reduceat(x[..., 1] - on * ground(x, props), [0, np.searchsorted(self.group[self.bears], 1)], 1).T

    def centre(self, R, P):
        """where the weight is"""
        return np.einsum("k,tka->ta", self.mass, P[:, BONES] + turn(R[:, BONES], self.middle))

    # ---- the moments, looking ahead, the hips above the middle ----
    def hands_down(self, s, out, ahead, fingers):
        """a hand flat on the floor, seen from the hips -> its turn and place"""
        point = unit(np.array([SIDE[s] * fingers[0], 0.0, fingers[1]]))
        H = np.stack((point * SIDE[s], UP, np.cross(point * SIDE[s], UP)), 1)
        return H, np.array([SIDE[s] * out, low(self.rig, self.rig.kids(ARMS[s][3]), H), ahead])

    def moment(self, hips, trunk, feet, hands, rests=()):
        """hips: height and how far ahead; trunk: how far hips, spine, chest, neck and head are bent ahead; feet: (out, ahead, height or
        None: on the floor, bent down, toes bent up, pole, how far turned out); hands: (turn, place, pole); rests: what touches the
        floor when the hips are as high as they should be, as in `lowest`"""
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
        for _ in range(6 * bool(rests)):
            R, h = Many.of([m]).pose(rig)
            m.places[0][1] -= self.lowest(R, joints(rig, R, h))[0, list(rests)].min()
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
        sit = self.moment((0.1, 0.0), (-0.30, -0.12, 0.05, 0.15, 0.20), [(wide + 0.02, 0.62 * L, None, 0.0, 0.0, knees)] * 2, behind, (0,))
        knee = float(np.mean([rig.J[l[1]][1] for l in LEGS]))  # the arms go over the knees, however high those are
        ahead = [(*free(0, 0.20, knee, 0.54), (1, 0, -0.3)), (*free(1, 0.23, knee - 0.07, 0.48), (1, 0, -0.3))]
        reach = [(*free(s, 0.19, knee + 0.04, 0.40 * L + 0.36), (1, -0.2, -0.2)) for s in (0, 1)]
        near = [(wide + 0.03, 0.40 * L, None, 0.0, 0.0, (0.2, 1.0, 0.2))] * 2
        gather = self.moment((0.1, 0.0), (0.25, 0.45, 0.62, 0.35, 0.10), near, ahead, (0,))
        apart = [(wide + 0.03, 0.40 * L, None, 0.0, 0.0, (0.7, 0.6, 1.0), 0.28)] * 2  # the shoulders come up between the knees
        squat = self.moment((0.42 * L, 0.40 * L - 0.18), (0.66, 0.78, 0.74, 0.42, 0.10), apart, reach)
        half = [(*free(s, 0.21, 0.72 * L, 0.40 * L + 0.24), (1, -0.2, -0.6)) for s in (0, 1)]
        feet = [(wide + 0.03, 0.40 * L, None, 0.0, 0.0, (0.5, 0.6, 1.0), 0.28)] * 2
        rising = self.moment((0.74 * L + 0.05, 0.40 * L - 0.12), (0.52, 0.58, 0.52, 0.30, 0.12), feet, half)
        return (1.5, 0.75, 0.75, 0.55, 0.85), [sit, gather, squat, rising, self.standing(0.40 * L)], [(1, [0], 0)]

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
        # folded up on knees and hands
        lean = 0.66  # the thighs lean back
        back = (wide + 0.02, -shin * 0.985, None, 2.75, 0.0, (0.25, -0.5, 1.0))
        arms = [(*self.hands_down(k, 0.30, 0.52 - thigh * np.sin(lean), (0.15, 1.0)), (1.0, 0.1, -0.6)) for k in (0, 1)]
        ball = self.moment((thigh * np.cos(lean) + 0.05, -thigh * np.sin(lean)), (1.55, 1.85, 1.90, 1.35, 0.95), [back, back], arms, (5, 6))
        # the trunk up
        beside = [(*hang(k, 0.25, high + 0.02, 0.10), (0.6, 0.0, -1.0)) for k in (0, 1)]
        tucked = (wide, -shin * 0.97, None, 1.75, 0.70, (0.0, -0.5, 1.0))
        kneel = self.moment((high - 0.03, -0.05), (0.18, 0.22, 0.16, 0.10, 0.05), [tucked, tucked], beside, (5, 6))
        # one foot forward, a hand on that knee
        front = (wide + 0.01, 0.42 * L, None, 0.0, 0.0, (0.15, 0.8, 0.6))
        half = self.moment((high - 0.01, 0.04), (0.20, 0.26, 0.24, 0.16, 0.08), both(front, tucked), beside, (6 - s,))
        self.on_knee(half, s)
        rear = (wide, 0.42 * L - 0.45, None, 0.80, 0.70, (0.0, 0.3, 1.0))
        out = [(*hang(k, 0.29, 0.80 * L, 0.42 * L - 0.12), (0.8, 0.0, -0.8)) for k in (0, 1)]
        push = self.moment((0.76 * L + 0.05, 0.42 * L - 0.18), (0.44, 0.50, 0.46, 0.26, 0.12), both(front, rear), out)
        self.on_knee(push, s)
        return (1.5, 0.95, 0.9, 0.85, 1.0), [ball, kneel, half, push, self.standing(0.42 * L)], [(1, [5, 6], 0), (2, [6 - s], 0), (3, [2 - s], 2 - s)]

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
        own = (self.limbs.limb == [2 + s, s]).all(1)
        for _ in range(4):  # on a strong thigh it lies higher
            R, h = Many.of([m]).pose(rig)
            m.places[3 + s][1] += max(0.0, self.limbs.look(R, joints(rig, R, h))[0][0, own].max() - 0.005)

    def standing(self, ahead):
        """as the character always stands"""
        m = Moment.of(self.rig, self.rig.stand, self.rig.base)
        m.places += [0.0, 0.0, ahead - 0.5 * (m.places[1][2] + m.places[2][2])]
        return m


class Up:
    """the way from lying to standing"""

    def __init__(self, routes, R, hips, things=(), rested=0.0, since=0.0):
        """R, hips: how the body lies now. things: rows of x, y, z, width, height, depth, angle that are in the way.
        rested: seconds for which its trunk has been lying still. since: seconds since it came down"""
        self.routes, self.rig, self.t, self.lain, self.rested, self.since = routes, routes.rig, 0.0, 0.0, rested, since
        self.lies, self.first = (R, hips), Moment.of(self.rig, R, hips)
        self.lying = np.concatenate((self.first.turns, self.first.frames(self.rig)))
        P, fingers = self.rig.joints(R, hips), routes.fingers  # how they lie now fades
        self.curl = vectors(R[self.rig.up[fingers]].transpose(0, 2, 1) @ R[fingers]) if fingers else None
        self.things = np.array(walls_solid(around(things, hips, NEAR, len(things)), P)).reshape(-1, 7)
        x = routes.skin.points(R[None], P[None], routes.bears)[0]
        on = [abs(x[ground(x, b[None]) > 0.9 * (b[1] + b[4] / 2), 1] - b[1] - b[4] / 2) for b in self.things]
        self.props = np.array([b for b, far in zip(self.things, on) if (far < 0.05).any()])  # things that trunk or legs lie on
        low = routes.above(R[None], P[None], self.props) if len(self.props) else routes.lowest(R[None], P[None])
        self.deep = float(low.min())  # so far it lies in the floor
        self.best = np.inf, None, None, None  # how bad it is, the way, what `clear` found for it, and how fast its fastest joint is
        self.stuck = False  # has an arm found no way out yet?
        self.long, self.ready, self.due, self.work = np.inf, False, 0.0, self.plan(self.things)

    def plan(self, things):
        """Always goes on with the way that looks best, as far as it is known: first only roughly, then with its arms, then lifted out of the
        floor and apart. Until one is fine, or it takes too long. Pauses again and again, and says about how many milliseconds of a laptop
        it has taken since the pause before"""
        options = yield from self.choose(things)
        # the usual ones first, and early on also the other way to get up
        order = sorted((k + 1.5 * j, k, j) for k in range(len(options)) for j in range(len(TRIES)))
        left, ways, again, looked = [(options[k], TRIES[j]) for _, k, j in order], [], [], 0
        while True:
            if again and looked % 2 == 0:  # after two that went wrong the better one gets a second chance, with the close net for its arms
                way = min(again, key=lambda way: way[0])
                again.remove(way)
                laid = (yield from self.arrange(*way[1:], self.routes.careful))[1]
            else:
                least = min((way[0] for way in ways), default=np.inf)
                if left and least > UNKNOWN * (1 + 0.25 * len(ways)) and not (self.late and ways):
                    option, how = left.pop(0)
                    self.lay(option, how)
                    yield 5
                    ways.append([self.rough() + 0.006 * (option[0] - options[0][0]), option, how, None])
                    yield 6
                    continue
                way = next(way for way in ways if way[0] == least)
                bad, option, how, laid = way
                if laid is None:
                    far, way[3] = yield from self.arrange(option, how, self.routes.arms)
                    way[0] = max(bad, far)
                    continue
                way[0] = np.inf
            self.__dict__.update(laid)
            own = yield from self.clear(laid)
            looked += 1
            if self.best[0] < FINE * (1 + 0.25 * looked) or looked == WAYS:
                return
            if own > BAD and laid["net"] is self.routes.arms:
                again.append((own, option, how))
            yield 2

    def arrange(self, option, how, net):
        """lays a way and lets its arms find theirs; where they find none in a coarse net, in the close one. -> how bad they are, and what `lay` sets"""
        self.lay(option, how)
        yield 5
        yield from self.settle()
        self.net, bad = net, (yield from self.free_arms(net))
        if bad > BAD and net is self.routes.arms:
            self.stuck = True
            self.net, bad = self.routes.careful, (yield from self.free_arms(self.routes.careful))
        yield 0.5
        return bad, {k: getattr(self, k) for k in LAID}

    @property
    def late(self):
        good = self.best[0] < BAD
        return self.lain > min(PATIENCE if good else LONGER, (LONGEST if good else WORST) - self.since)

    def think(self, much=np.inf):
        """thinks about the way for so many more milliseconds. They are what the pieces usually take, not measured: the same everywhere, and
        a piece that took longer than there was time for is made up for by the next ones"""
        self.due += much
        while self.due > 0 and not self.ready:
            took = None if self.late and self.best[1] else next(self.work, None)
            if took is None:
                bad, laid, found, fast = self.best
                self.__dict__.update(laid, bad=bad, ready=True)
                self.lift, self.spread, self.swing, self.slide, self.tilt = found
                hasty = np.maximum(0.0, np.append(fast, 0.0) / HASTE - 1)
                self.slower = self.softly((self.near * hasty).max(1))  # where a joint would be too fast, all of it takes so much longer
            else:
                self.due -= took

    def lay(self, option, how):
        """one route: its moments in the room and what lies between them"""
        _, self.name, psi, at, over = option
        times, moments, turned, R, _, self.carry = self.routes.all[self.name]
        Y, times = yaw(psi), (times[0] + 0.5 * over, *times[1:])
        self.times = np.r_[0.0, np.cumsum(times)]
        self.long = float(self.times[-1])
        early = 1.1 * self.times[1]  # that is where everybody lies differently
        self.looks = np.r_[np.linspace(0, early, EARLY, endpoint=False), np.linspace(early, self.long, LATER)]
        gap = abs(self.looks[:, None] - self.looks)
        soft = np.maximum(0.0, 0.4 - gap)
        self.near, self.soft = gap < 0.15, soft / soft.sum(1, keepdims=True)
        self.edge = eases(self.looks / 0.3) * eases((self.long - self.looks) / 0.3)
        M = self.moments = [self.first] + [Moment(Y @ m.turns, m.places @ Y.T + at, m.poles @ Y.T, m.toes, m.twist, m.shrug) for m in moments]
        x = M[-1].places[0] - Y @ self.rig.J[HIPS]
        self.spot = float(x[0]), float(x[2]), float(psi)
        self.lift, self.swing, self.spread = np.zeros((LOOKS, 9)), np.zeros((LOOKS, 4)), np.zeros((LOOKS, 4, 3))
        self.tilt, self.slide = np.zeros((LOOKS, 3)), np.zeros((LOOKS, 3))
        self.way = Way(self.rig, self.times, M, turns=(self.lying[None], (Y @ turned)))
        self.fold = Fold(self.rig, (M[0], self.lies[0]), (M[1], Y @ R), over, *how)
        self.fold.look_ahead(self.way, self.times[1])
        self.hops = []  # a foot or a hand that is put somewhere else goes there through the air
        for a, b, t0, t1 in zip(M, M[1:], self.times, self.times[1:]):
            for k in range(1, 5 if t0 else 3):  # the arms look for their first way themselves
                far = length(level(b.places[k] - a.places[k]))
                if far > 0.05:
                    aside = Y[:, 0] * SIDE[k - 3] * min(0.17, 0.3 * far) if k > 2 else 0.0  # hands go round the knees
                    self.hops.append((k, t0, t1, UP * min(0.07, 0.35 * far) + aside))

    def look(self, count):
        """the first bit of a route at some moments, with whatever has been found for it until now"""
        t = np.linspace(0, 1.15 * self.times[1], count)
        R, h, P = self.pose(self.changed(self.plain(t), t), t)
        deep = np.maximum(0.0, self.routes.limbs.look(R, P)[0] - self.routes.limbs.soft)
        fast = np.sqrt((np.diff(P, axis=0) ** 2).sum(-1)) / (t[1] - t[0])
        return t, R, P, deep, np.concatenate((fast[:1] * 0, fast))

    def rough(self):
        """how bad the first bit of a route is for trunk and legs: legs in each other or high in the air, one that lifts the trunk, and haste"""
        t, R, P, deep, fast = self.look(SAMPLES)
        legs = deep[:, self.routes.limbs.legs].max(1)
        fast = fast[:, [HIPS, CHEST, *(j for l in LEGS for j in l[1:3])]].max(1)
        high = np.maximum(0.0, P[:, [l[2] for l in LEGS], 1].max(1) - 0.40)
        if len(self.things):
            legs = legs + 0.5 * self.walls(R, P, t)[0][:, [0, 1, 4]].max(1)  # all of it can still go aside
        return float((legs - legs[0] * (t < 0.3) + 0.5 * self.over_legs + 0.2 * high + 0.04 * np.maximum(0.0, fast - 2.0)).max())

    def free_arms(self, net):
        """finds a way for both arms on the first bit, first for the one that lies lower. net: the poses they may go through.
        -> how deep one of them is in something at the worst"""
        t, worst, other = np.linspace(0, self.times[1], KNOTS), 0.0, None
        m = self.changed(self.plain(t, arms=False), t)
        R, _, P = self.pose(m, t)
        low, high = P[:, CHEST].min(0), P[:, CHEST].max(0)
        near = np.array(around(self.things, 0.5 * (low + high), 0.5 * length(high - low) + 1.0, len(self.things)))  # no arm gets any farther
        walls = (lambda points: depth(points[..., None, :], near) + THICK[6:9]) if len(near) else None
        yield 4
        for s in sorted((0, 1), key=lambda s: P[0, ARMS[s][1], 1]):
            poses, bad = yield from net.way(s, *self.fold.arms[s], R, P, walls, other)
            self.fold.reached[s] = smooth(poses)
            other, worst = net.seen(s, poses, R, P), max(worst, bad)
        return worst

    def choose(self, things):
        """some ways, directions and places to begin with: as little turning as possible, and nothing that stands around in the way"""
        R, hips = self.lies
        P = self.routes.outline(R[None], self.rig.joints(R, hips)[None])[0]
        first = "belly left" if R[CHEST][1, 0] > 0 else "belly right"  # the leg that lies higher goes first
        ways, Y = np.arange(SIDES) * 2 * np.pi / SIDES, np.stack([yaw(2 * np.pi * k / SIDES) for k in range(SIDES)])
        near = [(0.0, 0.0)] + [(d * np.sin(a), d * np.cos(a)) for d in (0.2, 0.4, 0.7, 1.0) for a in np.arange(8) * np.pi / 4] * bool(len(things))
        options, bones, weigh = [], [HIPS, CHEST, LEGS[0][0], LEGS[1][0]], np.array([1.0, 1.0, 0.4, 0.4])
        for name in ("back", first):
            turn = vectors((Y[:, None] @ self.routes.all[name][3][bones] @ R[bones].transpose(0, 2, 1)).reshape(-1, 3, 3)).reshape(SIDES, 4, 3)
            aside = 6 * max(0.0, 0.3 - R[CHEST][1, 2]) * (name == "back")  # who lies on a side goes on over the knees: no arm has to swing behind
            begins = Y @ self.routes.all[name][1][0].places[0]
            for k, cost in enumerate(dots(turn, turn) @ weigh):
                roll = turn[k, 0] * [1, 0, 1]
                far = min(length(roll), 2.0)
                x, _, z = hips - begins[k] + cross(unit(roll), UP) * far * ROUND  # it rolls there and does not slide
                over = float(np.clip((far - 0.6) / 0.8, 0, 1)) if name != "back" else 0.0
                options += [(float(cost + aside + 12 * np.hypot(a, b)), name, float(ways[k]), np.array([x + a, 0.0, z + b]), over) for a, b in near]
        options.sort(key=lambda o: o[0])
        if not len(things):
            return [*options[: ROUTES - 1], next(o for o in options if o[1] != options[0][1])]
        yield 5
        # most places next to furniture are in it with hips, chest or a foot from the beginning, which is seen quickly
        few = [HIPS, CHEST, HEAD, LEGS[0][2], LEGS[1][2]]
        begins = {(name, k): self.routes.all[name][4][0, few] @ Y[k].T for name in ("back", first) for k in range(SIDES)}
        deep = depth(np.stack([begins[o[1], round(o[2] * SIDES / (2 * np.pi))] + o[3] for o in options]), things)
        options = [options[k] for k in np.flatnonzero(deep < -0.5 * FLESH)] or [options[deep.argmin()]]
        free, tight = [], []
        for k in range(0, min(len(options), LOOKED * AT_ONCE), AT_ONCE):
            yield 4
            self.sort_out(options[k : k + AT_ONCE], P, free, tight)
            if len(free) >= ROUTES:
                return free[:ROUTES]
        # where there is too little room those that come closest to it, a small step to one side or turned a little
        aside = [(a, b, c) for a in (-0.12, 0, 0.12) for b in (-0.12, 0, 0.12) for c in (-0.13, 0, 0.13)]
        for _, (cost, name, psi, at, over) in distinct([], tight)[: ROUTES - len(free)]:
            yield 3
            self.sort_out([(cost + 12 * np.hypot(a, b), name, psi + c, at + [a, 0, b], over) for a, b, c in aside], P, free, tight)
        return [o for _, o in distinct([(-FLESH, o) for o in free], tight)]

    def sort_out(self, options, P, free, tight):
        """holds some of the options against the things around: which of them are free from lying to standing, and how deep the others are"""
        share, points = np.linspace(0, 1, 8)[:, None], []
        for _, name, psi, at, _ in options:
            way = self.routes.all[name][4] @ yaw(psi).T + at
            line = (P[HIPS] * (1 - share) + way[0, HIPS] * share) * [1, 0, 1] + [0, 0.3, 0]  # not through a wall
            points.append((np.concatenate((*way, line)), 0.5 * (P + way[0])))
        size = max(len(p) for p, _ in points)
        deep = depth(np.stack([np.concatenate((p, p[: size - len(p)])) for p, _ in points]), self.things)
        halfway = depth(np.stack([p for _, p in points]), self.things) - 0.7 * FLESH  # who lies against something comes from there
        for o, d in zip(options, np.maximum(deep, halfway)):
            if d >= -FLESH:
                tight.append((float(d), o))
            elif all(another(o, p) for p in free):
                free.append(o)

    # ---- between the moments ----
    def plain(self, t, arms=True):
        """the moments after t seconds as the route has them, before anything is moved out of the way. arms=False: without what
        these do, and what is put down somewhere else"""
        early, u = t < self.times[1], np.minimum(t / self.times[1], 1)
        m = Many(**vars(self.way.moment(np.where(early, self.fold.trunk(u) * self.times[1], t))))
        if early.any():
            bit = Many(**{k: v[early] for k, v in vars(m).items()})
            self.fold.bend(bit, u[early])
            for k, v in vars(bit).items():
                getattr(m, k)[early] = v
            if arms:
                self.bend_arms(m, t)
        if arms:
            self.hop(m, t)
        return m

    def hop(self, m, t):
        for k, t0, t1, high in self.hops:
            m.places[:, k] += (np.sin(np.pi * np.clip((t - t0) / (t1 - t0), 0, 1)) ** 2)[:, None] * high

    def bend_arms(self, m, t):
        """lets the arms go the way that belongs to the first bit"""
        early = t < self.times[1]
        bit = Many(**{k: v[early] for k, v in vars(m).items()})
        self.fold.bend_arms(bit, t[early] / self.times[1])
        m.places[early], m.poles[early] = bit.places, bit.poles

    def changed(self, m, t):
        """the same with everything lifted, turned aside and swung as `clear` has found"""
        u = np.interp(t, self.looks, np.arange(LOOKS))
        i = np.minimum(u.astype(int), LOOKS - 2)
        lift, spread, swing, slide, tilt = (a[i] + (u - i).reshape(-1, *[1] * (a.ndim - 1)) * (a[i + 1] - a[i]) for a in self.found)
        places, poles, turns = m.places.copy(), m.poles, m.turns.copy()
        places[:, :, 1] += lift[:, :5]
        places += slide[:, None]
        if spread.any():  # the whole limb about its hip or shoulder
            A, S = rots(spread), self.roots(places, turns)
            places[:, 1:] = S + turn(A, places[:, 1:] - S)
            poles, turns[:, 5:] = turn(A, poles), A @ turns[:, 5:]
        m = Many(turns, places, poles, m.toes, m.twist, m.shrug)
        if swing.any():
            m.poles = turned(self.from_up(m)[0] * swing[..., None], poles)
        if tilt.any():  # the whole body
            A = rots(tilt)[:, None]
            m.turns, m.poles = A @ m.turns, turn(A, m.poles)
            m.places = m.places[:, :1] + turn(A, m.places - m.places[:, :1])
        return m

    @property
    def found(self):
        return self.lift, self.spread, self.swing, self.slide, self.tilt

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
        # it rests on the floor, whatever it does: on the lowest point of trunk and legs, once these are drawn in
        P = joints(self.rig, R, h)
        every = self.routes.lowest(R, P)
        if len(self.props):
            low, legs = self.routes.above(R, P, self.props, 1 - eases((t[:, None] / self.times[1] - 0.7) / 0.3))
        else:
            low, legs = every[:, 0], every[:, [1, 2, 5, 6]].min(1)
        self.over_legs = np.maximum(low - legs - LOOSE - 0.4 * self.fold.limbs(np.minimum(t / self.times[1], 1)), 0.0) * (t < self.times[1])
        low = np.minimum(low, legs)
        by = np.where(t < self.times[1], self.deep * (1 - eases(t / 0.8)) - low, np.minimum(-low, 0.0))
        h[:, 1] += by
        P[:, :, 1] += by[:, None]
        self.low = every + by[:, None]
        return R, h, P

    def at(self, t):
        """the pose after t seconds"""
        t = np.array([min(max(t, 0.0), self.long)])
        R, h, _ = self.pose(self.changed(self.plain(t), t), t)
        return R[0], h[0]

    def settle(self):
        """tilts the body on the first bit of its way until it rests on what is under it"""
        t = self.looks[self.looks < self.times[1]][::2]
        plain = self.plain(t)
        for _ in range(2):
            R, _, P = self.pose(self.changed(plain, t), t)
            yield 2
            self.rest(R, P, t)
            yield 4

    def clear(self, laid):
        """what is too low is lifted, softly before and after. Pauses three times in every look at the whole way, and remembers the best one.
        -> how bad it is, if that is not because of the things around"""
        t, limbs = self.looks, self.routes.limbs
        self.lift, self.swing, self.spread, self.slide = np.zeros((LOOKS, 9)), np.zeros((LOOKS, 4)), np.zeros((LOOKS, 4, 3)), np.zeros((LOOKS, 3))
        plain = self.plain(t)
        _, ways, flat = self.from_up(plain)
        for k in range(4):  # without jumps from one half turn to the other
            ok = np.isfinite(ways[:, k])
            ways[:, k] = np.interp(t, t[ok], np.unwrap(ways[ok, k])) if ok.any() else 0
        fades = np.maximum(0.0, 1 - 2.5 * t / self.long)[:, None]  # what is too deep as it lies now may be so for a while, less and less
        best, step = None, 1.0
        for _ in range(ROUNDS):
            yield 1
            R, h, P = self.pose(self.changed(plain, t), t)
            under = self.low - self.over_legs[:, None]
            yield 4
            deep, *where = limbs.look(R, P)
            deep = deep - np.maximum(0.0, deep[0]) * fades - limbs.soft
            deep[np.ix_(t >= self.times[1], limbs.legs)] = 0  # the moments themselves keep the legs apart
            need = np.clip(np.minimum(0.0, under[0]) * fades - under, 0, MOST)
            need[:, 0] = 0
            fast = np.sqrt((np.diff(P, axis=0) ** 2).sum(-1)).max(1) / np.diff(t)
            walls = self.walls(R, P, t)
            bad = float(need.max() + max(0.0, deep.max() - 0.005) + 0.04 * max(0.0, fast.max() - HASTE) + max(0.0, walls[0].max() - 0.01))
            if best is None or bad < best[0]:
                best, step = (bad, *self.found, float(walls[0].max())), 1.0
                if bad < self.best[0]:
                    self.best = bad, laid, self.found, fast
                if bad < 0.008:
                    break
                yield 2
                aside, up = self.softly(limbs.apart(P, deep, *where, walls)), self.softly((self.near[..., None] * need).max(1))
                off = self.softly(walls[3] * (1 - eases((t - self.times[1] + 0.4) / 0.4))[:, None])
                for j, which, what in self.carry:  # what stays on the floor from one moment to the next
                    now = (t > self.times[j]) & (t < self.times[j + 1])
                    up[now, what] -= under[np.ix_(now, which)].min(1)
            else:  # it was pushed too far, out of one thing and into another
                step /= 2
            if step < (0.2 if best[0] < BAD else 0.6):
                break
            self.spread = np.clip(best[2] + step * aside, -WIDE, WIDE)
            self.slide = best[4] + step * off
            self.lift, self.swing = np.minimum(best[1] + step * up, MOST), np.zeros((LOOKS, 4))
            for j in range(4):  # a knee or an elbow swings up, always round the same way
                way = ways[:, j] - 2 * np.pi * np.round(ways[self.lift[:, 5 + j].argmax(), j] / (2 * np.pi))
                self.swing[:, j] = flat[:, j] * np.clip(way, -9 * self.lift[:, 5 + j], 9 * self.lift[:, 5 + j])
        return best[0] if best[-1] < BAD else 0.0

    def walls(self, R, P, t):
        """how deep the four limbs and the trunk are in the things around at every moment, for the limbs where, and the way out, and how far the
        whole body has to go aside for the trunk. What is in there as it lies may be so for a while, less and less"""
        deep, where, way, off = np.zeros((len(P), 5)), np.zeros((len(P), 4, 3)), np.zeros((len(P), 4, 3)), np.zeros((len(P), 3))
        if not len(self.things):
            return deep, where, way, off
        points = P[:, [j for limb in self.routes.ends for j in limb] + [HIPS, CHEST, HEAD]]
        points[:, -1] += turn(R[:, HEAD], self.routes.head)
        roots = P[:, [j for j in ROOTS for _ in range(3)] + [HIPS, CHEST, HEAD]]
        far, out = inside(points, self.things, roots)
        far, every = far + THICK, np.arange(len(P))
        for k in range(4):
            i = 3 * k + far[:, 3 * k : 3 * k + 3].argmax(1)
            deep[:, k], where[:, k], way[:, k] = far[every, i], points[every, i], out[every, i]
        i = 12 + far[:, 12:].argmax(1)
        deep[:, 4], off = far[every, i], out[every, i]
        deep = np.maximum(0.0, deep - np.maximum(0.0, deep[0]) * np.maximum(0.0, 1 - t / self.times[1])[:, None])
        k = deep[:, [0, 1, 4]].argmax(1)
        off = np.stack((way[:, 0], way[:, 1], off), 1)[every, k] * (deep[:, [0, 1, 4]] * [0.5, 0.5, 1.0])[every, k][:, None]
        return deep, where, way, off

    def softly(self, a):
        """what is needed at some moments comes and goes gently before and after; nothing at the beginning and at the end, and no jerk there"""
        a[[0, -1]] = 0
        return np.tensordot(self.soft, a, 1) * self.edge.reshape(-1, *[1] * (a.ndim - 1))

    def rest(self, R, P, t):
        """tilts the body on its first bit of the way until it rests: until the middle of the pressure under it is below its weight. Flesh gives
        way softly, so what is a little higher than the lowest point carries a little less"""
        n, routes = len(t), self.routes
        x = routes.skin.points(R, P, routes.bears)
        y = x[..., 1] - (ground(x, self.props) if len(self.props) else 0.0)
        x = (x - routes.centre(R, P)[:, None])[..., [0, 2]]
        by = np.zeros((n, 2))  # how much every metre away from the weight goes up
        for _ in range(8):
            high = y + (x @ by[..., None])[..., 0]
            p = np.exp((high.min(1, keepdims=True) - high) / FLESHY)
            p /= p.sum(1, keepdims=True)
            at = (p[..., None] * x).sum(1)
            wide = np.einsum("tn,tna,tnb->tab", p, x, x) - at[:, :, None] * at[:, None] + 1e-4 * np.eye(2)
            step = FLESHY * np.linalg.solve(wide, at[..., None])[..., 0]
            by += step * np.minimum(1.0, 0.1 / np.maximum(np.hypot(*step.T), 1e-9))[:, None]
        more = np.zeros((LOOKS, 3))
        by *= (eases(t / 0.3) * (1 - eases((t - self.times[1] + 0.4) / 0.4)))[:, None]
        more[:, 0], more[:, 2] = np.interp(self.looks, t, -by[:, 1], right=0), np.interp(self.looks, t, by[:, 0], right=0)
        self.tilt = np.clip(self.tilt + self.softly(more), -TILT, TILT)

    def run(self, dt):
        """goes on by dt seconds. -> the pose; as it lies, until it has rested and found a way"""
        if not self.ready or self.rested < REST:
            self.lain += dt
            self.rested += dt
            self.think(dt * THOUGHT * (HURRY if self.late else HARDER if self.best[0] > BAD and (self.stuck or self.best[1]) else 1))
            return self.lies
        self.t += dt / (1 + np.interp(self.t, self.looks, self.slower))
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


def another(o, p):
    """is one option for getting up really another way than the other one?"""
    return o[1] != p[1] or np.cos(o[2] - p[2]) < ASIDE or np.hypot(*(o[3] - p[3])[[0, 2]]) > APART


def distinct(first, tight):
    """a few options that differ, those with the most room first; each as how deep it is in something and what it is"""
    for d, o in sorted(tight, key=lambda t: t[0]):
        if len(first) >= ROUTES:
            break
        if all(another(o, p) for _, p in first):
            first = [*first, (d, o)]
    return first


def inside(P, boxes, roots):
    """many points, ... x 3 -> how deep each one is in the box in which it is deepest, less than 0 if outside, and the level way out: on the side
    of its root, where the limb begins. Out on the other side of a thin thing it would go through it. The way out is as long as it is farther
    than the point is deep"""
    x, y, z, w, h, d, turn = boxes.T
    c, s, a, b = np.cos(turn), np.sin(turn), P[..., None, 0] - x, P[..., None, 2] - z
    a, b = c * a - s * b, s * a + c * b
    e, f = roots[..., None, 0] - x, roots[..., None, 2] - z
    e, f = c * e - s * f, s * e + c * f
    u, v = w / 2 - abs(a), d / 2 - abs(b)
    deep = np.minimum(np.minimum(u, v), h / 2 - abs(P[..., None, 1] - y))
    i = deep.argmax(-1)[..., None]
    pick = lambda q: np.take_along_axis(np.broadcast_to(q, deep.shape), i, -1)[..., 0]
    a, b, w, d, e, f = (pick(q) for q in (a, b, w / 2, d / 2, e, f))
    most, c, s = pick(deep), pick(c), pick(s)
    a_to, b_to = (np.sign(np.where((abs(r) > half) & (most > 0.005), r, p)) for r, half, p in ((e, w, a), (f, d, b)))
    u, v = w - a * a_to, d - b * b_to
    first = u < v
    out = np.stack((np.where(first, a_to * c, b_to * s), 0 * a, np.where(first, -a_to * s, b_to * c)), -1)
    return most, out * np.clip(np.minimum(u, v) / np.maximum(most, 0.01), 1, 4)[..., None]


def ground(P, boxes):
    """how high the things are that many points lie on, ... x 3; 0: the floor. They end in a slope, so that nobody drops from them at once. A
    point far below the top is beside a thing and not on it"""
    x, y, z, w, h, d, turn = boxes.T
    c, s, a, b = np.cos(turn), np.sin(turn), P[..., None, 0] - x, P[..., None, 2] - z
    out = np.maximum(abs(c * a - s * b) - w / 2, abs(s * a + c * b) - d / 2)
    top = (y + h / 2) * (1 - eases(out / SLOPE))
    return (top * eases((P[..., None, 1] / np.maximum(top, 0.01) - 0.5) / 0.35)).max(-1)


def depth(P, boxes):
    """how deep the deepest of some points lies inside one of the boxes; less than 0: how far it is from all of them, at least. P: points x 3,
    or many such sets at once"""
    if not len(boxes):
        return np.full(np.shape(P)[:-2], -9.0)
    x, y, z, w, h, d, turn = np.asarray(boxes, float).T[:7, :, None]
    c, s, a, b = np.cos(turn), np.sin(turn), P[..., None, :, 0] - x, P[..., None, :, 2] - z
    aside = np.minimum(w / 2 - abs(c * a - s * b), d / 2 - abs(s * a + c * b))
    return np.minimum(aside, h / 2 - abs(P[..., None, :, 1] - y)).max((-1, -2))
