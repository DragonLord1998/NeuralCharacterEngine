"""Getting up from the floor, for any body: no recorded movement, only a few moments that everybody goes through, worked out from the
lengths and the thickness of this body.

From the back: sit up, pull the feet in, lean forward over them into a squat, stand. From the belly: push up onto hands and knees, trunk
up, one foot forward, push off from the front knee, the other foot beside it.

A moment is given by places: hips, ankles and wrists, how trunk, feet and hands are turned, and to which side knees and elbows point.
What lies between two moments is interpolated in these terms, so that a foot or a hand on the floor stays where it is, and the legs and
arms are worked out from that. Bodies lie in many ways, so before it begins several routes are tried roughly, and the best is looked at
closely: whatever would go through the floor is lifted, and legs that would go through each other swing apart."""

import numpy as np

from .limbs import JOINTS, Moment, Way, low
from .rig import ARMS, CHEST, HIPS, LEGS, NECK, SIDE
from .turns import UP, blend, cross, ease, length, level, rot, turn_of, unit, vectors, yaw

LOOKS = 40  # so many moments of the way are checked beforehand,
LOOKS_AT_ONCE = 6  # and so many of them in one step of the engine
MOST = 0.20  # metres that anything is lifted at most to keep it out of the floor
FLESH = 0.10  # metres between the bones and the things around
LEFT = np.array([1.0, 0.0, 0.0])
# what is tried for the first bit of the way: after which share of it the places count and no longer the joints, and how far, in radians,
# the legs open and stretch meanwhile
TRIES = ((0.55, 0.0), (0.1, 0.0), (0.55, 0.45), (0.1, 0.45))
TRUNK = 0.13  # metres from the middle of the trunk to a forearm that lies on it
FINE = 0.03  # a route as good as this is taken at once
ROUTES, SAMPLES = 5, 15  # so many ways and directions are tried, at so many moments each
WIDE = 0.7  # radians that a leg swings aside at most


class Fold:
    """The first bit of the way, from however it lies. Legs that lie crossed or on top of each other would go through each other if feet
    and knees took the straight way to their places; so the joints turn there, and only at the end the places count"""

    def __init__(self, rig, a, b, late, wide):
        self.rig, self.late, self.wide = rig, late, wide
        self.on = [k for l in LEGS for k in (HIPS, l[0], l[1])]
        self.bones = [k for l in LEGS for k in l[:3]]
        self.ends = [R[self.on].transpose(0, 2, 1) @ R[self.bones] for R, _ in (a.pose(rig), b.pose(rig))]
        self.hips = []  # how a thigh swings from one to the other by the shortest way, and how it turns about itself meanwhile
        for s, (l, _, _, _) in enumerate(LEGS):
            A, B = (e[3 * s] @ rig.axes[l] for e in self.ends)
            n, c = cross(A[:, 0], B[:, 0]), float(A[:, 0] @ B[:, 0])
            swing = unit(n, A[:, 1]) * np.arctan2(length(n), c)
            C = rot(swing) @ A
            self.hips.append((swing, np.arctan2(cross(C[:, 1], B[:, 1]) @ B[:, 0], C[:, 1] @ B[:, 1])))
        self.off, self.round = np.zeros((2, 3)), np.zeros(2)
        places, poles, _ = self.at(a, 0.0)
        for s, l in enumerate(LEGS):  # at the beginning it must be exactly as it lies
            n = unit(a.places[1 + s] - a.places[0] - a.turns[0] @ (rig.rest[l[0]] - rig.rest[HIPS]))
            self.round[s] = np.arctan2(cross(poles[s], a.poles[s]) @ n, poles[s] @ a.poles[s])
        self.off = a.places[1:3] - places

    def at(self, m, u):
        """-> where the ankles are, to which side the knees point, how the feet are turned"""
        r, bent, O = self.rig.rest, blend(*self.ends, u), m.turns[0]
        places, poles, turns = np.empty((2, 3)), np.empty((2, 3)), np.empty((2, 3, 3))
        for s, (a, b, c, _) in enumerate(LEGS):
            swing, turn = self.hips[s]
            A = rot(swing * u) @ self.ends[0][3 * s]
            A = rot(np.array([0.0, 0.0, SIDE[s] * self.wide * 4 * u * (1 - u)])) @ rot(A @ self.rig.axes[a][:, 0] * turn * u) @ A
            A = O @ A
            B = A @ rot(turn_of(bent[3 * s + 1]) * (1 - min(0.8, 1.6 * self.wide) * 4 * u * (1 - u)))
            H = m.places[0] + O @ (r[a] - r[HIPS])
            K = H + A @ (r[b] - r[a])
            places[s], turns[s] = K + B @ (r[c] - r[b]), B @ bent[3 * s + 2]
            n = unit(places[s] - H)
            side = unit(cross(A @ self.rig.axes[a][:, 1], n))  # not from where the knee is: a stretched one points nowhere
            poles[s] = rot(n * self.round[s] * (1 - u)) @ side
        return places, poles, turns

    def bend(self, m, u):
        """changes a moment that is `u` of this bit from its beginning"""
        w = 1 - ease((u - self.late) / (1 - self.late))
        between = [np.interp(u, self.when, a) for a in self.apart] if w < 1 else (0.0, 0.0)
        places, poles, turns = self.at(m, ease(u))
        for s in (0, 1):
            m.poles[s] = rot(self.along(m, s, places) * between[s] * (1 - w)) @ poles[s]
        m.places[1:3] += w * (places + self.off * (1 - ease(u)) - m.places[1:3])
        m.turns[5:7] = turns  # both ways end alike; between them a foot could turn over

    def along(self, m, s, places):
        """from the hip to the ankle"""
        r = self.rig.rest
        return unit(places[s] - m.places[0] - m.turns[0] @ (r[LEGS[s][0]] - r[HIPS]))

    def look_ahead(self, way, long):
        """how far the knees of the two ways point apart, followed back from the end, where they are one: so a knee never turns the long way"""
        self.when, self.apart = np.linspace(self.late, 1, 20), np.zeros((2, 20))
        for i, u in enumerate(self.when):
            m = way.moment(u * long)
            places, poles, _ = self.at(m, ease(u))
            for s in (0, 1):
                n = self.along(m, s, places)
                p = m.poles[s] - n * (m.poles[s] @ n)
                self.apart[s, i] = np.arctan2(cross(poles[s], p) @ n, poles[s] @ p)
        self.apart = np.unwrap(self.apart[:, ::-1], axis=1)[:, ::-1]


class Legs:
    """do the legs go through each other on a way? pieces: of both legs, the round pieces that they consist of: (bone, end, end, thick)"""

    def __init__(self, pieces):
        self.bone, self.a, self.b, thick = (np.array(v) for v in zip(*(zip(*p) for p in pieces)))
        self.both = thick[0][:, None] + thick[1][None]
        self.start()

    def start(self):
        self.before, self.wrong, self.through = None, np.zeros(self.both.shape, bool), False

    def look(self, R, P):
        """R, P: turns and joints, one moment after the other. -> how deep every piece of the left leg is in every one of the right, the way out for
        the left one, and the two places. A leg that came out on the other side is still in: it went through"""
        T = R[self.bone]
        a = P[self.bone] + np.einsum("skab,skb->ska", T, self.a)
        b = np.einsum("skab,skb->ska", T, self.b - self.a)
        p, d, q, e = a[0][:, None], b[0][:, None], a[1][None], b[1][None]
        r, dd, de, ee = p - q, (d * d).sum(-1), (d * e).sum(-1), (e * e).sum(-1)
        f, g = (d * r).sum(-1), (e * r).sum(-1)
        s = np.clip((de * g - ee * f) / np.maximum(dd * ee - de * de, 1e-6), 0, 1)
        t = np.clip((de * s + g) / ee, 0, 1)
        s = np.clip((de * t - f) / dd, 0, 1)
        x, y = p + s[..., None] * d, q + t[..., None] * e
        gap = x - y
        far = np.linalg.norm(gap, axis=-1)
        way = gap / np.maximum(far, 1e-6)[..., None]
        deep = self.both - far
        if self.before is not None:  # did they pass each other between the look before and this one?
            step = gap - self.before
            u = np.clip(-(self.before * step).sum(-1) / np.maximum((step * step).sum(-1), 1e-9), 0, 1)
            near = np.linalg.norm(self.before + u[..., None] * step, axis=-1) < 0.6 * self.both
            self.wrong ^= near & ((gap * self.before).sum(-1) < 0)
        deep, way = np.where(self.wrong, self.both + np.minimum(far, self.both), deep), np.where(self.wrong[..., None], -way, way)
        out = self.wrong & (far > self.both)
        self.through |= bool(out.any())
        self.wrong &= ~out  # from now on that is its side
        self.before = gap
        return deep, way, x, y


class Up:
    """the way from lying to standing"""

    def __init__(self, rig, legs, R, hips, things=()):
        """legs: their round pieces, see Legs. R, hips: how the body lies now. things: rows of x, y, z, width, height, depth, angle that are in the way"""
        self.rig, self.t = rig, 0.0
        # points of the skin that are watched, and what is changed when they are too low: 0 the hips, 1 to 4 where a foot or a hand is,
        # 5 to 8 to which side a knee or an elbow points
        self.some = np.arange(len(rig.v))[:: max(1, len(rig.v) // 1600)]
        main, x = rig.main[self.some], rig.v[self.some]
        self.group = np.zeros(len(x), int)
        for k, (a, b, c) in enumerate([l[:3] for l in LEGS] + [a[1:] for a in ARMS]):
            half = lambda i, j: (x - rig.rest[i]) @ (rig.rest[j] - rig.rest[i]) > 0.5 * length(rig.rest[j] - rig.rest[i]) ** 2
            self.group[(main == a) & half(a, b) | (main == b) & ~half(b, c)] = 5 + k
            self.group[(main == b) & half(b, c) | np.isin(main, rig.kids(c))] = 1 + k
        self.lies, self.first = (R, hips), Moment.of(rig, R, hips)
        self.routes = {"back": self.from_back(), "belly": self.from_belly(R)}
        self.legs = Legs(legs)
        self.fingers = [j for a in ARMS for j in rig.kids(a[3])[1:]]  # they are straight in all moments; how they lie now fades
        self.curl = vectors(R[rig.up[self.fingers]].transpose(0, 2, 1) @ R[self.fingers]) if self.fingers else None
        self.ready, self.work = False, self.plan(self.choose(R, hips, things))

    def plan(self, options):
        """tries some routes, then makes the best one clean. Pauses again and again"""
        best = None
        for option in options:
            for how in TRIES:
                if best and best[0] < FINE:
                    break
                self.lay(*option, how)
                yield
                turn = 0.002 * (option[0] - options[0][0])
                bad = 0.0
                for now in self.rough():
                    bad = max(bad, now + turn)
                    if best and bad > best[0]:
                        break
                    yield
                if best is None or bad < best[0]:
                    best = bad, option, how
        self.bad = best[0]
        self.lay(*best[1], best[2])
        yield from self.clear()

    def lay(self, _, name, psi, at, how):
        """one route: its moments in the room and what lies between them"""
        times, moments = self.routes[name]
        self.name, self.times = name, np.r_[0.0, np.cumsum(times)]
        self.long = float(self.times[-1])
        self.moments = [self.first] + [self.moved(m, psi, at) for m in moments]
        x = self.moments[-1].places[0] - yaw(psi) @ self.rig.J[HIPS]
        self.spot = float(x[0]), float(x[2]), float(psi)
        self.lift, self.swing, self.spread = np.zeros((LOOKS, 9)), np.zeros((LOOKS, 4)), np.zeros((LOOKS, 2, 3))
        self.string(*how)

    def rough(self):
        """how bad the first bit of a route is, moment by moment: legs in each other, joints in the floor, and haste"""
        t, last, first, held = np.linspace(0, 1.15 * self.times[1], SAMPLES), None, None, 0.0
        self.legs.start()
        joints = [j for l in LEGS for j in l[1:]] + [j for a in ARMS for j in a[2:]]
        for k, s in enumerate(t):
            m = self.at(s, True)
            R, h = m.pose(self.rig)
            P = self.rig.joints(R, h)
            deep = max(0.0, self.legs.look(R, P)[0].max())
            y = P[joints, 1]
            first = np.minimum(y, 0.03) if k == 0 else first  # as low as they lie now they may be
            under = max(0.0, float((first - y).max()))
            arms = self.in_trunk(P)
            held = arms if k == 0 else held
            fast = 0.0 if last is None else float(np.linalg.norm(P - last, axis=1).max()) / (t[1] - t[0])
            last = P
            yield (deep if k else 0.0) + 0.5 * (arms - held) + 0.3 * under + max(0.0, under - 0.12) + 0.04 * max(0.0, fast - 2.0)

    def in_trunk(self, P):
        """how deep the forearms are in the trunk"""
        x = np.concatenate([P[a[2]] + (P[a[3]] - P[a[2]]) * np.linspace(0, 1, 4)[:, None] for a in ARMS])
        line = P[NECK] - P[HIPS]
        t = np.clip((x - P[HIPS]) @ line / (line @ line), 0, 0.85)
        return float(np.maximum(0.0, TRUNK - np.linalg.norm(x - P[HIPS] - t[:, None] * line, axis=1)).max())

    def think(self, looks=None):
        """looks at so many more moments of the way; it can lie there meanwhile, and no picture has to wait. None: at all of them"""
        for _ in range(looks or 10**6):
            if next(self.work, "done") == "done":
                self.ready = True
                break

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
        knees = (0.25, 1.0, 0.2)
        sit = self.moment((0.1, 0.0), (-0.30, -0.12, 0.05, 0.15, 0.20), [(wide + 0.02, 0.62 * L, None, 0.0, 0.0, knees)] * 2, behind, True)
        knee = float(np.mean([rig.J[l[1]][1] for l in LEGS]))  # the arms go over the knees, however high those are
        ahead = [(*free(0, 0.20, knee, 0.54), (1, 0, -0.3)), (*free(1, 0.23, knee - 0.07, 0.48), (1, 0, -0.3))]
        near = [(wide + 0.03, 0.40 * L, None, 0.0, 0.0, (0.2, 1.0, 0.2))] * 2
        gather = self.moment((0.1, 0.0), (0.25, 0.45, 0.62, 0.35, 0.10), near, ahead, True)
        feet = [(wide + 0.03, 0.40 * L, None, 0.0, 0.0, (0.3, 0.6, 1.0))] * 2
        reach = [(*free(s, 0.21, knee + 0.19, 0.40 * L + 0.36), (1, -0.2, -0.2)) for s in (0, 1)]
        squat = self.moment((0.42 * L, 0.40 * L - 0.18), (0.66, 0.78, 0.74, 0.42, 0.10), feet, reach)
        half = [(*free(s, 0.21, 0.72 * L, 0.40 * L + 0.24), (1, -0.2, -0.6)) for s in (0, 1)]
        rising = self.moment((0.74 * L + 0.05, 0.40 * L - 0.12), (0.52, 0.58, 0.52, 0.30, 0.12), feet, half)
        return (1.5, 0.75, 0.75, 0.55, 0.85), [sit, gather, squat, rising, self.standing(0.40 * L)]

    def from_belly(self, R):
        rig = self.rig
        L, thigh, shin, wide = float(rig.leg.mean()), float(rig.thigh.mean()), float(rig.shin.mean()), abs(rig.J[LEGS[0][2]][0])
        s = 0 if R[CHEST][1, 0] > 0 else 1  # the leg that lies higher goes first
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

    @staticmethod
    def moved(m, psi, at):
        """a moment seen in the room"""
        Y = yaw(psi)
        return Moment(Y @ m.turns, m.places @ Y.T + at, m.poles @ Y.T, m.toes, m.twist, m.shrug)

    def choose(self, R, hips, things):
        """some ways, directions and places to begin with: as little turning as possible, and nothing that stands around in the way"""
        P = self.rig.joints(R, hips)
        ways = np.arange(24) * np.pi / 12
        near = [(0.0, 0.0)] + [(d * np.sin(a), d * np.cos(a)) for d in (0.2, 0.4, 0.7, 1.0) for a in np.arange(8) * np.pi / 4] * bool(len(things))
        options, shapes = [], {}
        for name, (_, moments) in self.routes.items():
            K, h = moments[0].pose(self.rig)
            shapes[name] = np.concatenate([self.rig.joints(*m.pose(self.rig))[: LEGS[1][3] + 1] for m in moments])
            for psi in ways:
                Y = yaw(psi)
                turn = sum(m * length(turn_of(Y @ K[j] @ R[j].T)) ** 2 for j, m in ((HIPS, 1.0), (CHEST, 1.0), (LEGS[0][0], 0.4), (LEGS[1][0], 0.4)))
                options += [(turn + 12 * np.hypot(a, b), name, psi, np.array([hips[0] + a, 0.0, hips[2] + b])) for a, b in near]
        options.sort(key=lambda o: o[0])
        other = next(o for o in options if o[1] != options[0][1])
        if not len(things):
            return [*options[: ROUTES - 1], other]
        best, free = None, []
        for option in options:
            _, name, psi, at = option
            line = np.linspace(P[HIPS], at, 8) * [1, 0, 1] + [0, 0.3, 0]  # not through a wall
            way = shapes[name] @ yaw(psi).T + at
            half = 0.5 * (P[: LEGS[1][3] + 1] + way[: LEGS[1][3] + 1])  # on the way from lying to the first moment
            deep = depth(np.concatenate((way, half, line)), things)
            if best is None or deep < best[0]:
                best = deep, option
            if deep < -FLESH:
                free.append(option)
                if len(free) == ROUTES:
                    break
        return free or [best[1]]

    # ---- between the moments ----
    def string(self, late, wide):
        """a smooth way through all moments"""
        M = self.moments
        self.way = Way(self.rig, self.times, M)
        self.fold = Fold(self.rig, M[0], M[1], late, wide)
        self.fold.look_ahead(self.way, self.times[1])
        self.hops = []  # a foot or a hand that is put somewhere else goes there through the air
        for a, b, t0, t1 in zip(M, M[1:], self.times, self.times[1:]):
            for k in range(1, 5):
                far = length(level(b.places[k] - a.places[k]))
                if far > 0.05:
                    high = min(0.07, 0.35 * far)
                    self.hops.append(
                        (k, t0, t1, UP * high if k < 3 else UP * high + yaw(self.spot[2])[:, 0] * SIDE[k - 3] * min(0.17, 0.3 * far))
                    )  # hands go round the knees

    def at(self, t, raw=False):
        """the pose after t seconds. raw: as a moment"""
        t = min(max(t, 0.0), self.long)
        m = self.way.moment(t)
        if t < self.times[1]:
            self.fold.bend(m, t / self.times[1])
        for k, t0, t1, high in self.hops:
            if t0 < t < t1:
                m.places[k] += high * np.sin(np.pi * (t - t0) / (t1 - t0)) ** 2
        u = t / self.long * (LOOKS - 1)
        lift = [np.interp(u, np.arange(LOOKS), self.lift[:, k]) for k in range(9)]
        m.places[:, 1] += lift[:5]
        for s, l in enumerate(LEGS):  # the whole leg about its hip
            a = [np.interp(u, np.arange(LOOKS), self.spread[:, s, k]) for k in range(3)]
            if abs(a[0]) + abs(a[1]) + abs(a[2]) > 1e-4:
                A, H = rot(np.array(a)), m.places[0] + m.turns[0] @ (self.rig.rest[l[0]] - self.rig.rest[HIPS])
                m.places[1 + s] = H + A @ (m.places[1 + s] - H)
                m.poles[s], m.turns[5 + s] = A @ m.poles[s], A @ m.turns[5 + s]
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
        """the line from hip to ankle, or shoulder to wrist; how far the knee or elbow is from pointing up, as a turn round that line; and
        how much that means: nothing if the line is upright itself"""
        S = m.places[0] + m.turns[2 * (k > 1)] @ (self.rig.rest[JOINTS[k][0]] - self.rig.rest[HIPS])
        d = unit(m.places[1 + k] - S)
        e = UP - d * d[1]
        flat = np.clip((length(e) - 0.15) / 0.35, 0, 1)
        return d, np.arctan2(cross(m.poles[k], e) @ d, m.poles[k] @ e) if flat else np.nan, flat

    def clear(self):
        """what is too low is lifted, softly before and after. Pauses after every look"""
        rig, t, ways = self.rig, np.linspace(0, self.long, LOOKS), []
        for s in t:
            m = self.at(s, True)
            ways.append([self.from_up(m, k)[1:] for k in range(4)])
            yield
        ways, flat = np.moveaxis(np.array(ways), 2, 0)
        for k in range(4):  # without jumps from one half turn to the other
            ok = np.isfinite(ways[:, k])
            ways[:, k] = np.interp(t, t[ok], np.unwrap(ways[ok, k])) if ok.any() else 0
        for _ in range(6):
            under, aside = np.zeros((LOOKS, 9)), np.zeros((LOOKS, 2, 3))
            self.legs.start()
            for i in range(LOOKS):
                R, h = self.at(t[i])
                P = rig.joints(R, h)
                y = rig.skin(R, P, self.some)[:, 1]
                under[i] = [y[self.group == k].min() for k in range(9)]
                if t[i] < self.times[1]:  # later the moments themselves keep the legs apart
                    aside[i] = self.swing_apart(P, *self.legs.look(R, P))
                yield
            allowed = np.minimum(0.0, under[0]) * np.maximum(0.0, 1 - 2.5 * t[:, None] / self.long)  # as deep as it lies now, less and less
            need = np.clip(allowed - under, 0, MOST)
            if need.max() < 0.002 and np.abs(aside).max() < 0.02:
                break
            self.spread = np.clip(self.spread + softly(aside), -WIDE, WIDE)
            need = np.max([np.roll(need, k, 0) for k in (-1, 0, 1)], axis=0)
            self.lift = np.minimum(self.lift + softly(need), MOST)
            for k in range(4):  # a knee or an elbow swings up, always round the same way
                way = ways[:, k] - 2 * np.pi * np.round(ways[self.lift[:, 5 + k].argmax(), k] / (2 * np.pi))
                self.swing[:, k] = flat[:, k] * np.clip(way, -9 * self.lift[:, 5 + k], 9 * self.lift[:, 5 + k])
        self.under = under

    def swing_apart(self, P, deep, way, x, y):
        """how both legs have to turn about their hips to get out of each other"""
        i, j = np.unravel_index(deep.argmax(), deep.shape)
        out = np.zeros((2, 3))
        if deep[i, j] > 0.004:
            for s, at, sign in ((0, x[i, j], 1), (1, y[i, j], -1)):
                arm = at - P[LEGS[s][0]]
                out[s] = cross(arm, way[i, j]) * sign * 0.55 * min(float(deep[i, j]), 0.12) / max(float(arm @ arm), 0.06)
        return out

    def run(self, dt):
        if not self.ready:
            self.think(LOOKS_AT_ONCE)
            return self.lies
        self.t += dt
        return self.at(self.t)

    @property
    def over(self):
        return self.t >= self.long


def softly(a):
    """what is needed at some moments comes and goes gently before and after; nothing at the beginning and at the end"""
    a[[0, -1]] = 0
    wide = np.pad(a, ((2, 2), *((0, 0),) * (a.ndim - 1)), "edge")
    a = sum(wide[k : k + LOOKS] * w for k, w in enumerate((0.1, 0.24, 0.32, 0.24, 0.1)))
    a[[0, -1]] = 0
    return a


def depth(P, boxes):
    """how deep the deepest of these points lies inside one of the boxes; less than 0: how far it is from all of them, at least"""
    worst = -9.0
    for x, y, z, w, h, d, turn in boxes:
        c, k = np.cos(turn), np.sin(turn)
        a, b = P[..., 0] - x, P[..., 2] - z
        inside = np.minimum(np.minimum(w / 2 - abs(c * a - k * b), d / 2 - abs(k * a + c * b)), h / 2 - abs(P[..., 1] - y))
        worst = max(worst, float(inside.max()))
    return worst
