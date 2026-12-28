"""The small things that make somebody look alive: where the eyes and the head go, breathing, weight that shifts from one leg to the
other, relaxed fingers, and what a touch does.

All of it is added to the pose that the other parts have worked out for this picture; they know nothing of it."""

import math

import numpy as np

from .rig import ARMS, CHEST, HEAD, HIPS, LEGS, NECK, SIDE, SPINE
from .turns import AHEAD, UP, Glide, arc, bend, cross, heading, length, rot, unit, yaw

EYES, EYE_MOST = 26.0, 0.45  # 1/s: how quickly the eyes get there; radians they turn in the head
HEAD_FAST, HEAD_MOST = 7.0, np.array([1.05, 0.70])  # the same for the head: to the side, up and down
HEAD_CALM, HEAD_HASTE = 2.4, 5.6  # radians a second that it turns at most: to look at something, and to where it was touched
SHARE = 0.80  # of the way to what it looks at is done by the head, the rest by the eyes
PALM = 0.08  # metres from the wrist to the middle of the hand
AT_FACE, CLEAR = 0.21, 0.33  # and from there to mouth or head: up to here a look does not turn the head, as a cup is that long; beyond it does
CALM_IN, CALM_OUT = 2.6, 7.0  # 1/s: how quickly it relaxes when nothing moves it, and gives that up again
CURL = 0.30  # how far relaxed fingers bend, radians for each joint
FINGERS = [("thumb", (0.4, 0.5, 0.5))] + [(f, (0.55, 0.8, 0.65)) for f in ("index", "middle", "ring", "little")]  # and how much of it each joint does
SHIFT = (0.012, 0.024)  # metres that the weight goes to one side
SHIFT_EVERY = (5.0, 13.0)  # seconds
TILT = 1.9  # radians of hip tilt for each metre of shift
SWAY = 0.0022  # metres; nobody stands like a statue
QUIET, HARD = 14.0, 34.0  # breaths a minute, at rest and after hard work
BREATH_IN = 0.42  # part of a breath
CHEST_LIFT, SHOULDER_LIFT = 0.011, 0.020  # radians at a quiet breath
STARE = 1.6  # seconds it looks at the place where it was touched
YIELD = 0.10  # radians a touched part gives way


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def marks(rig):
    """seen from the wrist the middle of each hand, and from the bone of the head the mouth and the middle of the head"""
    r, head = rig.rest, rig.v[np.isin(rig.main, rig.kids(HEAD))] - rig.rest[HEAD]
    (_, y0, z0), (_, y1, z1) = head.min(0), head.max(0)
    return [unit(r[a[3]] - r[a[2]]) * PALM for a in ARMS], np.array([[0.0, 0.2 * y1, z1 - 0.01], [0.0, 0.5 * (y0 + y1), 0.5 * (z0 + z1)]])


def freedom(marks, R, P):
    """Whoever drinks, eats or brushes the hair keeps the head still for it. R, P: turns and joints, also of many moments. -> how much of a look the head
    may do: 0 with a hand at the face, 1 with both of them far from it"""
    palms, face = marks
    near = np.inf
    for a, palm in zip(ARMS, palms):
        at = P[..., a[3], :] + R[..., a[3], :, :] @ palm - P[..., HEAD, :]
        gap = at[..., None, :] - face @ np.swapaxes(R[..., HEAD, :, :], -1, -2)
        near = np.minimum(near, (gap * gap).sum(-1).min(-1))
    t = np.clip((np.sqrt(near) - AT_FACE) / (CLEAR - AT_FACE), 0, 1)
    return t * t * (3 - 2 * t)


class Wander:
    """a number that wanders about 0 without ever repeating: smooth steps between dice throws"""

    def __init__(self, dice, every):
        self.dice, self.every = dice, every
        self.t, self.a, self.b = 0.0, 0.0, dice.uniform(-1, 1)

    def step(self, dt):
        self.t += dt / self.every
        while self.t >= 1:
            self.t -= 1
            self.a, self.b = self.b, self.dice.uniform(-1, 1)
        return self.a + (self.b - self.a) * smooth(self.t)


class Soul:
    """
    at        what it looks at: a place in the room, or None
    breath    how far it has breathed in, 0 to about 1 at rest, more after hard work
    """

    def __init__(self, rig, seed=1):
        self.rig, self.dice = rig, np.random.default_rng(seed)
        self.at, self.touched, self.stare = None, None, 0.0
        self.aim = np.zeros(2)  # where the head is to go now: it never runs ahead faster than a head turns
        self.head, self.eyes = Glide(np.zeros(2), HEAD_FAST), Glide(np.zeros(2), EYES)
        self.marks, self.free = marks(rig), Glide(1.0, 14.0)  # how much of a look its head may do
        self.air, self.phase, self.uneven, self.breath = Glide([QUIET, 1.0], 0.5), 0.0, (1.0, 1.0), 0.0
        self.calm, self.side = Glide(0.0, CALM_IN), Glide([0.0, 0.0], 2.0)
        self.wait, self.goal = 2.0, np.zeros(2)
        self.wander = [Wander(self.dice, t) for t in (2.3, 3.1, 1.7, 2.9)]
        self.give, self.arm_give = Glide(np.zeros(3), 9.0), [Glide(np.zeros(3), 11.0) for _ in ARMS]
        self.away, self.arm_away = np.zeros(3), [np.zeros(3), np.zeros(3)]
        self.above = [j for j in range(len(rig.names)) if j != CHEST and CHEST in self.chain(j)]
        self.arms = [rig.kids(a[0]) for a in ARMS]
        self.eye = [rig.at.get(f"eye_{s}") for s in "lr"]
        self.fingers, much, joints = [], [], []  # how each finger wanders, how much it bends, and its bones: (finger, bone, how much of that)
        for s in (0, 1):
            for f, (name, bent) in enumerate(FINGERS):
                line = [rig.at[k] for k in (f"{name}_{n}_{'lr'[s]}" for n in (1, 2, 3)) if k in rig.at]
                if line:
                    joints += [(len(self.fingers), j, b) for j, b in zip(line, np.cumsum(bent))]  # each bone goes along with the one before
                    self.fingers.append(Wander(self.dice, self.dice.uniform(1.2, 3.4)))
                    much.append(-SIDE[s] * CURL * ((0.75 + 0.16 * (f - 1)) if f else 0.35 * (0.75 + 0.16 * 4)))
        self.curl, (self.finger, self.finger_bones, self.bent) = np.array(much), (np.array(x) for x in zip(*joints)) if joints else [()] * 3
        r = rig.rest
        self.between = np.mean([r[e] for e in self.eye if e is not None], 0) - r[HEAD] if any(self.eye) else np.array([0.0, 0.09, 0.09])

    def chain(self, j):
        while j >= 0:
            yield j
            j = self.rig.up[j]

    def touch(self, bone, point, push):
        """somebody touches it there: it looks, and what was touched gives way a little. push: unit vector, which way"""
        self.touched, self.stare = np.asarray(point, float), STARE
        chain = list(self.chain(bone))
        for s, a in enumerate(ARMS):
            if a[1] in chain:
                self.arm_away[s] = cross(-UP, push) * YIELD * 1.6
                return
        if CHEST in chain or SPINE in chain:
            self.away = cross(UP, push) * YIELD

    # ---- one picture ----
    def step(self, R, h, dt, standing, alert, work, free=1.0):
        """standing: nothing else moves it; alert: 0 to 1, how much it may look around; work: how hard its joints work, 0 to 1; free: 0 to 1, how
        much of a look the head may do in the movement it plays"""
        rig = self.rig
        w = [q.step(dt) for q in self.wander]
        calm = float(self.calm.to(float(standing), dt, CALM_IN if standing else CALM_OUT))
        self.breathe(dt, work)
        P0 = rig.joints(R, h)
        R0, R = R, R.copy()
        moved = self.hips(R, P0, dt, calm, w)
        # trunk: breathing, and giving way to a touch
        self.away *= math.exp(-3.0 * dt)
        v = self.give.to(self.away, dt)
        C0 = R0[CHEST]
        lean = C0 @ rot(np.array([-self.breath * CHEST_LIFT + 0.006 * w[0] * calm, 0.008 * w[1] * calm, 0.0])) @ C0.T @ rot(v)
        R[SPINE] = rot(0.5 * v) @ R[SPINE]
        R[CHEST] = lean @ R[CHEST]
        R[self.above] = lean @ R[self.above]
        for s in (0, 1):
            self.arm_away[s] = self.arm_away[s] * math.exp(-3.5 * dt)
            up = rot(R[CHEST] @ AHEAD * SIDE[s] * SHOULDER_LIFT * self.breath)
            kids = self.arms[s]
            R[kids] = up @ R[kids]
            v = self.arm_give[s].to(self.arm_away[s], dt)
            if length(v) > 1e-4:
                R[kids[1:]] = rot(v) @ R[kids[1:]]
        self.hands(R, dt, calm)
        self.look(R, h + moved, dt, alert, free)
        if np.abs(moved).max() > 1e-9:
            self.legs(R0, P0, R, rig.joints(R, h + moved))
        return R, h + moved

    def breathe(self, dt, work):
        """in a little faster than out, a short rest, and no breath like the last; harder work, deeper and quicker"""
        rate, deep = self.air.to([QUIET + (HARD - QUIET) * min(1.0, 1.6 * work), 1 + 1.6 * min(1.0, 1.6 * work)], dt)
        self.phase += dt * rate / 60 * self.uneven[0]
        if self.phase >= 1:
            self.phase -= 1
            self.uneven = tuple(1 + self.dice.uniform(-0.13, 0.13) for _ in range(2))
        p = self.phase
        self.breath = float(deep * self.uneven[1] * (smooth(p / BREATH_IN) if p < BREATH_IN else 1 - smooth((p - BREATH_IN) / (0.94 - BREATH_IN))))

    def hips(self, R, P, dt, calm, w):
        """the weight goes to one leg, stays a while, and goes to the other"""
        self.wait -= dt
        if self.wait <= 0 and calm > 0.9:
            self.wait = self.dice.uniform(*SHIFT_EVERY)
            sign = -np.sign(self.goal[0]) if self.goal[0] and self.dice.random() < 0.75 else self.dice.choice([-1.0, 1.0])
            self.goal = np.array([sign * self.dice.uniform(*SHIFT), self.dice.uniform(-0.004, 0.006)])
        x = self.side.to(self.goal * calm, dt)
        Y = yaw(heading(R[HIPS]))
        moved = Y @ (np.array([x[0], 0.0, x[1]]) + np.array([w[2], 0.0, w[3]]) * SWAY * calm)
        if np.abs(moved).max() < 1e-7:
            return np.zeros(3)
        R[HIPS] = Y @ rot(AHEAD * -x[0] * TILT) @ Y.T @ R[HIPS]
        R[SPINE] = Y @ rot(AHEAD * -x[0] * TILT * 0.4) @ Y.T @ R[SPINE]
        need = 0.0  # low enough for both legs
        for k, (l, _, a, _) in enumerate(LEGS):
            d = P[HIPS] + moved + R[HIPS] @ (self.rig.rest[l] - self.rig.rest[HIPS]) - P[a]
            need = max(need, d[1] - math.sqrt(max((0.9988 * self.rig.leg[k]) ** 2 - d[0] ** 2 - d[2] ** 2, 0.04)))
        moved[1] -= need
        return moved

    def legs(self, R0, P0, R, P):
        """hips that move take the thighs along; the feet stay where they are"""
        for k, (h, n, a, _) in enumerate(LEGS):
            H, A = P[h], P0[a]
            u0, v0, n0 = P0[n] - P0[h], P0[a] - P0[n], unit(P0[a] - P0[h])
            d = A - H
            m = unit(d)
            pole = arc(n0, m) @ (u0 - n0 * (u0 @ n0)) + R0[h] @ AHEAD * 0.02  # a knee that bends further bends forwards
            K, A = bend(H, d, min(length(d), 0.99995 * self.rig.leg[k]), pole, self.rig.thigh[k], self.rig.shin[k])
            R[h], R[n] = arc(unit(u0), unit(K - H)) @ R0[h], arc(unit(v0), unit(A - K)) @ R0[n]
            R[self.rig.kids(a)] = R0[self.rig.kids(a)]

    def hands(self, R, dt, calm):
        """fingers that do nothing are a little bent, and never quite still"""
        if not self.fingers:
            return
        wander = np.array([w.step(dt) for w in self.fingers])
        a = (self.curl * (0.35 + 0.65 * calm) * (1 + 0.30 * wander))[self.finger] * self.bent
        x, y, z = np.moveaxis(R[self.finger_bones], 2, 0)
        c, s = np.cos(a)[:, None], np.sin(a)[:, None]
        R[self.finger_bones] = np.stack((x * c + y * s, y * c - x * s, z), 2)

    def look(self, R, h, dt, alert, free):
        """the eyes jump there, the head follows and does most of it in the end, unless a hand is at the face"""
        rig = self.rig
        self.stare = max(0.0, self.stare - dt)
        at = self.touched if self.stare > 0 else self.at
        want, P = np.zeros(2), rig.joints(R, h)
        free = min(free, float(freedom(self.marks, R, P)))
        free = float(self.free.to(free, dt, None if free < self.free.x else 6.0))  # still in time, and without haste when the hand has gone
        if at is not None and alert > 0:
            d = R[HEAD].T @ (np.asarray(at, float) - P[HEAD] - R[HEAD] @ self.between)
            a = math.atan2(d[0], d[2])
            if length(d) > 0.05 and (abs(a) < 2.4 or self.stare > 0):  # nobody turns the head to what is behind the back
                want = np.array([a, math.atan2(d[1], math.hypot(d[0], d[2]))]) * alert
        far, most = np.clip(want * SHARE, -HEAD_MOST, HEAD_MOST) - self.aim, (HEAD_HASTE if self.stare > 0 else HEAD_CALM) * dt
        self.aim = self.aim + far * min(1.0, most / max(length(far), 1e-9))
        turn = self.head.to(self.aim, dt) * free
        left = self.eyes.to(np.clip(want - turn, -EYE_MOST, EYE_MOST), dt)
        if np.abs(turn).max() > 1e-6:
            C = R[HEAD].copy()
            way = lambda v: C @ rot(UP * v[0]) @ rot(np.array([-v[1], 0.0, 0.0])) @ C.T
            R[NECK] = way(turn * 0.45) @ R[NECK]
            R[rig.kids(HEAD)] = way(turn) @ R[rig.kids(HEAD)]
        for e in self.eye:
            if e is not None:
                R[e] = R[HEAD] @ rot(UP * left[0]) @ rot(np.array([-left[1], 0.0, 0.0])) @ R[HEAD].T @ R[e]
