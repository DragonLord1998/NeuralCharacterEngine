"""The body under somebody's hands: from the pose and speed it has now until it stands quietly again, or lies on the floor.

A push makes it work out how the joints have to pull so that it keeps its balance: first with ankles, hips and arms, then with a step
to where the weight is falling. A push that is too hard throws it down, and it falls softly.

Lengths, times and forces are those of a person of 1.65 m and 60 kg, see rig.py."""

import numpy as np
import mujoco

from .body import ARMED, BONES, BOXES, EVERY, FEET, G, KNEES, ON, PART, PARTS, STEP, THIGHS, Balance, mat2quat
from .rig import ARMS, LEGS
from .turns import UP, cross, heading, length, level, rot, turn_of, turned, unit, vectors, yaw

STAND, LIFT, FALL = "stand", "lift", "fall"
TUNE = dict(
    com=142, tall=22.03, pelvis=12.58, pelvis_k=109, chest=42.9, chest_k=108, swing=4.258, land=43.24, swing_k=316.3, sole=0.3349, foot_k=296.1,  # how much each wish counts, and how firmly it is followed
    hold=2.05, swing_hold=1.809, hand=0.04327, high=0.03685,  # how the weight is shifted standing and on one foot; how far one thinks ahead while being pushed
    quick=0.265, slow=0.29, miss=9.769, past=0.9791, sure=0.02647, home=0.2301, load=0.1158, over=0.1006, haste=0.3529, late=0.3755, early=-0.002599,  # which step is taken
    give=0.1008, arms=1.68, arm_out=0.5384,
)  # fmt: skip
T = TUNE
# when nothing hurries any more: less eager, but feet and weight go exactly where they should
CALM = dict(com=95.4, tall=11.5, pelvis=24.6, pelvis_k=107, chest=29.8, chest_k=83, swing=7.85, land=21.1, swing_k=696, sole=0.66, foot_k=259)
CALM |= dict(hold=1.3, swing_hold=1.3)
SPRING, HARDEST = 340.0, 130.0  # how a hand pulls: N per metre, and at most N
SOLE = np.array([1.0, 0.4])  # to the side a foot carries less far than ahead
# where a foot can land, seen from the ankle of the other one: to its side, ahead. Beyond the other leg only in front of it or behind it
PLACES = np.array(
    [(a, b) for a in np.arange(-0.36, 0.56, 0.03) for b in np.arange(-0.51, 0.64, 0.03) if a >= 0.13 or a <= -0.08 and abs(b + 0.02) >= 0.19]
)
QUICK = 5.0  # radians a second: no faster arms and legs are drawn in during a fall
SHOVE = 0.15  # seconds the shortest touch lasts
FIRST = 5.0  # left alone and slow, bringing the weight back over the feet counts this many times as much, before the usual pose
SAFE = 0.035  # metres from the edge of the feet to where the weight should be
LOOK = 24  # steps of the physics from one look at the things around to the next
SOON, REACH = 0.15, 1.2  # what can be reached so many seconds later counts as well; metres further away nothing matters
WALL, BEFORE = 1.5, 0.5  # metres: what is higher is a wall, and is taken before furniture that is so much closer
SOLID = 0.5  # metres that a wall is thick for somebody who is thrown against it
HANGS, KNEELS = 0.36, 0.12  # metres: somebody whose hips or chest are still higher lies on something, unless the knees are down on the floor
BESIDE = 0.25  # metres from a thing to the middle of somebody who lies beside it
DRAWN, LIFTED = 1.0, 4.0  # metres a second at which they slide off it; m/s2 that make them lighter while they do
SLIDES, STUCK = 3.0, 0.3  # seconds that this may take; after so many without coming away it goes to another side
SETTLED = 1.0  # seconds on the floor after which nobody is moved off anything any more, or it could go on and on at the edge of these limits
ENOUGH = 1.5  # seconds after the last touch of a hand, see `decide`
TIRED, SLOW = 2.5, 0.3  # seconds after a push from which on a perfect stand is not waited for, and metres a second, see `run`
LEANS, SOFTLY = 250.0, 0.12  # newtons with which furniture holds up somebody at most; seconds until that is believed
OFF, PUSHES = 300.0, 0.4  # newtons with which they push themselves off it at most, and for how many seconds after the last touch
ALONG = 0.5  # and so much of that along it, as far as hands do not slip
SHIN = 0.45  # metres: under what hangs higher than this a foot can be put
ROOM = 0.03  # metres that a foot keeps away from a thing beside it
BLOCKED = (10.0, 20.0)  # how bad it is to put a foot into a thing, and for each metre that it is in there
QUIET = 0.30  # seconds of standing still until the balance is found again; walk.py then puts the feet side by side


def hull(p):
    """the outline of points on the floor (x, z), counterclockwise"""
    p = sorted(map(tuple, p.tolist()))
    half = []
    for q in (p, p[::-1]):
        o = []
        for x, y in q:
            while len(o) > 1 and (o[-1][0] - o[-2][0]) * (y - o[-2][1]) - (o[-1][1] - o[-2][1]) * (x - o[-2][0]) <= 0:
                o.pop()
            o.append((x, y))
        half += o[:-1]
    return np.array(half)


def within(p, x):
    """the place of an outline closest to x, and how far x is outside of it (less than 0: inside)"""
    a, e = p, np.concatenate((p[1:], p[:1])) - p
    n = (e[:, ::-1] * [1, -1]) / np.sqrt((e * e).sum(1))[:, None]  # points out
    off = ((x - a) * n).sum(1)
    if off.max() <= 0:
        return x, float(off.max())
    t = np.clip(((x - a) * e).sum(1) / (e * e).sum(1), 0, 1)
    c = a + t[:, None] * e
    d = np.linalg.norm(c - x, axis=1)
    k = d.argmin()
    return c[k], float(d[k])


def around(things, p, near=2.2, most=BOXES):
    """walls and furniture close to a place: rows of x, y, z, width, height, depth, angle"""

    def far(b):
        c, k = np.cos(b[6]), np.sin(b[6])
        x, z = p[0] - b[0], p[2] - b[2]
        return np.hypot(max(0, abs(c * x - k * z) - b[3] / 2), max(0, abs(k * x + c * z) - b[5] / 2))

    return sorted((b for b in things if far(b) < near), key=far)[:most]


def in_reach(things, P, speed, sides):
    """What a body can bump into next: the closest things, and walls before furniture. P: where its parts are, points x 3; speed: metres a
    second. A thin wall would let somebody through who hits it hard, as whatever is deeper in it than half its width comes out on the other
    side. So it is made thicker behind, away from the body. sides: {number of a thing: axis, side on which the body is}, kept from one look
    to the next, until a part of the body has gone round to the other side"""
    if not len(things):
        return []
    c, s, half = np.cos(things[:, 6:]), np.sin(things[:, 6:]), things[:, None, 3:6] / 2
    x, y, z = (np.concatenate((P, P + speed * SOON))[:, k] - things[:, k : k + 1] for k in range(3))
    own = np.stack((c * x - s * z, y, s * x + c * z), 2)  # things x points x 3, in the axes of each thing
    off = abs(own) - half
    far = np.sqrt((np.maximum(off, 0.0) ** 2).sum(2)).min(1)
    out = []
    for i in np.argsort(far - BEFORE * (things[:, 4] > WALL), kind="stable")[:BOXES]:
        if far[i] > REACH:
            continue
        row, q, o = things[i].copy(), own[i, : len(P)], off[i, : len(P)]
        if i in sides:
            axis, side = sides[i]
            if ((q[:, axis] * side < 0) & (np.delete(o, axis, 1) > 0).any(1)).any():
                del sides[i]
        else:
            axis = int(o.min(0).argmax())
            side = np.sign(q[0, axis])
            if o[:, axis].min() > -half[i, 0, axis] and (q[:, axis] * side > 0).all():
                sides[i] = axis, side
        row = thicker(row, *sides[i]) if i in sides else row
        if row[1] - row[4] / 2 < 0.03:  # what stands on the floor goes on below it, or it would push toes down that are under its edge
            row = row + [0, -SOLID / 2, 0, 0, SOLID, 0, 0]
        out.append(row)
    return out


def thicker(row, axis, side):
    """a thing that is at least SOLID thick. side: on which somebody is, who has to notice nothing of it"""
    if row[3 + axis] < SOLID:
        c, s, back = np.cos(row[6]), np.sin(row[6]), 0.5 * side * (row[3 + axis] - SOLID)
        row = row + [*((c * back, 0.0, -s * back), (0.0, back, 0.0), (s * back, 0.0, c * back))[axis], 0, 0, 0, 0]
        row[3 + axis] = SOLID
    return row


def walls_solid(things, P):
    """The same things, but nobody comes out behind a thin wall who is on this side of it with all of these points"""
    out = []
    for row in things:
        if row[4] > WALL:
            c, s = np.cos(row[6]), np.sin(row[6])
            x, z = P[:, 0] - row[0], P[:, 2] - row[2]
            own = {0: c * x - s * z, 2: s * x + c * z}
            axis = max(own, key=lambda k: abs(own[k]).min() - row[3 + k] / 2)
            if (np.sign(own[axis]) == np.sign(own[axis][0])).all():
                row = thicker(row, axis, np.sign(own[axis][0]))
        out.append(row)
    return out


class Living:
    def __init__(self, body):
        self.B, rig = body, body.rig
        self.rig, self.C = rig, Balance(body)
        self.on, self.grip, self.gives, self.hits, self.things = False, None, False, {}, np.zeros((0, 7))
        self.floor, self.rests, self.broken, self.hit = False, 0.0, False, 0.0
        d, self.m = body.data, body.model
        self.d = d
        body.set(rig.stand, rig.base)
        self.c0 = d.subtree_com[1].copy()
        self.ankle = np.array([d.xpos[k + 1] for k in FEET])
        self.home = self.ankle - level(self.ankle.mean(0))  # where the feet are, seen from the middle between them
        self.lean = level(self.c0 - self.ankle.mean(0))
        self.stood = d.qpos.copy()
        self.flat = np.array([d.xmat[k + 1].reshape(3, 3).copy() for k in FEET])
        self.trunk = {k: d.xmat[k + 1].reshape(3, 3).copy() for k in (0, 2)}
        self.upper = {k: d.xmat[ON[k] + 1].reshape(3, 3).copy() for a in ARMED for k in a[:2]}
        # the legs go where feet, hips and weight need them; only what a knee, a hip or an ankle cannot do is held firmly (x: bend, y: twist, z: sideways)
        self.pose, self.firm = np.ones((len(PARTS) - 1, 3)), np.repeat(self.C.k[::3, None], 3, 1)
        self.stiff = np.zeros((len(PARTS) - 1, 3), bool)
        self.stiff[:4] = True
        for hip, knee, foot in zip(THIGHS, KNEES, FEET):
            for k, weight, firm in ((hip, (0.06, 0.6, 0.06), 60), (knee, (0.06, 6, 6), 200), (foot, (0.06, 0.4, 0.06), 60)):
                self.pose[k - 1], self.firm[k - 1] = weight, firm
            self.stiff[knee - 1, 1:] = self.stiff[foot - 1, 1:] = self.stiff[hip - 1, 1] = True
        self.stiff = self.stiff.ravel()
        self.wide = float(abs(self.home[0][0] - self.home[1][0]))
        self.long = float(rig.leg.mean())
        body.set(self.curled(), rig.base)
        self.tucked = d.qpos.copy()
        body.set(self.flat_down(), rig.base)
        self.prone = d.qpos.copy()
        up = np.maximum(rig.up, 0)
        self.usual = np.einsum("kba,kbc->kac", rig.stand[up], rig.stand)  # how each bone lies in the one before it

    def curled(self):
        """how somebody falls: knees, hips and elbows bent, the head held up"""
        R = self.rig.stand.copy()

        def turn(bones, *v):
            R[bones] = rot(np.array(v, float)) @ R[bones]

        for l in LEGS:
            turn(list(l[:3]), -0.7, 0, 0)
            turn(list(l[1:3]), 1.2, 0, 0)
        turn([3, 4], 0.35, 0, 0)
        for a, side in zip(ARMS, (1, -1)):
            turn(list(a[1:]), -0.6, 0, 0.25 * side)
            turn(list(a[2:]), -0.9, 0, 0)
        return R

    def flat_down(self):
        """lying on the belly: legs beside each other, hands beside the shoulders, ready to push up"""
        R = self.rig.stand.copy()
        for l in LEGS:
            R[list(l[1:3])] = rot(np.array([0.25, 0.0, 0.0])) @ R[list(l[1:3])]
            R[l[2]] = rot(np.array([0.9, 0.0, 0.0])) @ R[l[2]]
        for a, side in zip(ARMS, (1, -1)):
            R[a[1]] = rot(np.array([0.0, 0.0, -0.8 * side]))
            R[list(a[2:])] = np.stack(([0.0, side, 0.0], [0.0, 0.0, -1.0], [-side, 0.0, 0.0]), 1)  # fingers up, palms ahead
        return R

    # ---- beginning and end ----
    def begin(self, last, before, tick):
        """from whatever the body is doing now, speed and all. last, before: turns and hips now and `tick` seconds ago"""
        (R, h), (R1, h1) = last, before
        dt = max(tick, 1e-3)
        w = np.clip(vectors(R @ R1.transpose(0, 2, 1)) / dt, -8, 8)
        d = self.d
        mujoco.mj_resetData(self.m, d)
        self.B.set(R, h, w, np.clip((h - h1) / dt, -2, 2))
        self.out = 0.0  # how far the weight is outside of the feet
        self.trim = np.zeros(2)  # what the aim has to be moved by so that the weight really gets there
        self.on, self.phase, self.t, self.calm = True, STAND, 0.0, 0.0
        self.psi = heading(d.xmat[1].reshape(3, 3))
        self.gives, self.held = False, 0.0
        self.hits, self.pressed, self.propped, self.w = {}, np.zeros(3), np.zeros(3), 3.1
        self.C.given[:] = 0
        self.swing, self.since, self.k, self.steps, self.ease = None, 1.0, 0, 0, False
        self.feet = [1.0, 1.0]
        self.arms = np.zeros(2)
        self.C.last = None
        self.near, self.alone = None, 0.0
        self.tall = float(d.subtree_com[1][1])
        d.qvel[:] = np.clip(d.qvel, -12, 12)
        self.B.loosen()
        up = np.maximum(self.rig.up, 0)
        self.own0 = np.einsum("kba,kbc->kac", R[up], R)
        self.way, self.own = vectors(self.usual @ self.own0.transpose(0, 2, 1)), None
        self.spare = self.gone = self.rests = self.hit = 0.0
        self.landed = self.down = 0.0  # seconds since it came down, and that its trunk has been at rest
        self.floor = self.broken = False
        self.slid, self.stuck, self.side, self.tried = 0.0, 0.0, None, {}  # when it has to come off something it hangs over
        self.sides = {}
        # has it stumbled against a thing, for how long can it still push itself off, and which way is that
        self.touched, self.beside, self.away = False, 0.0, np.zeros(3)
        self.look_around()

    def look_around(self):
        """somebody who stumbles on or slides comes to other things than those that were near at first"""
        d = self.d
        self.close = in_reach(self.things, d.xpos[1:], d.qvel[:3], self.sides)
        self.B.surround(self.close)

    def push(self, part, at, force):
        """a hand: which part, where on it (in its axes), how hard (N, in the room). None: let go"""
        if force is None:
            self.hits.pop(part, None)
        else:
            self.hits[part] = (np.asarray(at, float), np.asarray(force, float), None, self.hits.get(part, (0, 0, 0, 0.0))[3])

    def take(self, part, at):
        """a hand takes hold of this point of a part, given in its axes"""
        at = np.asarray(at, float) * min(1.0, 0.45 / max(np.linalg.norm(at), 1e-6))
        self.hits.clear()
        self.grip, self.gives = (part, at), False
        self.drag(self.d.xpos[part + 1] + self.d.xmat[part + 1].reshape(3, 3) @ at)

    def drag(self, to):
        """the hand is now at `to`: the further it goes, the harder it pulls"""
        if self.grip:
            part, at = self.grip
            mid = level(self.d.xpos[1])
            to = mid + np.clip(np.asarray(to, float) - mid, [-1.5, 0.05, -1.5], [1.5, 2.2, 1.5])
            self.hits[part] = (at, np.zeros(3), to, self.hits.get(part, (0, 0, 0, 0.0))[3])

    def drop(self, at_once=False):
        """the hand lets go. A shove whose messages came all together still lasts its moment"""
        self.grip = None
        self.hits = {} if at_once else {k: h for k, h in self.hits.items() if h[3] < SHOVE}
        self.gives = bool(self.hits)

    def stop(self):
        self.on = False
        self.drop(True)
        self.C.effort[:] = 0

    def hands(self):
        """what the hands do to the body now"""
        d = self.d
        d.xfrc_applied[:] = 0
        self.C.given[:] = 0
        self.pressed, self.held = np.zeros(3), 0.0  # N, counted longer the longer somebody holds on
        for part, (at, force, to, held) in list(self.hits.items()):
            k = part + 1
            R = d.xmat[k].reshape(3, 3)
            p = d.xpos[k] + R @ at
            if to is not None:
                v = d.cvel[k]
                v = v[3:] + cross(v[:3], p - d.subtree_com[1])
                force = SPRING * (to - p) - 2 * np.sqrt(SPRING * 6) * v
                force = force * min(1.0, HARDEST / max(1.0, np.linalg.norm(force)))
            held += STEP * EVERY
            self.held = max(self.held, held)
            if self.gives and held > SHOVE:
                del self.hits[part]
                continue
            self.hits[part] = (at, force, to, held)
            d.xfrc_applied[k, :3] = force
            d.xfrc_applied[k, 3:] = cross(p - d.xipos[k], force)
            mujoco.mj_applyFT(self.m, d, force, np.zeros(3), p, k, self.C.given)
            self.pressed += force * min(1.0, (T["hand"] + 0.5 * held) * self.w)
        self.lean_on()

    def lean_on(self):
        """Whoever has stumbled against furniture is held up by it: by all that pushes from outside, less what the floor does. And with their
        hands they push themselves off it, until their weight is over their feet again"""
        d, (parts, away) = self.d, self.B.against() if self.phase != FALL else ([], None)
        now = np.zeros(3)
        if parts and hasattr(d, "qfrc_constraint"):  # a page may still have an older js/python/mujoco for some minutes: then only the hands help
            now = np.clip((d.qfrc_constraint[:3] - self.C.force.sum(0)) * [1, 0, 1], -LEANS, LEANS)
        self.propped += (now - self.propped) * (1 - np.exp(-STEP * EVERY / SOFTLY))
        self.beside = PUSHES if parts else max(0.0, self.beside - STEP * EVERY)
        if parts:
            self.touched = True
            self.away = unit(away, self.away)
            for k in parts:  # where it touches: taken as a push at the hips, it made them tip over against a turn that was not there
                mujoco.mj_applyFT(self.m, d, self.propped / len(parts), np.zeros(3), d.xipos[k + 1], k + 1, self.C.given)
            self.pressed = self.pressed + self.propped
        if self.beside and self.phase != FALL and not self.hits:
            c, chest = d.subtree_com[1], PART["chest"] + 1
            out = level(c - 0.5 * (d.xpos[FEET[0] + 1] + d.xpos[FEET[1] + 1]) - self.lean)
            if length(out) > 0.05:
                force = -self.B.total * (1.25 * self.w**2 * out + 2.0 * level(d.qvel[:3]))
                off = max(0.0, float(force @ self.away))  # hands push away from a thing, and only so much along it
                along = force - (force @ self.away) * self.away
                force = off * self.away + along * min(1.0, ALONG * off / max(length(along), 1e-6))
                force *= min(1.0, OFF / max(length(force), 1e-6))
                d.xfrc_applied[chest, :3] = force
                mujoco.mj_applyFT(self.m, d, force, np.zeros(3), d.xipos[chest], chest, self.C.given)
                self.pressed = self.pressed + force

    def foot(self, s):
        k = FEET[s] + 1
        return self.d.xpos[k].copy(), self.d.xmat[k].reshape(3, 3).copy()

    # ---- where the weight is falling ----
    def weight(self):
        d, n = self.d, self.C.n
        J = np.zeros((3, n))
        mujoco.mj_jacSubtreeCom(self.m, d, J, 1)
        c = d.subtree_com[1]
        v = J @ d.qvel
        w = self.w = np.sqrt(G / max(c[1], 0.4))
        # a hand that goes on pushing moves the place over which one has to stand
        return c, v, J, w, (c + v / w + self.pressed / (self.B.total * w * w))[[0, 2]]

    def under(self, feet, brim=False):
        return hull(np.concatenate([self.C.soles(s, brim)[:, [0, 2]] for s in feet]))

    def shut(self, s, ankle):
        """how deep foot s would be in the things around, metres, at each of the PLACES beside this ankle"""
        low = [b for b in self.close if b[1] - b[4] / 2 < SHIN and b[1] + b[4] / 2 > 0.03]
        if not low:
            return np.zeros(len(PLACES))
        M = yaw(self.psi)
        out = np.array([1 if s == 0 else -1, 1])
        foot = (self.B.brim[s] @ (M @ self.flat[s]).T)[:, [0, 2]]
        at = (PLACES * out) @ M[[0, 2]][:, [0, 2]].T + ankle[[0, 2]]
        x, _, z, wide, _, thick, turn = np.array(low).T
        p = at[:, None, None] + foot[:, None] - np.stack((x, z), 1)  # places x points x things x 2
        c, k = np.cos(turn), np.sin(turn)
        deep = np.minimum(wide / 2 - abs(c * p[..., 0] - k * p[..., 1]), thick / 2 - abs(k * p[..., 0] + c * p[..., 1]))
        return np.maximum(0.0, deep.max((1, 2)) + ROOM)

    def plan(self, s, x, w, time, only=None):
        """where foot s should come down after so many seconds. All places within reach are compared: the weight should then lie between
        both feet, and the feet not far from how they stand. -> how bad the best one is, the place, and the way there: straight (0),
        round the other leg in front of it (1) or behind it (-1). only: no other way than this"""
        o = 1 - s
        shut = self.shut(s, self.d.xpos[FEET[o] + 1])
        lands = []  # where one will have to stand then, if the hand goes on, and if it lets go. The longer it holds the less one thinks of that
        for y, sure in ((x, 1.0), (x - self.pressed[[0, 2]] / (self.B.total * w * w), np.exp(-self.held / 0.4))) if self.hits else ((x, 1.0),):
            p, _ = within(self.under([o]), y)
            lands.append((p + (y - p) * np.exp(w * time), sure))
        mid = lambda k: self.C.soles(k)[:, [0, 2]].mean(0)
        stay, ankle = mid(o), self.d.xpos[FEET[o] + 1][[0, 2]]
        c, k = np.cos(self.psi), np.sin(self.psi)
        out = 1 if s == 0 else -1
        own = np.array([[c * out, -k * out], [k, c]])  # to the body's own directions: to the side of this foot, ahead
        foot = own @ (mid(s) - self.d.xpos[FEET[s] + 1][[0, 2]]) * [0, 1]
        gap = PLACES + foot - own @ (stay - ankle)  # from the middle of one sole to the middle of the other
        gap = gap * SOLE
        off = 0.0
        for land, sure in lands:  # how far the weight will be from the line between both
            q = own @ (land - stay) * SOLE  # one steps past that place, to have something to brake with
            t = np.clip((gap @ q) / (gap**2).sum(1), 0, T["past"])
            off = np.maximum(off, sure * np.linalg.norm(gap * t[:, None] - q, axis=1))
        g = self.swing
        start = own @ ((g["at"] if g else self.d.xpos[FEET[s] + 1])[[0, 2]] - ankle)
        far = np.linalg.norm(PLACES - start, axis=1) / (g["T"] if g else time)
        beyond, ahead = PLACES[:, 0] < 0, np.where(PLACES[:, 1] > 0, 1, -1)
        if start[0] > 0:
            way, able = np.where(beyond, ahead, 0), True
        else:  # the legs are crossed already
            side = 1 if start[1] > 0 else -1
            way, able = np.where(beyond, 0, side), ~beyond | (ahead == side)
        cost = T["miss"] * np.maximum(0.0, off - T["sure"]) + T["home"] * np.linalg.norm(PLACES - [self.wide, 0.0], axis=1) + T["over"] * beyond
        cost += np.where(shut > 0, BLOCKED[0] + BLOCKED[1] * shut, 0.0)
        cost += np.where(able & (True if only is None else way == only), 0.0, 1e3)
        cost += T["haste"] * np.maximum(0.0, far - 1.6) + T["late"] * (0.35 - time)
        i = int(cost.argmin())
        return float(cost[i]), ankle + own.T @ PLACES[i], int(way[i])

    def lift(self, s, to, time):
        at, R = self.foot(s)
        self.phase, self.t = LIFT, 0.0
        self.steps += 1
        self.swing = dict(foot=s, at=at, R=R, to=np.array([to[0], self.ankle[s][1], to[1]]), T=time, high=T["high"], over=0)
        self.feet[s] = 0.0

    def decide(self, x, w, v):
        """is it time for a step?"""
        out = within(self.under([0, 1]), x)[1]
        self.out = out
        self.alone = 0.0 if self.hits else self.alone + STEP * EVERY
        speed = np.hypot(v[0], v[2])
        self.ease = self.alone > 0.5 and speed < 0.3
        # beside furniture there may be no room for the foot that would make it perfect: after a while, standing somehow is good enough
        enough = self.touched and self.alone > ENOUGH
        if self.alone > 0.8 and speed < 0.3 and within(self.under([0, 1], True), x)[1] < (0.02 if enough else 0.002):
            pass  # nobody touches the body and it is slow: the whole soles are enough
        elif out > -T["early"] and out > 0.6 * -T["early"] * (self.since < 0.3) and self.since > 0.03:
            best = None
            for s in (0, 1):
                load = self.C.force[s][1] / max(1.0, self.C.force[:, 1].sum())
                for time in np.linspace(T["quick"], T["slow"], 3):
                    cost, to, over = self.plan(s, x, w, time)
                    cost += T["load"] * load
                    if best is None or cost < best[0]:
                        best = cost, s, to, time, over
            self.lift(*best[1:4])
            self.swing["over"] = best[4]
            return
        quiet = (speed < 0.06 and out < -0.01 or speed < 0.02 and out < 0 or enough and speed < 0.15 and out < 0.02) and not self.hits
        self.calm = self.calm + STEP * EVERY if quiet else 0.0

    def inside(self, p):
        """with one foot before the other the usual place for the weight is at the edge of the feet: from there towards the middle until it is safe"""
        feet = self.under([0, 1])
        middle = 0.5 * (self.C.soles(0).mean(0) + self.C.soles(1).mean(0))
        ways = [p + (middle - p) * u for u in np.linspace(0, 1, 6)]
        out = [within(feet, q[[0, 2]])[1] for q in ways]
        return next((q for q, o in zip(ways, out) if o < -SAFE), ways[int(np.argmin(out))])

    # ---- one round of orders ----
    def orders(self, dt):
        d, C, n = self.d, self.C, self.C.n
        c, v, Jc, w, x = self.weight()
        self.t += dt
        self.since += dt
        P = [d.xpos[k + 1] for k in FEET]
        middle = 0.5 * (P[0] + P[1])
        M = yaw(self.psi)
        goal = middle + M @ self.lean
        if self.phase == STAND:
            self.decide(x, w, v)
            if self.ease:
                goal = self.inside(goal)
        if self.phase == LIFT:
            goal = self.stepping(x, w)
        # as tall as the legs allow, with soft knees
        hips = [d.xpos[k + 1] for k in THIGHS]
        away = [np.linalg.norm(level(hips[s] - P[s])) for s in (0, 1) if self.feet[s] > 0]
        if self.phase == LIFT and self.t > 0.3 * self.swing["T"]:  # low enough for the foot in the air to reach the floor
            hip = level(hips[self.swing["foot"]] + v * max(0.0, self.swing["T"] - self.t))
            away.append(np.linalg.norm(hip - level(self.swing["to"])))
        reach = min(np.sqrt(max((0.988 * self.long) ** 2 - a * a, 0.3)) for a in away)
        self.tall += np.clip(self.c0[1] - (self.long - reach) - self.tall, -0.8 * dt, 0.5 * dt)
        g = np.array([goal[0], goal[2]])
        slow = self.calm > 0
        if slow and self.near is not None:  # the weight is shifted without haste, or it would go too far
            g = self.near + (g - self.near) * min(1.0, 0.3 * dt / max(1e-9, np.linalg.norm(g - self.near)))
        self.near = g if slow else None
        feet = [s for s in (0, 1) if self.feet[s] > 0]
        ease = self.ease and self.phase == STAND and not slow
        calm = slow or ease
        N = CALM if calm else T
        hold = N["hold"] if len(feet) > 1 else N["swing_hold"]
        self.trim = np.clip(self.trim + 1.5 * dt * (g - x), -0.04, 0.04) if calm and not ease else np.zeros(2)
        press = within(self.under(feet, True), x + hold * (x - g - self.trim))[0]  # the floor only carries under the feet
        a = np.array(
            [
                w * w * (c[0] - press[0]) + self.pressed[0] / self.B.total,
                np.clip(40 * (self.tall - c[1]) - 13 * v[1], -5, 9),
                w * w * (c[2] - press[1]) + self.pressed[2] / self.B.total,
            ]
        )
        more = FIRST if ease else 1.0
        wishes = [(np.array([more * N["com"], N["tall"], more * N["com"]], float), Jc, a)]
        fall = np.clip((x - g) / 0.15, -1, 1)
        for part, heavy, k in ((0, N["pelvis"], N["pelvis_k"]), (2, N["chest"], N["chest_k"])):
            J, j = C.turn(part)
            R = d.xmat[part + 1].reshape(3, 3)
            wishes.append((np.full(3, float(heavy)), J, k * turn_of(M @ self.trunk[part] @ R.T) - 1.8 * np.sqrt(k) * (J @ d.qvel) - j))
        dq = np.zeros(n)
        mujoco.mj_differentiatePos(self.m, dq, 1.0, d.qpos, self.aim(M, fall, dt))
        want, weight, firm = dq[6:].reshape(-1, 3), self.pose.copy(), self.firm
        for k in KNEES:  # a knee never bends backwards
            i = 3 + 4 * k
            bent = 2 * d.qpos[i + 1] * np.sign(d.qpos[i])
            want[k - 1, 0] = 0.15 - bent
            if bent < 0.08:
                weight[k - 1, 0] = 6.0
        for arm in ARMED:  # an arm that is held gives way
            if any(k in self.hits for k in arm):
                firm = firm.copy()
                firm[[k - 1 for k in arm]] *= T["give"]
                weight[[k - 1 for k in arm]] *= T["give"]
        turn = d.qvel[6:].reshape(-1, 3)
        wishes.append((weight.ravel(), np.eye(n)[6:], (firm * want - 1.9 * np.sqrt(firm) * turn).ravel()))
        for s in (0, 1):
            k = FEET[s]
            J, j = C.point(k, d.xpos[k + 1])
            Jr, jr = C.turn(k)
            if self.phase == LIFT and self.swing["foot"] == s:
                p, dp, ddp, R = self.path()
                a = N["swing_k"] * (p - d.xpos[k + 1]) + 1.9 * np.sqrt(N["swing_k"]) * (dp - J @ d.qvel) + ddp
                wishes.append((np.array([N["swing"], N["land"], N["swing"]], float), J, a * min(1.0, 70 / max(1.0, np.linalg.norm(a))) - j))
                a = 250 * turn_of(R @ d.xmat[k + 1].reshape(3, 3).T) - 30 * (Jr @ d.qvel)
                wishes.append((np.full(3, float(N["sole"])), Jr, a * min(1.0, 250 / max(1.0, np.linalg.norm(a))) - jr))
            else:
                wishes.append((np.full(3, 600.0), J, -25 * (J @ d.qvel) - j))
                R = d.xmat[k + 1].reshape(3, 3)
                up = R @ self.flat[s].T[:, 1]  # flat on the floor
                wishes.append((np.full(3, 200.0), Jr, N["foot_k"] * cross(up, UP) - 1.6 * np.sqrt(N["foot_k"]) * (Jr @ d.qvel) - jr))
        d.qfrc_applied[6:] = C.solve(wishes, self.feet)

    def aim(self, M, fall, dt):
        """the pose one would like: standing as always, and the arms away from the body against the fall, elbows bent"""
        side = float((M.T @ [fall[0], 0.0, fall[1]])[0])  # to the left
        want = T["arms"] * np.hypot(*fall) - 0.35 + 0.3 * np.array([-side, side])  # the arm on the far side goes higher
        want = np.clip(want, 0, 1)
        self.arms += (want - self.arms) * (1 - np.exp(-dt / np.where(want > self.arms, 0.12, 0.45)))
        q = self.stood.copy()
        for s, (shoulder, elbow, _) in enumerate(ARMED):
            out = 1 if s == 0 else -1
            for k, v in ((shoulder, (-0.35 * self.arms[s], 0.0, out * T["arm_out"] * self.arms[s])), (elbow, (-0.7 * self.arms[s], 0.0, 0.0))):
                i = 3 + 4 * k
                up = self.upper[k]  # how the part before it stands in the room when the body stands still
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, q[i : i + 4])
                q[i : i + 4] = mat2quat(up.T @ rot(np.array(v)) @ up @ R.reshape(3, 3))
        q[:7] = self.d.qpos[:7]
        return q

    def path(self):
        """the foot in the air: place, speed, push and turn"""
        g, t = self.swing, self.t
        u = min(t / g["T"], 1.0)
        e, de, dde = u**3 * (10 - 15 * u + 6 * u * u), 30 * u * u * (1 - u) ** 2, 60 * u * (1 - u) * (1 - 2 * u)
        b, db, ddb = 16 * u * u * (1 - u) ** 2, 32 * u * (1 - u) * (1 - 2 * u) / g["T"], 32 * (1 - 6 * u + 6 * u * u) / g["T"] ** 2
        way = g["to"] - g["at"]
        side = np.array([0.0, g["high"], 0.0])
        if g["over"]:  # round the other leg, not through it
            side = side + yaw(self.psi) @ np.array([0.0, 0.0, 0.10 * g["over"]])
        p, dp, ddp = g["at"] + way * e + side * b, way * de / g["T"] + side * db, way * dde / g["T"] ** 2 + side * ddb
        late = t - 0.85 * g["T"]
        if late > 0:  # it is set down firmly, even where the floor is a little lower than expected
            p[1] -= 0.3 * late
            dp[1] -= 0.3
        R = yaw(self.psi) @ self.flat[g["foot"]]
        return p, dp, ddp, rot(turn_of(R @ g["R"].T) * e) @ g["R"]

    def stepping(self, x, w):
        g, s = self.swing, self.swing["foot"]
        left = g["T"] - self.t
        if left > 0.10:  # the place is corrected while the foot is on its way
            _, to, over = self.plan(s, x, w, left, None if self.t < 0.4 * g["T"] else g["over"])
            if over != g["over"]:
                g["over"], g["T"] = over, max(g["T"], 0.33) if over else g["T"]
            g["to"] = g["to"] + np.clip(np.array([to[0], self.ankle[s][1], to[1]]) - g["to"], -0.012, 0.012)
        low = self.C.soles(s)[:, 1].min() < 0.004
        if (self.t > 0.7 * g["T"] and low) or self.t > g["T"] + 0.25:
            self.phase, self.since, self.calm = STAND, 0.0, 0.0
            self.feet[s] = 1.0
            self.swing = None
        return self.d.xpos[FEET[1 - s] + 1]

    # ---- when it was too much ----
    def off(self, dt):
        """nobody stays hanging over a table or a chair: they slide down to where the floor is free. -> whether that is still going on"""
        d, chest = self.d, PART["chest"] + 1
        d.xfrc_applied[:] = 0
        knees = d.xpos[[k + 1 for k in KNEES]]
        if self.slid > SLIDES or self.landed > SETTLED or max(d.xpos[1][1], d.xpos[chest][1] - 0.15) < HANGS or knees[:, 1].max() < KNEELS:
            return False
        v = d.qvel[:3]
        self.slid += dt
        self.stuck = self.stuck + dt if self.side is not None and np.hypot(v[0], v[2]) < 0.2 else 0.0
        if self.side is None or self.stuck > STUCK:
            self.side, self.stuck = self.way_off(level(knees.mean(0) - d.xpos[1])), 0.0
        pull = 12 * (DRAWN * self.side - v)
        pull *= min(1.0, 9.0 / max(np.linalg.norm(pull), 1e-6))
        pull[1] = LIFTED
        for k, share in ((1, 0.4), (chest, 0.4), (PART["head"] + 1, 0.2)):  # the chin must not stay behind an edge
            d.xfrc_applied[k, :3] = share * self.B.total * pull
        return True

    def way_off(self, legs):
        """the direction in which the floor is free soonest, rather to the side on which the legs are, and another one each time"""
        at, best = level(self.d.xpos[1]), None
        for i, a in enumerate(np.arange(16) * np.pi / 8):
            u = np.array([np.sin(a), 0.0, np.cos(a)])
            P = at + np.arange(0.1, 1.6, 0.1)[:, None] * u
            free = np.ones(len(P), bool)
            for x, y, z, w, h, t, turn in self.things:
                if y + h / 2 > 0.1 and y - h / 2 < 1.0:
                    c, s = np.cos(turn), np.sin(turn)
                    q, r = P[:, 0] - x, P[:, 2] - z
                    free &= (abs(c * q - s * r) > w / 2 + BESIDE) | (abs(s * q + c * r) > t / 2 + BESIDE)
            far = 0.1 * free.argmax() if free.any() else 3.0
            cost = far - 0.5 * float(u @ legs) + 3.0 * self.tried.get(i, 0)
            if best is None or cost < best[0]:
                best = cost, i, u
        self.tried[best[1]] = self.tried.get(best[1], 0) + 1
        return best[2]

    def lost(self):
        """too far gone to catch it"""
        d = self.d
        up = min(d.xmat[1][4], d.xmat[PART["chest"] + 1][4])  # how upright hips and chest are
        return d.subtree_com[1][1] < 0.66 * self.c0[1] or up < 0.45

    def tumble(self, dt):
        """falling: no more strength than it takes to land softly, knees and elbows bent, the head held up"""
        self.t += dt
        d, n = self.d, self.C.n
        dq = np.zeros(n)
        q = (self.prone if self.t > 0.9 and d.xmat[PART["chest"] + 1][5] < -0.5 else self.tucked).copy()
        q[:7] = d.qpos[:7]
        mujoco.mj_differentiatePos(self.m, dq, 1.0, d.qpos, q)
        soft = np.where(self.stiff, 150.0, 30.0)  # back, neck and the sides of knees and elbows do not give way
        turn = d.qvel[6:]
        want = 0.5 * np.sqrt(soft) * dq[6:]
        want *= np.repeat(np.minimum(1.0, QUICK / np.maximum(np.linalg.norm(want.reshape(-1, 3), axis=1), 1e-9)), 3)
        d.qfrc_applied[6:] = self.C.solve([(np.ones(n - 6), np.eye(n)[6:], 2.0 * np.sqrt(soft) * (want - turn))], (0, 0))
        if self.t > 0.6 and not self.hits and self.off(dt):
            self.t, self.calm = 0.6, 0.0  # still falling
        self.landed += dt * (self.t > 0.6)
        if self.t > 0.6 and (self.calm > 0.4 or self.t > 2.4) and not self.hits:
            self.floor = True
        slow = np.linalg.norm(d.qvel[:3]) < 0.10 and np.abs(turn).max() < 1.0
        rests = np.linalg.norm(d.qvel[:3]) < 0.15 and np.abs(d.qvel[3:12]).max() < 0.7  # hips, spine and chest
        self.down = self.down + dt if rests and self.t > 0.6 and not self.hits else 0.0
        self.calm = self.calm + dt if slow and not self.hits else 0.0

    def step(self):
        """one step of the physics"""
        d, m = self.d, self.m
        if self.k % LOOK == 0 and len(self.things):
            self.look_around()
        if self.k % EVERY == 0:
            self.hands()
            if self.phase != FALL and self.lost():
                self.phase, self.t, self.calm, self.C.force[:] = FALL, 0.0, 0.0, 0.0
            (self.tumble if self.phase == FALL else self.orders)(STEP * EVERY)
        mujoco.mj_step(m, d)
        self.k += 1

    # ---- for the engine ----
    def run(self, dt):
        """goes on by dt. -> turns of all bones of the rig, and the hips"""
        self.spare += dt
        keep = self.d.qpos.copy()
        while self.spare > STEP / 2 and not self.broken:
            self.step()
            self.spare -= STEP
            self.broken = not np.isfinite(self.d.qpos).all() or np.abs(self.d.qvel).max() > 90
        if self.broken:  # it stays as it was in the moment before and comes back from there
            mujoco.mj_resetData(self.m, self.d)
            self.d.qpos[:] = keep
            mujoco.mj_forward(self.m, self.d)
            self.look_around()
            self.spare, self.broken = 0.0, self.phase != FALL  # whoever falls goes on falling, from rest
        self.gone += dt
        # among furniture somebody could step and be pushed back for ten seconds: after a while the first slow moment on both feet is good enough
        tired = self.touched and not self.hits and self.gone > TIRED and np.linalg.norm(self.d.qvel[:3]) < SLOW
        if self.phase == STAND and (self.calm > QUIET or tired):
            self.rests += dt
        return self.now()

    def now(self):
        """turns of all bones of the rig, and where the hips are"""
        d, rig = self.d, self.rig
        u = min(1.0, self.gone / 0.7)
        if self.own is None:  # fingers and all other bones without a weight of their own go back to where they usually are
            own = turned(self.way * (u * u * (3 - 2 * u))) @ self.own0
            self.own = own if u == 1 else None
        else:
            own = self.own
        R = np.empty((len(rig.names), 3, 3))
        R[BONES] = d.xmat[1 : len(PARTS) + 1].reshape(-1, 3, 3)
        for j in self.free():
            R[j] = R[rig.up[j]] @ own[j]
        return R, d.xpos[1].copy()

    def free(self):
        """the bones without a weight of their own, from the trunk outwards"""
        if not hasattr(self, "others"):
            self.others = [j for j in range(len(self.rig.names)) if j not in set(BONES.tolist())]
        return self.others

    @property
    def over(self):
        """it stands firmly again, or lies on the floor and can get up, or the physics has failed"""
        return self.floor or self.rests > 0 or self.broken

    def spot(self):
        """where the body would have to stand for its feet to be where they are: x, z, angle"""
        P = 0.5 * (self.d.xpos[FEET[0] + 1] + self.d.xpos[FEET[1] + 1])
        p = P - yaw(self.psi) @ level(self.ankle.mean(0))
        return float(p[0]), float(p[2]), self.psi
