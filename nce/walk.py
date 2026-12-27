"""Take a character by the hand, and it comes along. The arm follows first, then shoulder and trunk lean, and when that is not enough
it takes steps: forwards, sideways, backwards, or it turns round. Let go, and it puts its feet side by side and stands as before.
It also walks somewhere by itself.

This is a movement made of rules, not a trained one and not a balance simulation. A foot on the floor stays where it is; only its heel
may rise. The hips follow the hand, the feet follow the hips, and arms and legs are worked out from where hands, feet and hips are, so
knees and elbows can only bend the right way. Lengths and times are those of a person of 1.65 m, see rig.py."""

import numpy as np

from .rig import ARMS, CHEST, HEAD, HIPS, LEGS, NECK, SIDE, SPINE
from .turns import AHEAD, ONE, UP, Glide, arc, bend, blend, ease, frame, length, level, rot, turned, unit, vectors, wrap, yaw

TICK = 1 / 60  # worked out this often, in between it is interpolated
FAST, HARD, SPIN = 1.25, 5.0, 2.4  # the fastest walk m/s, how quickly it changes m/s2, how fast it turns rad/s
LEAN = (0.38, 0.24, 0.26)  # most leaning forwards, backwards, sideways, radians
ROOM = 0.24  # metres between the middle of the body and the things around it
AIR = 0.02  # metres between somebody who stands and the things around
LOW, HIGH = 0.12, 1.75  # metres: things that end below or begin above this are not in the way


def yielding(d, most, room):
    """d, but bending off before `most` and never beyond it"""
    a = most - room
    return d if d <= a else a + room * (1 - np.exp(-(d - a) / room))


class Track:
    """a way to walk along: one always heads for a place a little ahead on it, which rounds the corners"""

    def __init__(self, points, ahead=0.40):
        self.points = np.asarray(points, float)
        self.upto = np.r_[0, np.cumsum(np.hypot(*np.diff(self.points, axis=0).T))]
        self.long, self.ahead, self.done = float(self.upto[-1]), ahead, 0.0

    def place(self, s):
        return np.array([np.interp(s, self.upto, self.points[:, k]) for k in (0, 1)])

    def next(self, p):
        """where to head for from here"""
        s = np.arange(self.done, min(self.done + 0.6, self.long) + 0.02, 0.02)
        q = np.stack([np.interp(s, self.upto, self.points[:, k]) for k in (0, 1)], 1)
        self.done = float(min(s[((q - p) ** 2).sum(1).argmin()], self.long))
        return self.place(min(self.done + self.ahead, self.long))

    def left(self, p):
        """metres still to go"""
        return self.long - self.done + float(np.hypot(*(self.place(self.done) - p)))


class Walk:
    def __init__(self, rig):
        self.rig = rig
        J, self.rest = rig.J, rig.rest
        self.J = J
        self.on, self.held, self.goal, self.things = False, None, None, ()
        self.home = np.array([level(J[l[3]]) for l in LEGS])
        self.under = np.array([J[l[3], 1] for l in LEGS])  # the ball of each foot on the floor, and how high its bone lies
        self.ankle = np.array([J[l[2]] - J[l[3]] for l in LEGS])
        self.pole0 = [(unit(J[a[3]] - J[a[1]]), rig.stand[a[1]] @ -AHEAD) for a in ARMS]
        self.kids = [rig.kids(a[0]) for a in ARMS]
        self.fingers = [rig.kids(a[3]) for a in ARMS]
        self.feet_kids = [rig.kids(l[3]) for l in LEGS]
        v = rig.skin(rig.stand, J)
        low = v[:, 1] < 0.02
        end = lambda k, way: (lambda q: q[(q[:, 2] * way).argmax()])(v[np.isin(rig.main, rig.kids(LEGS[k][2])) & low])
        # tip of the toes and heel, from the ball of the foot, in the axes of the foot
        self.ends = [[rig.stand[l[2]].T @ (end(k, w) - J[l[3]] - UP * h) for w, h in ((1, 0.008), (-1, 0.004))] for k, l in enumerate(LEGS)]
        self.sole0 = [rig.stand[l[2]] for l in LEGS]
        self.outline = np.stack([level(v[(v @ [np.sin(a), 0.0, np.cos(a)]).argmax()]) for a in np.arange(24) * np.pi / 12])  # seen from above
        # how thick the body is at every height, so that arms keep clear of it
        v = v[np.isin(rig.main, [HIPS, SPINE, CHEST, LEGS[0][0], LEGS[1][0]])]
        self.tall = np.arange(0.45, 1.5, 0.03)
        q = [v[abs(v[:, 1] - y) < 0.02] for y in self.tall]
        g = lambda f: np.array([f(p) if len(p) else 0.08 for p in q])
        self.wide, self.front, self.back = g(lambda p: np.percentile(abs(p[:, 0]), 98)), g(lambda p: p[:, 2].max()), g(lambda p: -p[:, 2].min())

    # ---- taking hold and letting go ----
    def take(self, side, at, last, before, tick):
        """side: 0 left, 1 right; at: the point of the hand that is held, in its axes"""
        fresh = not self.on
        if fresh:
            self.begin(last, before, tick)
        self.goal = None
        hand = ARMS[side][3]
        self.held = (side, hand, np.asarray(at, float))
        self.fin = self.stay = None
        self.target = self.held_at()
        if fresh or self.free > 0.1:
            self.hand = Glide(self.target, 30.0)
        if fresh:  # taken out of a movement: the hand comes to rest, it does not stop dead
            v = self.speed(hand, self.held[2])
            self.hand.v = v * min(1.0, 2.5 / max(length(v), 1e-6))
        self.free = 0.0

    def lead(self, to):
        if self.held:
            mid = level(self.p)
            self.target = mid + np.clip(np.asarray(to, float) - mid, [-1.75, 0.25, -1.75], [1.75, 2.3, 1.75])

    def drop(self):
        self.held = None

    def stop(self):
        self.on = False
        self.held = self.goal = None

    # ---- going somewhere by itself ----
    def go(self, points, face, last, before, tick):
        """along these places (x, z); face: which way it looks at the end, None: as it came"""
        if not self.on:
            self.begin(last, before, tick)
        self.held = self.fin = self.stay = None
        points = [np.asarray(p, float) for p in points]
        track = Track([self.p[[0, 2]], *points]) if np.hypot(*(points[0] - self.p[[0, 2]])) > 0.02 or len(points) > 1 else None
        self.goal = dict(at=np.array([points[-1][0], 0.0, points[-1][1]]), face=face, track=track, stuck=0.0)

    def allowed(self, goal):
        """how far one may go: not into the things around"""
        p = goal.copy()
        for x, y, z, w, h, d, turn in self.things:
            if y + h / 2 < LOW or y - h / 2 > HIGH:
                continue
            c, k = np.cos(turn), np.sin(turn)
            a, b = p[0] - x, p[2] - z
            u, v = c * a - k * b, k * a + c * b
            du, dv = w / 2 + ROOM - abs(u), d / 2 + ROOM - abs(v)
            if du > 0 and dv > 0:  # out by the nearest side
                if du < dv:
                    u += du * (1 if u > 0 else -1)
                else:
                    v += dv * (1 if v > 0 else -1)
                p[0], p[2] = x + c * u + k * v, z - k * u + c * v
        return p

    def room_for(self, p, psi):
        """the closest place to stand in where neither shoulders nor hands are in the things around"""
        P, p = p + self.outline @ yaw(psi).T, p.copy()
        for _ in range(2):  # out of one thing may be into another one: a corner
            for x, y, z, w, h, d, turn in self.things:
                if y + h / 2 < LOW or y - h / 2 > HIGH:
                    continue
                c, k = np.cos(turn), np.sin(turn)
                u, v = c * (P[:, 0] - x) - k * (P[:, 2] - z), k * (P[:, 0] - x) + c * (P[:, 2] - z)
                out = [w / 2 + AIR - u.min(), -w / 2 - AIR - u.max(), d / 2 + AIR - v.min(), -d / 2 - AIR - v.max()]  # to its four sides
                if out[0] > 0 > out[1] and out[2] > 0 > out[3]:
                    i = int(np.argmin(np.abs(out)))
                    move = (np.array([c, 0.0, -k]) if i < 2 else np.array([k, 0.0, c])) * out[i]
                    P, p = P + move, p + move
        return p

    def ahead(self):
        """the way to the place it heads for, and how far it still has to go"""
        g = self.goal
        if g["track"] is None:
            return g["at"] - self.p, length(g["at"] - self.p)
        p = self.p[[0, 2]]
        x, z = g["track"].next(p)
        return np.array([x, 0.0, z]) - self.p, g["track"].left(p)

    def under_way(self, dt):
        """which way is left to go, and whether it still walks"""
        g = self.goal
        way, far = self.ahead()
        turn = abs(self.to_turn())
        g["stuck"] = g["stuck"] + dt if self.pace < 0.05 and turn < 0.3 else 0.0  # something stands in the way
        if far < 0.03 and turn < 0.30 or g["stuck"] > 1.0:
            self.stay = (g["at"] if far < 0.03 else self.p.copy(), self.psi + self.to_turn(), None)
            self.goal = None
        ahead = float(unit(way) @ (yaw(self.psi) @ AHEAD)) if far > 0.25 else 1.0  # turning first, then walking
        return way * float(np.clip(0.25 + 0.75 * ahead, 0.12, 1)), far > 0.02

    def to_turn(self):
        """how far it has to turn: along the way, at its end to where it should look"""
        way, far = self.ahead()
        if far > 0.25:
            return wrap(np.arctan2(way[0], way[2]) - self.psi)
        return 0.0 if self.goal["face"] is None else wrap(self.goal["face"] - self.psi)

    def begin(self, last, before, tick):
        """from whatever the character is doing now. last, before: turns and hips now and `tick` seconds ago"""
        (R, h), (R1, h1), dt, rig = last, before, max(tick, 1e-3), self.rig
        still = bool(np.abs(R - R1).max() < 1e-6 and np.abs(h - h1).max() < 1e-6)
        P, P1 = rig.joints(R, h), rig.joints(R1, h1)
        self.R, self.P = R, P
        self.on, self.free = True, 9.0
        f = R[HIPS] @ AHEAD
        self.psi = float(np.arctan2(f[0], f[2]))
        self.p = level(P[0] - yaw(self.psi) @ level(self.J[0]))
        self.v = np.zeros(3) if still else level(P[0] - P1[0]) / dt * 0.5
        self.feet, self.steps = [], 0
        self.walking = self.back_off = False
        self.pace = self.gone = self.rate = self.lack = 0.0
        self.fin = self.stay = None
        self.left = self.sunk = self.knee = self.dip = None
        self.shift = [None, None]
        for k, l in enumerate(LEGS):
            f, b = R[l[2]] @ self.sole0[k].T @ AHEAD, P[l[3]]
            a = float(np.arctan2(f[0], f[2]))
            high = max(P[l[2], 1] - self.J[l[2], 1], b[1] - self.under[k])
            heel = float(np.arctan2(-f[1], length(level(f))))
            m = dict(at=level(b), now=level(b), yaw=a, heel=heel, swing=None, stood=9.0)
            if high > 0.012 and not still:
                b = b - UP * self.under[k]
                m["swing"] = dict(t=0.0, long=0.34, a=b, yaw=a, heel=heel, land=level(b), to=a, high=0.0)
                m["now"] = b
            self.feet.append(m)
        goals = ((np.zeros(3), 13.0), (np.zeros(3), 9.0), ([0.0], 8.0), ([0.0], 7.0), ([0.0, 0.0], 5.0), ([0.0 if still else 1.0], 7.0))
        self.hips, self.lean, self.twist, self.bow, self.look, self.mood = (Glide(*g) for g in goals)
        self.wrist = [Glide(self.rested(s), 15.0) for s in (0, 1)]
        self.grip = [Glide(np.zeros(3), 12.0) for _ in ARMS]
        self.pull = [Glide([0.0], 9.0) for _ in ARMS]
        self.hand = Glide(np.zeros(3), 30.0)
        # what is left of the pose it was in fades out, speed and all
        self.pose(0.0)
        for k, a in enumerate(ARMS):
            self.wrist[k] = Glide(self.chest.T @ (P[a[3]] - P[a[1]]), 15.0)
            self.shift[k] = None
        Q, p = self.pose(0.0)
        away = lambda A: vectors(A @ Q.transpose(0, 2, 1))
        left, u = away(R), away(R1)
        u = np.where((np.linalg.norm(left - u, axis=1) > 1)[:, None], left, u)
        self.left = left
        self.leftv = np.zeros_like(left) if still else np.clip((left - u) / dt, -9, 9)
        self.sunk = P[0] - p[0]
        self.sunkv = np.zeros(3) if still else np.clip((P[0] - P1[0]) / dt, -2, 2) - self.v
        if not still:
            self.knee = [unit((k := P[l[1]] - P[l[0]]) - (n := unit(P[l[2]] - P[l[0]])) * (k @ n), R[0] @ AHEAD) * 3 for l in LEGS]
        self.old, self.h, self.spare = R, h, 0.0
        self.speed = lambda j, a: np.zeros(3) if still else (R[j] @ a + P[j] - R1[j] @ a - P1[j]) / dt

    def rested(self, s):
        """where a free hand hangs, seen from the shoulder"""
        return self.J[ARMS[s][3]] - self.J[ARMS[s][1]]

    def held_at(self):
        _, j, a = self.held
        return self.R[j] @ a + self.P[j]

    # ---- one moment further ----
    def tick(self, dt):
        self.free += dt
        Y = yaw(self.psi)
        hold = self.held
        s = hold[0] if hold else None
        F = self.feet
        going = False
        lean, way, down, tw, eye, go, far, over, block = np.zeros(3), np.zeros(3), 0.0, 0.0, np.zeros(2), 0.0, 0.0, 0.0, None
        if hold:
            T = self.hand.to(self.target, dt)
            W = T + self.P[ARMS[s][3]] - self.held_at()
            d = W - self.p - Y @ self.J[ARMS[s][1]]
            L, dy, r = self.rig.arm[s], d[1], level(d)
            far = length(r)
            u = unit(r)
            block = self.inside(W, Y, SIDE[s])
            push = 0.0 if block is None else max(0.0, length(block) - 0.05)
            over = far - np.sqrt(max((0.88 * L) ** 2 - dy * dy, (0.45 * L) ** 2))
            near = np.sqrt(max((0.74 * L) ** 2 - dy * dy, (0.35 * L) ** 2))
            self.walking = (far > near + 0.05 or push > 0.01) if self.walking else (over > 0.10 or push > 0.04)
            goal = self.p + u * max(far - near, 0) - (0 if block is None else unit(block) * push * 1.3)
            near_by = length(d) < 0.88 * L
            self.lack += ((length(T - self.held_at()) if near_by else 0.0) - self.lack) * min(1.0, 4 * dt)
            if near_by and self.lack > (0.025 if self.back_off else 0.06):  # too close to get the hand there: it makes room, and turns to it
                self.back_off = self.walking = True
                goal = self.p + unit(self.p - level(T), Y @ -AHEAD) * min(0.3, self.lack + 0.05)
            else:
                self.back_off = False
            way = self.allowed(goal) - self.p
            go = length(way)
            going = self.walking and go > 0.02
            z = float((Y.T @ u)[2])
            lean = np.clip(over + 0.06, 0, 0.14) / 0.33 * u
            tw = -SIDE[s] * float(np.clip(z * max(over + 0.12, 0) * 1.5, -0.30, 0.34)) if far > 0.2 else 0.0
            down = min(np.clip(-(dy + 0.88 * L), 0, 0.2) + np.clip(0.72 - T[1], 0, 0.30) * 0.45, 0.17) - np.clip(dy - 0.55 * L, 0, 0.16) * 0.25
            g = Y.T @ (T - self.P[HEAD])
            eye = np.array([np.arctan2(g[0], max(g[2], 0.12)) if g[2] > -0.1 else np.sign(g[0]) * 1.2, np.arctan2(g[1], length(level(g)))])
            self.stay = None
        else:
            self.walking = self.back_off = False
            self.lack = 0.0
            k = max((k for k in (0, 1) if F[k]["swing"] is None), key=lambda k: -length(F[k]["at"] - self.p - Y @ self.home[k]), default=None)
            if self.goal is not None:
                way, going = self.under_way(dt)
                if len(self.things) and going:
                    way = self.allowed(self.p + way) - self.p
            elif self.stay is None and self.pace < 0.3 and self.free > 0.05 and k is not None:
                a = F[k]["yaw"]
                self.stay = (self.room_for(F[k]["at"] - yaw(a) @ self.home[k], a), self.psi + wrap(a - self.psi), k)
            if self.stay:
                way = self.stay[0] - self.p
                going = length(way) > 0.0005
        # walking: the hips are drawn on, held back by the foot that stands
        want = way * 3.4 if going else np.zeros(3)
        want = want * min(1.0, FAST / max(length(want), 1e-9))
        stand = [f for f in F if f["swing"] is None]
        if stand and going:
            want = want * float(np.clip((0.40 - (self.p - np.mean([f["at"] for f in stand], 0)) @ unit(way)) / 0.14, 0, 1))
        dv = want - self.v
        self.v = self.v + dv * min(1.0, HARD * dt / max(length(dv), 1e-9))
        self.p = self.p + self.v * dt
        self.pace = length(self.v)
        self.gone = self.gone + self.pace * dt if going else max(0.0, self.gone - dt)
        # turning towards the pull: a short pull to the back or side is answered by a step, a longer one turns the character round
        turn = 0.0
        if self.back_off and hold:
            a = wrap(np.arctan2(*(level(T) - self.p)[[0, 2]]) - self.psi)
            turn = np.sign(a) * max(abs(a) - 0.25, 0) * 2.0
        elif hold and block is None and (going or far > 0.30):
            a = wrap(np.arctan2(u[0], u[2]) - self.psi)
            a = a if abs(a) < 2.7 else abs(a) * SIDE[s]
            turn = np.sign(a) * max(abs(a) - 0.42, 0) * 2.6 * float(np.clip((self.gone + go - 0.22) / 0.3, 0, 1)) * (1 if going else 0.5)
        if self.stay:
            turn = (self.stay[1] - self.psi) * 5
        elif self.goal is not None:
            turn = self.to_turn() * 3.5
        self.rate += float(np.clip(np.clip(turn, -SPIN, SPIN) - self.rate, -11 * dt, 11 * dt))
        self.psi += self.rate * dt
        Y = yaw(self.psi)
        self.step(dt, going, hold is not None)
        self.lean.to(lean * float(np.clip(1.15 - self.pace * 0.5, 0.4, 1)), dt)
        self.twist.to([tw], dt)
        self.bow.to([down], dt)
        self.look.to(np.clip(eye * [0.62, 0.55], [-0.75, -0.42], [0.75, 0.35]), dt)
        self.mood.to([0.0 if self.settled() else 1.0], dt)
        # hands: the held one goes where it is led, the free one swings against the legs
        C = self.chest
        for k, a in enumerate(ARMS):
            mine = k == s
            self.pull[k].to([float(mine)], dt)
            swing = float(np.clip((Y.T @ (F[1 - k]["now"] - F[k]["now"]))[2], -0.45, 0.45))
            free = rot(np.array([-swing * 0.62, 0, 0])) @ self.rested(k)
            self.wrist[k].to(C.T @ (W - self.P[a[1]]) if mine else free, dt, 24.0 if mine else 8.0)
            w = np.zeros(3)
            if mine:
                G = T - self.held_at()
                d = self.R[a[2]] @ self.rig.axes[a[2]][:, 0]
                w = np.cross(d, unit(G, d)) * min(1.0, length(G) / 0.08) * 0.55
            self.grip[k].to(C.T @ w, dt)
        self.finish(dt)
        self.R, self.P = self.pose(dt)

    def inside(self, x, Y, sg, room=0.05):
        """how far a point of the arm on side `sg` has to go, level, to be clear of the trunk; None if it is. To its own side if that is near, otherwise round the front"""
        y = x[1]
        if not self.tall[0] < y < self.tall[-1] + 0.02:
            return None
        q = self.P[[HIPS, SPINE, CHEST, NECK]]
        o = Y.T @ np.array([x[0] - np.interp(y, q[:, 1], q[:, 0]), 0, x[2] - np.interp(y, q[:, 1], q[:, 2])])
        f = np.interp(y, self.tall, self.front) + room
        w = np.interp(y, self.tall, self.wide) + room
        z = f if o[2] > 0 else np.interp(y, self.tall, self.back) + room
        a, b = o[0] / w, o[2] / z
        if a * a + b * b >= 1:
            return None
        out = w * np.sqrt(1 - b * b) - sg * o[0]
        on = f * np.sqrt(1 - a * a) - o[2]
        k = on / (on + out + 1e-9)
        return Y @ np.array([sg * out * k, 0, on * (1 - k)])

    # ---- feet ----
    def step(self, dt, going, hold):
        F = self.feet
        Y = yaw(self.psi)
        narrow = 1 - 0.28 * min(1.0, self.pace / 0.5) if self.stay is None else 1.0
        long = float(np.clip(0.51 - 0.145 * self.pace - 0.03 * abs(self.rate), 0.32, 0.5))

        def home(k, ahead):
            if self.stay:
                return self.stay[0] + yaw(self.stay[1]) @ self.home[k]
            return self.p + self.v * ahead + yaw(self.psi + self.rate * min(ahead, 0.25)) @ (self.home[k] * [narrow, 1, 1])

        for f in F:
            f["stood"] += dt
        if self.fin is None and not any(f["swing"] for f in F):
            to = self.stay[1] if self.stay else self.psi + self.rate * 0.16
            e = [length(home(k, 0.16) - f["at"]) + 0.16 * abs(wrap(to - f["yaw"])) + 0.5 * max(0.0, f["heel"] - 0.35) for k, f in enumerate(F)]
            busy = self.stay is None and (going or self.pace > 0.06 or abs(self.rate) > 0.15)
            least = 0.002 if self.stay else 0.085 if busy else 0.05
            k = int(e[1] > e[0])
            last = int(F[1]["stood"] < F[0]["stood"])
            young = min(F[0]["stood"], F[1]["stood"])
            if k == last and self.steps and young < 0.5 and e[1 - k] > 0.45 * e[k]:
                k = 1 - k
            side = (Y.T @ self.v)[0]
            if self.pace > 0.15 and abs(side) > 0.75 * self.pace and young > 0.3:
                k = 0 if side > 0 else 1  # to the side the foot on that side goes first, so that the legs never cross
            if e[k] > least and F[1 - k]["stood"] > (0.02 if self.pace > 0.5 else 0.07) and (busy or hold or self.stay):
                f = F[k]
                far = min(1.0, e[k] / 0.3)
                high = 0.022 + 0.03 * far + 0.022 * min(1.0, self.pace)
                f["swing"] = dict(t=0.0, long=long if busy else 0.30 + 0.2 * far, a=f["at"].copy(), yaw=f["yaw"], heel=f["heel"])
                f["swing"] |= dict(land=home(k, 0.2), to=self.psi, high=high)
                self.steps += 1
        for k in (0, 1):
            f, g = F[k], F[k]["swing"]
            if not g:
                f["now"] = f["at"]
                continue
            g["t"] += dt
            t = min(1.0, g["t"] / g["long"])
            rest = max(0.0, g["long"] - g["t"])
            if t < (0.6 if self.stay else 0.72) and g["high"] > 0:  # where it comes down, looking ahead
                land = home(k, rest + (0.5 * long + 0.05 if going else 0.04 if self.pace > 0.1 else 0))
                to = self.stay[1] if self.stay else self.psi + self.rate * min(rest + 0.1, 0.3)
                o = F[1 - k]["at"]
                q = yaw(to).T @ (land - o)
                q[0] = SIDE[k] * max(SIDE[k] * q[0], 1.44 * abs(self.home[k][0]))
                a = 1 - np.exp(-dt / (0.02 if self.stay else 0.05))
                g["land"] = g["land"] + (o + yaw(to) @ q - g["land"]) * a
                g["to"] += wrap(to - g["to"]) * a
            m = ease(t)
            a = g["a"]
            f["now"] = level(a) + (g["land"] - level(a)) * m + UP * (a[1] * (1 - ease(min(1.0, t * 1.1))) + g["high"] * 16 * t * t * (1 - t) ** 2)
            f["yaw"] = g["yaw"] + wrap(g["to"] - g["yaw"]) * m
            ahead = np.clip((yaw(f["yaw"]).T @ (g["land"] - level(a)))[2] / 0.4, 0, 1)
            f["heel"] = g["heel"] * (1 - ease(min(1.0, t / 0.75))) + 4.6 * ahead * t * t * (1 - t) ** 3 - 1.7 * ahead * t * t * t * (1 - t)
            if t >= 1:
                f["at"] = f["now"] = level(g["land"])
                f["yaw"] = g["to"]
                f["swing"] = None
                f["stood"] = 0.0
                f["heel"] = 0.0

    def settled(self):
        if self.stay is None or self.pace > 0.05 or length(self.p - self.stay[0]) > 0.012 or abs(self.psi - self.stay[1]) > 0.02:
            return False
        there = lambda k: self.stay[0] + yaw(self.stay[1]) @ self.home[k]
        return all(f["swing"] is None and length(f["at"] - there(k)) < 0.002 for k, f in enumerate(self.feet))

    def finish(self, dt):
        """nobody holds it: feet side by side, and then exactly the pose in which it stands"""
        if not self.settled():
            self.fin = None
            return
        if self.fin is None:
            self.fin = 0.0
            self.end = self.stay[:2]
        self.fin += dt
        if self.fin > 0.9:
            self.on = False
            self.p, self.psi = self.end

    @property
    def spot(self):
        return float(self.p[0]), float(self.p[2]), float(self.psi)

    # ---- the whole pose ----
    def pose(self, dt):
        self.dt = dt
        rig, Y, F, n = self.rig, yaw(self.psi), self.feet, len(self.rig.names)
        R, P = np.empty((n, 3, 3)), np.empty((n, 3))
        r, up = self.rest, rig.up
        m, tw, low = (float(q.x[0]) for q in (self.mood, self.twist, self.bow))
        stand = [f for f in F if f["swing"] is None]
        off = lambda j: turned(self.left[j]) if self.left is not None else np.broadcast_to(ONE, (len(j), 3, 3))
        if self.left is not None and dt > 0:  # the old pose fades: a spring that comes to rest
            w = 8.0
            e = np.exp(-w * dt)
            t = (self.leftv + w * self.left) * dt
            self.left = (self.left + t) * e
            self.leftv = (self.leftv - w * t) * e
            t = (self.sunkv + w * self.sunk) * dt
            self.sunk = (self.sunk + t) * e
            self.sunkv = (self.sunkv - w * t) * e
        # leaning, limited to what a back does; the hips take a third of it
        b = Y.T @ self.lean.x
        b = np.array([np.clip(b[0], -LEAN[2], LEAN[2]), 0, np.clip(b[2], -LEAN[1], LEAN[0]) + max(0.0, low) * 1.1])
        axis = np.cross(UP, Y @ b)
        stride = float(np.clip((Y.T @ (F[0]["now"] - F[1]["now"]))[2], -0.5, 0.5))
        for j, k, a in ((HIPS, 0.3, tw * 0.3 - stride * 0.16), (SPINE, 0.62, tw * 0.6 - stride * 0.05), (CHEST, 1.0, tw + stride * 0.13)):
            R[j] = rot(axis * k) @ yaw(self.psi + a)
        eye = self.look.x
        R[NECK] = R[CHEST] @ rot(np.array([-eye[1] * 0.4 - b[2] * 0.3, eye[0] * 0.4, 0]))
        R[rig.kids(HEAD)] = R[CHEST] @ rot(np.array([-eye[1] - b[2] * 0.55, eye[0], 0]))
        self.chest = R[CHEST].copy()
        trunk = [HIPS, SPINE, CHEST, NECK, *rig.kids(HEAD)]
        R[trunk] = off(trunk) @ R[trunk]
        # hips: over the feet, a little towards the pull and towards the foot that stands
        over = np.mean([f["at"] for f in stand], 0) - self.p if len(stand) == 1 else np.zeros(3)
        over = over * min(1.0, 0.032 / max(length(over), 1e-6))
        if dt > 0:
            self.hips.to(over + level(self.lean.x) * 0.16 - UP * (0.020 * m + max(-0.05, low)), dt)
        c = self.p + self.hips.x + Y @ level(self.J[0]) + UP * self.J[0, 1] + (self.sunk if self.sunk is not None else 0)
        hipj = [R[0] @ (r[l[0]] - r[0]) for l in LEGS]
        most = 0.9988 * rig.leg
        keep = [off([l[2], l[3]]) for l in LEGS]
        turn = lambda k, heel: keep[k][0] @ yaw(F[k]["yaw"]) @ rot(np.array([heel, 0, 0]))  # of the foot against how it stands
        ankle = lambda k, heel: F[k]["now"] + UP * self.under[k] + turn(k, heel) @ self.ankle[k]
        need = 0.0
        for k, f in enumerate(F):  # low enough for both legs to reach
            a = ankle(k, max(f["heel"], 0))
            d = level(c + hipj[k] - a)
            high = (c + hipj[k])[1] - a[1] - np.sqrt(max(most[k] ** 2 - d @ d, 0.04))
            need = max(need, high if f["swing"] is None else high * ease(min(1.0, f["swing"]["t"] / f["swing"]["long"] * 1.4)))
        need = 0.16 * (1 - np.exp(-need / 0.16))
        if self.dip is None:
            self.dip = [need, 0.0]
        elif dt > 0:  # down as soon as a leg needs it, up again without a jolt
            d, v = self.dip
            w = 9.0
            y = d - need
            t = (v + w * y) * dt
            e = np.exp(-w * dt)
            x = need + (y + t) * e
            self.dip = [x, (v - w * t) * e] if x >= need else [need, (need - d) / dt]
        c = c - UP * self.dip[0]
        P[0] = c
        for j in trunk[1:]:
            P[j] = P[up[j]] + R[up[j]] @ (r[j] - r[up[j]])
        for k, l in enumerate(LEGS):
            f = F[k]
            H = c + hipj[k]
            heel = f["heel"]
            land = 1.0 if f["swing"] is None else ease((f["swing"]["t"] / f["swing"]["long"] - 0.45) / 0.5)
            if land > 0:  # the heel comes up when the hips have gone on
                lo = 0.0
                if length(H - ankle(k, 0.0)) > most[k]:
                    hi = 0.70
                    for _ in range(14):
                        mid = (lo + hi) / 2
                        lo, hi = (mid, hi) if length(H - ankle(k, mid)) > most[k] else (lo, mid)
                    lo = hi
                if f["swing"] is None:
                    f["heel"] = heel = lo + max(heel - lo, 0) * np.exp(-dt * 30)
                else:
                    heel = max(heel, heel + (lo - heel) * land)
            foot = turn(k, heel)
            if rig.bends[k]:
                h = (
                    min(heel, 0)
                    if f["swing"] is None
                    else heel * (0.35 * ease(min(1.0, f["swing"]["t"] / f["swing"]["long"] * 3)) if heel > 0 else 1.0)
                )
                toe = keep[k][1] @ yaw(f["yaw"]) @ rot(np.array([h, 0, 0]))
            else:  # this foot does not bend at the ball
                toe = foot
            tip, back = (q @ self.sole0[k] @ e for q, e in zip((toe, foot), self.ends[k]))
            A = ankle(k, heel) + UP * max(0.0, -self.under[k] - 0.001 - min(tip[1], back[1]) - f["now"][1])
            fwd = unit(level(R[0] @ AHEAD) + level(yaw(f["yaw"]) @ AHEAD))
            if self.knee is not None:
                fwd = unit(fwd + self.knee[k])
                self.knee[k] = self.knee[k] * np.exp(-8 * dt)
            K, A = bend(H, A - H, min(length(A - H), 0.9999 * rig.leg[k]), fwd, rig.thigh[k], rig.shin[k])
            P[l[0]], P[l[1]], P[l[2]] = H, K, A
            R[l[0]], R[l[1]] = (frame(unit(q), fwd) @ rig.axes[j].T for q, j in ((K - H, l[0]), (A - K, l[1])))
            R[l[2]] = foot @ self.sole0[k]
            R[self.feet_kids[k]] = toe @ self.sole0[k]
            for j in self.feet_kids[k]:
                P[j] = P[up[j]] + R[up[j]] @ (r[j] - r[up[j]])
        for s, a in enumerate(ARMS):
            self.limb(s, a, R, P, off)
        if self.fin is not None:  # the last bit: exactly as it stands
            w = ease(min(1.0, self.fin / 0.7))
            G, at = yaw(self.end[1]) @ rig.stand, self.end[0] + yaw(self.end[1]) @ self.J[0]
            R = blend(R, G, w)
            P = rig.joints(R, P[0] * (1 - w) + at * w)
            P = P + UP * max(0.0, max(self.under[k] - P[l[3], 1] for k, l in enumerate(LEGS)))
        return R, P

    def limb(self, s, a, R, P, off):
        """shoulder, arm and hand"""
        rig, C, sg, L = self.rig, self.chest, SIDE[s], self.rig.arm[s]
        w = self.wrist[s].x
        hold = float(self.pull[s].x[0])
        u = unit(w)
        l = length(w) / L
        r, up, Y = self.rest, rig.up, yaw(self.psi)
        f, pole0 = self.pole0[s]
        lift = [0, -sg * u[2] * (np.clip(l - 0.75, 0, 0.3) * 0.7 + 0.10) * hold, sg * np.clip(u[1] + 0.15, 0, 1) * 0.42 * min(1.0, l)]
        R[a[0]] = C @ rot(np.array(lift)) @ rig.stand[a[0]]
        P[a[0]] = P[CHEST] + C @ (r[a[0]] - r[CHEST])
        S = P[a[0]] + R[a[0]] @ (r[a[1]] - r[a[0]])
        W = W0 = S + C @ w

        def bent(W):
            c = C.T @ (W - S)
            D = max(length(c), 0.10)
            c = c / D
            if c[2] < -0.45:  # not further back than a shoulder goes
                z = -0.45 - 0.17 * (1 - np.exp((c[2] + 0.45) / 0.17))
                c = np.array([*(unit(np.append(c[:2] + np.array([sg * 0.4, -0.4]) * (z - c[2]), 0))[:2] * np.sqrt(1 - z * z)), z])
            if sg * c[0] < -0.40:  # nor further across
                x = -0.40 - 0.16 * (1 - np.exp((sg * c[0] + 0.40) / 0.16))
                c = np.array([sg * x, *(unit(np.append(c[1:] + np.array([0.0, 0.5]) * (x - sg * c[0]), 0))[:2] * np.sqrt(1 - x * x))])
            pole = C @ arc(f, c) @ pole0
            E, X = bend(S, C @ c, max(yielding(D, 0.994 * L, 0.10 * L), 0.30 * L), pole, rig.upper[s], rig.fore[s])
            g = unit(X - E)
            push = np.zeros(3)
            for x, room in ((X, 0.045), (X + g * 0.5 * rig.tip[s], 0.04), ((E + X) / 2, 0.045), (E, 0.035)):
                q = self.inside(x, Y, sg, room)
                push = q if q is not None and length(q) > length(push) else push
            return E, X, pole, push

        for go in range(3):
            E, X, pole, push = bent(W)
            if length(push) < 0.001:
                break
            W = X + push * 1.15
        # clear of the body, without a jump when the way round it changes
        if self.shift[s] is None:
            self.shift[s] = Glide(W - W0, 22.0)
        elif self.dt > 0:
            self.shift[s].to(W - W0, self.dt)
        E, X, pole, push = bent(W0 + self.shift[s].x)
        R[a[1]], R[a[2]] = (frame(unit(q), pole) @ rig.axes[j].T for q, j in ((E - S, a[1]), (X - E, a[2])))
        R[self.fingers[s]] = rot(C @ self.grip[s].x) @ R[a[2]]
        k = self.kids[s]
        R[k] = off(k) @ R[k]
        for j in k:
            P[j] = P[up[j]] + R[up[j]] @ (r[j] - r[up[j]])

    def run(self, dt):
        """goes on by dt. -> turns of all bones of the rig, and the hips"""
        self.spare += dt
        while self.spare >= TICK - 1e-9 and self.on:
            self.spare -= TICK
            self.old, self.h = self.R, self.P[0]
            self.tick(TICK)
        u = min(1.0, self.spare / TICK)
        if u < 1e-6 or not self.on:
            return self.R, self.P[0].copy()
        return blend(self.old, self.R, u), self.h * (1 - u) + self.P[0] * u
