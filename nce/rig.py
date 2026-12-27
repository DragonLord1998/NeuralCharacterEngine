"""A character as the engine sees it: only the bones with a role, and always of the same size.

Every constant of balance, steps and falls was found for a person of 1.65 m and 60 kg. So inside the engine everybody is that tall and
that heavy: lengths are divided by `size`, times by its square root. Gravity stays the same that way, and small and tall people move as
they do in life, the small ones quicker. The engine converts on the way in and out; nothing else has to know."""

import numpy as np
from scipy.spatial import cKDTree

from . import roles as names_of
from .turns import AHEAD, frame, length, rot, unit, yaw

TALL, HEAVY = 1.65, 60.0  # the person for whom the constants are given: metres, kg
# the bones that every movement works with, each with the one it hangs on. Collar bones and toes may be missing in a character
MAIN = dict(hips=None, spine="hips", chest="spine", neck="chest", head="neck")
for _s in "lr":
    MAIN |= {f"collar_{_s}": "chest", f"upper_arm_{_s}": f"collar_{_s}", f"forearm_{_s}": f"upper_arm_{_s}", f"hand_{_s}": f"forearm_{_s}"}
for _s in "lr":
    MAIN |= {f"thigh_{_s}": "hips", f"shin_{_s}": f"thigh_{_s}", f"foot_{_s}": f"shin_{_s}", f"toes_{_s}": f"foot_{_s}"}
NAMES = list(MAIN)
HIPS, SPINE, CHEST, NECK, HEAD = range(5)
ARMS, LEGS = ((5, 6, 7, 8), (9, 10, 11, 12)), ((13, 14, 15, 16), (17, 18, 19, 20))  # left, right
SIDE = (1.0, -1.0)
APART = 0.24  # metres between the ankles of somebody who stands relaxed
CLEAR = 0.030  # metres between a hanging arm and the body
ELBOW = 0.24  # radians a relaxed elbow is bent
KNEE = 0.07  # radians that a thigh is tilted ahead when somebody stands at ease
DOWN = 0.035  # metres above the floor: so much of a foot belongs to its sole


class Rig:
    """
    names, up       the bones with a role, and which one each of them hangs on
    rest            where they begin in the common pose
    v, f, main      the skin in the common pose, and the bone that holds most of each point
    own             for every bone of the character: the one here with which it goes along
    stand, base     how the character stands: turns, and the place of the hips
    """

    def __init__(self, c):
        self.c, r = c, c.roles
        self.size = c.height / TALL
        self.beat = float(np.sqrt(self.size))
        self.names = NAMES + [k for k in names_of.ALL if k in r and k not in MAIN]
        self.at = {k: i for i, k in enumerate(self.names)}
        self.real = np.array([r.get(k, -1) for k in self.names])  # the number of the bone in the character, -1: it has none
        up = lambda k: MAIN[k] if k in MAIN else "head" if k.startswith("eye") else self.before(k)
        self.up = np.array([self.at[up(k)] if up(k) else -1 for k in self.names])
        self.below = {}  # what hangs on each bone, filled in when it is asked for
        back = {int(j): i for i, j in enumerate(self.real) if j >= 0}
        self.own = np.zeros(len(c.parent), int)  # bones above the hips go along with them
        for j, p in enumerate(c.parent):
            self.own[j] = back.get(j, self.own[p] if p >= 0 else 0)
        self.v, self.f = c.points / self.size, c.faces
        self.main = self.own[c.main()]
        self.rest = np.array([c.joints[j] if j >= 0 else np.full(3, np.nan) for j in self.real]) / self.size
        for s in "lr":
            if f"collar_{s}" not in r:
                self.rest[self.at[f"collar_{s}"]] = self.rest[self.at[f"upper_arm_{s}"]]
            if f"toes_{s}" not in r:
                self.rest[self.at[f"toes_{s}"]] = self.ball(s)
        self.bends = [f"toes_{s}" in r for s in "lr"]  # do the feet bend at the ball?
        self.seg = self.rest - self.rest[np.maximum(self.up, 0)]
        self.seg[0] = 0
        self.line = np.eye(len(self.names))
        for j in range(1, len(self.names)):
            self.line[j] += self.line[self.up[j]]
        self.far = c.joints / self.size - self.rest[self.own]  # where every bone of the character begins, seen from the one here
        self.long()
        self.stand, self.base = (np.array(c.known[k]) for k in ("stand", "base")) if c.known else self.standing()
        self.J = self.joints(self.stand, self.base)

    def before(self, k):
        """a finger bone hangs on the one before it, the first ones on the hand"""
        f, n, s = k.split("_")
        for n in range(int(n) - 1, 0, -1):
            if f"{f}_{n}_{s}" in self.c.roles:
                return f"{f}_{n}_{s}"
        return f"hand_{s}"

    def ball(self, s):
        """where the toes would begin: at seven tenths of the foot"""
        p = self.v[self.main == self.at[f"foot_{s}"]]
        p = p[p[:, 1] < p[:, 1].min() + 2 * DOWN]
        z0, z1 = p[:, 2].min(), p[:, 2].max()
        near = p[np.abs(p[:, 2] - z0 - 0.7 * (z1 - z0)) < 0.03]
        return np.array([near[:, 0].mean(), p[:, 1].min() + 0.02, z0 + 0.7 * (z1 - z0)])

    def long(self):
        """lengths of arms and legs, and their axes in the common pose"""
        r = self.rest
        self.thigh, self.shin = (np.array([length(r[l[k + 1]] - r[l[k]]) for l in LEGS]) for k in (0, 1))
        self.upper, self.fore = (np.array([length(r[a[k + 1]] - r[a[k]]) for a in ARMS]) for k in (1, 2))
        self.leg, self.arm = self.thigh + self.shin, self.upper + self.fore
        tips = []
        for a in ARMS:
            p = self.v[np.isin(self.main, self.kids(a[3]))]
            tips.append(float(np.percentile(np.linalg.norm(p - r[a[3]], axis=1), 98)) if len(p) else 0.15)
        self.tip = np.array(tips)  # from the wrist to the end of the fingers
        # an arm bends in the plane of the floor, a leg in the plane that looks ahead
        self.axes = {k: frame(unit(r[c] - r[k]), p) for k, c, p in [(l[k], l[k + 1], AHEAD) for l in LEGS for k in (0, 1)]}
        self.axes |= {a[k]: frame(unit(r[a[k + 1]] - r[a[k]]), -AHEAD) for a in ARMS for k in (1, 2)}

    def kids(self, j):
        """this bone and all that hang on it"""
        if j not in self.below:
            self.below[j] = [j] + [c for i in range(1, len(self.up)) if self.up[i] == j for c in self.kids(i)]
        return self.below[j]

    # ---- from turns to places ----
    def joints(self, R, hips):
        """where the bones begin"""
        return hips + self.line @ np.einsum("kab,kb->ka", R[np.maximum(self.up, 0)], self.seg)

    def all_turns(self, R):
        """a turn for every bone of the character"""
        return R[self.own]

    def all_places(self, R, P):
        """where every bone of the character begins"""
        return P[self.own] + np.einsum("jab,jb->ja", R[self.own], self.far)

    def skin(self, R, P, which=slice(None)):
        """points of the skin when the bones are turned like this"""
        c = self.c
        A = c.matrices(self.all_turns(R), self.all_places(R, P) * self.size)
        x, b, w = c.file_points[which], c.bones[which], c.weights[which]
        M = np.einsum("nk,nkab->nab", w, A[b])
        return (np.einsum("nab,nb->na", M[..., :3], x) + M[..., 3]) / self.size

    # ---- how the character stands ----
    def standing(self):
        """arms hanging beside the body, but not in it; knees almost straight, the soles flat on the floor. -> turns, place of the hips"""
        n = len(self.names)
        R = np.tile(np.eye(3), (n, 1, 1))
        for s, l in enumerate(LEGS):
            wide = 0.5 * APART * SIDE[s] - self.rest[l[0], 0]
            a = np.arcsin(np.clip(wide / self.leg[s], -0.3, 0.3)) if SIDE[s] * wide > 0 else 0.0
            R[[l[0], l[1]]] = rot(np.array([0.0, 0.0, a]))
            for j in self.kids(l[2]):
                R[j] = rot(np.array([self.slope(l), 0.0, 0.0]))
        more = 0.0  # strong thighs need the feet further apart
        for _ in range(12):
            P = self.joints(R, self.rest[0])
            gap = self.gap(R, P, self.kids(LEGS[0][1]), self.kids(LEGS[1][1]))
            if gap > 0.03:
                break
            more += 0.012
            for s, l in enumerate(LEGS):
                R[[l[0], l[1]]] = rot(np.array([0.0, 0.0, SIDE[s] * 0.012])) @ R[[l[0], l[1]]]
        for s, l in enumerate(LEGS):  # knees that are not locked
            R[l[0]] = R[l[0]] @ rot(np.array([-KNEE, 0.0, 0.0]))
            R[l[1]] = R[l[1]] @ rot(np.array([np.arcsin(np.sin(KNEE) * self.thigh[s] / self.shin[s]), 0.0, 0.0]))
        body = [HIPS, SPINE, CHEST, *(j for l in LEGS for j in self.kids(l[0]))]
        for s, a in enumerate(ARMS):
            hang = 0.7  # radians from "level to the side": further down until the arm would touch the body
            while hang < 1.50:
                T = R.copy()
                self.hang(T, s, hang + 0.03)
                if self.gap(T, self.joints(T, self.rest[0]), self.kids(a[2]), body, a[1]) < CLEAR:
                    break
                hang += 0.03
            self.hang(R, s, hang)
        P = self.joints(R, self.rest[0])
        return R, self.rest[0] - [0.0, float(self.skin(R, P)[:, 1].min()), 0.0]

    def slope(self, l):
        """how far a foot of the file is tilted: its heel and its ball should both touch the floor"""
        p = self.v[np.isin(self.main, self.kids(l[2]))] - self.rest[l[2]]
        z0, z1 = p[:, 2].min(), p[:, 2].max()
        heel, ball = (p[(p[:, 2] >= a) & (p[:, 2] <= b)] for a, b in ((z0, z0 + 0.3 * (z1 - z0)), (z0 + 0.55 * (z1 - z0), z0 + 0.85 * (z1 - z0))))
        if not len(heel) or not len(ball):
            return 0.0
        h, b = heel[heel[:, 1].argmin()], ball[ball[:, 1].argmin()]
        a = np.arctan2(b[1] - h[1], b[2] - h[2])
        return float(a) if 0.02 < abs(a) < 0.6 else 0.0

    def hang(self, R, s, a):
        """one arm turned down by this angle, its elbow a little bent, the palm towards the thigh"""
        down = rot(np.array([0.0, 0.0, -SIDE[s] * a]))
        fore = down @ rot(np.array([0.0, -SIDE[s] * ELBOW, 0.0]))
        _, u, f, h = ARMS[s]
        R[u] = down
        for j in self.kids(f):
            R[j] = fore

    def gap(self, R, P, one, other, more=None):
        """metres between the skin of these bones and of those. more: a bone of which the outer half counts as well"""
        a, b = np.isin(self.main, one), np.isin(self.main, other)
        if more is not None:
            t = (self.v - self.rest[more]) @ unit(self.rest[one[0]] - self.rest[more]) / length(self.rest[one[0]] - self.rest[more])
            a |= (self.main == more) & (t > 0.6)
        some = max(1, len(self.v) // 8000)  # of a dense skin every second or third point is enough
        i, k = np.flatnonzero(a)[::some], np.flatnonzero(b)[::some]
        if not len(i) or not len(k):
            return 9.0
        x, y = self.skin(R, P, i), self.skin(R, P, k)
        d = float(cKDTree(y).query(x)[0].min())
        if one[0] == LEGS[0][1]:  # legs: one is left of the other, or they cross
            d = min(d, float(np.percentile(x[:, 0], 1) - np.percentile(y[:, 0], 99)))
        return d


def placed(rig, R, hips, spot):
    """a pose that was made at the middle of the room, looking ahead, at another spot: x, z, angle"""
    x, z, a = spot
    if not (x or z or a):
        return R, hips
    Y = yaw(a)
    return Y @ R, Y @ hips + [x, 0.0, z]
