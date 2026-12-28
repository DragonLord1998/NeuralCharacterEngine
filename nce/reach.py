"""How an arm gets free while the body rolls over it: out from under the trunk, round the knees, along the floor.

There are a few hundred poses of an arm, as the chest sees them. For some moments of the way it is worked out what would be in the way of
each, and then one of them is chosen for every moment: so that as little as possible is in the way of all, and none is far from the one
before. That is the shortest way through a net, and it is found whatever the arm lies under."""

import numpy as np

from .many import dots, units
from .rig import ARMS, CHEST, HEAD, LEGS, NECK, SIDE

COARSE, CLOSE = 28, 40  # directions ahead, and as many behind: the close net finds more, and takes twice as long
LONG = 0.5, 0.75, 0.97  # how far stretched
TURNS = -1.6, -0.8, 0.0, 0.8, 1.6  # how far the elbow is turned aside
STEP = 0.30  # metres that an elbow or a finger tip moves at most from one moment to the next
# moving costs as much as it is long, squared; and every metre inside of something, every metre too far, a turn of the elbow round the arm by
# far more than 60 degrees, and going through something
DEEP, HURRY, TWIST, THROUGH = 6.0, 4.0, 1.0, 1.0
TOO_BAD = 0.8  # what costs so much more than the best is not followed any farther
MANY = 24  # so many ways round are tried for one that goes through something
HAND, WIDE = 0.10, np.array([0.055, 0.045, 0.035], "f4")  # metres: from the wrist to where the fingers bend; how thick it is at elbow, wrist, fingers


def elbow(wrist, pole, a, b):
    """where the elbow is, seen from the shoulder. a, b: how long the two bones are"""
    far = np.clip(np.sqrt(dots(wrist, wrist)), 0.08 * (a + b), 0.9999 * (a + b))
    u = units(wrist)
    x = (a * a - b * b + far * far) / (2 * far)
    return u * x[..., None] + units(pole - u * dots(pole, u)[..., None]) * np.sqrt(np.maximum(a * a - x * x, 0.0))[..., None]


def pose(wrist, pole, a, b):
    u, E = units(wrist), elbow(wrist, pole, a, b)
    pole = units(pole - u * dots(pole, u)[..., None])
    return np.stack((wrist, pole, E, wrist + units(wrist - E) * HAND), -2)


def rows(v):
    """x, y, z as the first axis: hundreds of poses are then one row in the memory, which NumPy adds up several times as fast"""
    return np.moveaxis(v, -1, 0).astype("f4")


def products(a, b):
    """`dots` for these"""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def between(p, d, q, e):
    """the shortest way from the second to the first of two lines that go from p by d, and from q by e; x, y, z come first"""
    r, dd, de, ee = p - q, products(d, d), products(d, e), np.maximum(products(e, e), 1e-9)
    f, g = products(d, r), products(e, r)
    s = np.clip((de * g - ee * f) / np.maximum(dd * ee - de * de, 1e-6), 0, 1)
    t = np.clip((de * s + g) / ee, 0, 1)
    s = np.clip((de * t - f) / dd, 0, 1)
    return r + s * d - t * e


def passed(f, g, thick):
    """does an arm have to go through one of some round pieces to get from one place beside them to another? f, g: the ways from the pieces
    to the arm, first and then: x, y, z by pieces by ways"""
    ab, aa, bb = products(f, g), products(f, f), products(g, g)
    near = (0.6 * (thick + WIDE[1])).reshape(-1, *[1] * (ab.ndim - 1)) ** 2
    return ((ab < 0) & (aa * bb - ab * ab < near * (aa + bb - 2 * ab))).any(0)  # it comes from one side to the other, and close


class Arms:
    def __init__(self, rig, limbs, many=COARSE):
        self.rig, self.limbs, self.work = rig, limbs, (many / COARSE) ** 1.5
        self.all = []  # for both sides: wrists, which way the elbows point, elbows, finger tips; seen from the shoulder in the axes of the chest
        k = np.arange(2 * many) + 0.5
        high, a = 1 - k / many, np.pi * (1 + 5**0.5) * k
        ways = np.stack((np.sqrt(1 - high**2) * np.cos(a), high, np.sqrt(1 - high**2) * np.sin(a)), 1)  # evenly all round: out, up, ahead
        ways = ways[(ways[:, 0] > -0.75) & (ways[:, 2] > -0.75) & (ways[:, 0] + ways[:, 2] > -1.1)]  # where a shoulder lets it point
        for s in (0, 1):
            wrist, pole = [], []
            for long in LONG:
                for turn in TURNS:  # the elbow hangs down, out and back, or is turned aside from there
                    n = units(np.array([0.6, -0.6, -0.5]) - ways * (ways @ [0.6, -0.6, -0.5])[:, None])
                    pole.append(n * np.cos(turn) + np.cross(ways, n) * np.sin(turn))
                    wrist.append(ways * long * rig.arm[s])
            wrist, pole = (np.concatenate(x) * [SIDE[s], 1, 1] for x in (wrist, pole))
            poses = pose(wrist, pole, rig.upper[s], rig.fore[s])
            self.all.append(poses[self.in_the_way(s, poses, rig.stand[None], rig.J[None], trunk=True)[0][0] < 0.02])
        self.moves = [self.move(p, p) for p in self.all]

    @staticmethod
    def move(a, b):
        """what it costs to get from each of some poses to each of others"""
        d = a[:, None, 2:] - b[:, 2:]  # elbow and finger tips
        far = np.maximum(dots(d[..., 0, :], d[..., 0, :]), dots(d[..., 1, :], d[..., 1, :]))
        return far + HURRY * np.maximum(0.0, np.sqrt(far) - STEP) + TWIST * np.maximum(0.0, 0.5 - a[:, 1] @ b[:, 1].T)

    def in_the_way(self, s, poses, R, P, trunk=False, other=None):
        """how deep each of the poses is in the body or the floor at some moments, and how both its bones lie to the other pieces.
        R, P: the body then; trunk: only that counts; other: the poses of the other arm at these moments, if that has been decided already"""
        rig, limbs = self.rig, self.limbs
        C, at = R[:, CHEST], P[:, CHEST] + R[:, CHEST] @ (rig.rest[ARMS[s][1]] - rig.rest[CHEST])
        E, T = (at[:, None] + x @ C.swapaxes(1, 2) for x in (poses[:, 2], poses[:, 3]))  # moments x poses x 3
        which = np.flatnonzero(limbs.own == 4 if trunk else np.isin(limbs.own, (0, 1, 4)))
        a = P[:, limbs.bone[which]] + (R[:, limbs.bone[which]] @ limbs.a[which][..., None])[..., 0]
        b = P[:, limbs.bone[which]] + (R[:, limbs.bone[which]] @ limbs.b[which][..., None])[..., 0]
        wide, some = limbs.thick[which], np.isin(limbs.bone[which], (LEGS[0][0], LEGS[1][0], NECK, HEAD))  # what an upper arm minds
        if other is not None:
            a, b = np.concatenate((a, other[:, :2]), 1), np.concatenate((b, other[:, 1:]), 1)
            wide, some = np.r_[wide, WIDE[:2]], np.r_[some, True, True]
        # x, y, z by moments by pieces by poses
        a, b, e, hand, at = rows(a)[..., None], rows(b - a)[..., None], rows(E)[:, :, None], rows(T - E)[:, :, None], rows(at)[..., None, None]
        thick = wide.astype("f4")[:, None]
        gap = between(e, hand, a, b)
        deep = (thick + WIDE[1] - np.sqrt(products(gap, gap))).max(1)
        above = 0.5 * (e - at)
        far = between(at + above, above, a[:, :, some], b[:, :, some])
        deep = np.maximum(deep, (thick[some] + WIDE[0] - np.sqrt(products(far, far))).max(1))
        if not trunk:
            deep = np.maximum(deep, 0.0) + np.maximum(0.0, np.maximum(WIDE[0] - E[..., 1], WIDE[2] - T[..., 1]))
        return deep, np.concatenate((gap, far), 2).swapaxes(0, 1), np.r_[wide, wide[some]].astype("f4")

    def way(self, s, first, last, R, P, walls, other=None):
        """from the first pose to the last one while the body goes through these moments. Pauses again and again.
        walls: points -> how deep they are in the things around. -> the poses, and how deep it is in something at the worst; THROUGH, if it has to go
        through something"""
        every, count = np.concatenate((self.all[s], first[None], last[None])), len(self.all[s])
        cost, gaps = [], []
        for k in range(0, len(R), 2):
            now = slice(k, k + 2)
            c, g, wide = self.in_the_way(s, every, R[now], P[now], other=None if other is None else other[now])
            if walls:
                yield 1.5 * self.work
                C, at = R[now, CHEST], P[now, CHEST] + R[now, CHEST] @ (self.rig.rest[ARMS[s][1]] - self.rig.rest[CHEST])
                c = c + np.maximum(0.0, walls(at[:, None, None] + every[:, [2, 0, 3]] @ C.swapaxes(1, 2)[:, None])).max(2)
            cost += list(c)
            gaps += list(g)
            yield 1.5 * self.work
        cost = np.array(cost, "f4")
        moves = self.moves[s]
        ends = [self.move(p[None], every[:count])[0] for p in (first, last)]
        moves = np.block([[moves, ends[0][:, None]], [ends[1], np.inf]]).astype("f4")  # to which one, from which one
        sums, came = np.full(len(every), np.inf, "f4"), []
        sums[count] = 0.0
        for k in range(1, len(R)):
            new, back = np.full(len(every), np.inf, "f4"), np.zeros(len(every), int)
            left, right = np.flatnonzero(sums < sums.min() + TOO_BAD), np.arange(count) if k < len(R) - 1 else np.array([count + 1])
            right = right[cost[k, right] < cost[k, right].min() + 0.5 * TOO_BAD / DEEP]
            all_ = moves[np.ix_(np.minimum(right, count), left)] + sums[left]
            best = all_.argmin(1)
            least = all_[np.arange(len(right)), best]
            wrong = np.flatnonzero(passed(gaps[k - 1][:, :, left[best]], gaps[k][:, :, right], wide))
            if len(wrong):  # these look for another one to come from
                some = np.argpartition(all_[wrong], MANY, 1)[:, :MANY] if len(left) > MANY else np.tile(np.arange(len(left)), (len(wrong), 1))
                bad = np.take_along_axis(all_[wrong], some, 1) + THROUGH * passed(
                    gaps[k - 1][:, :, left[some]], gaps[k][:, :, right[wrong], None], wide
                )
                n = bad.argmin(1)
                best[wrong], least[wrong] = some[np.arange(len(wrong)), n], bad.min(1)
            back[right], new[right] = left[best], least + DEEP * cost[k, right]
            sums = new
            came.append(back)
            if k % 2 == 0:
                yield 2 * self.work
        ways = [count + 1]
        for back in came[::-1]:
            ways.append(int(back[ways[-1]]))
        ways = ways[::-1]
        through = any(passed(f[:, :, a], g[:, :, b], wide) for f, g, a, b in zip(gaps, gaps[1:], ways, ways[1:]))
        return every[ways], THROUGH if through else float(max(c[k] for c, k in zip(cost[2:-1], ways[2:-1])))

    def seen(self, s, poses, R, P):
        """the middle of the upper arm, elbow and finger tips in the room"""
        C, at = R[:, CHEST], P[:, CHEST] + R[:, CHEST] @ (self.rig.rest[ARMS[s][1]] - self.rig.rest[CHEST])
        return at[:, None] + np.stack((0.5 * poses[:, 2], poses[:, 2], poses[:, 3]), 1) @ C.swapaxes(1, 2)


def smooth(poses, many=61, soft=0.07):
    """-> wrist and direction of the elbow at many moments from the first pose to the last: without corners, from rest and to rest"""
    u, v = np.linspace(0, 1, len(poses)), np.linspace(0, 1, many)
    wrist, pole = poses[:, 0], poses[:, 1]
    far = np.sqrt(dots(wrist, wrist))
    lines = np.concatenate((units(wrist), pole, far[:, None]), 1)
    x = np.stack([np.interp(v, u, c) for c in lines.T], 1)
    n = int(2.5 * soft * many)
    bell = np.exp(-0.5 * (np.arange(-n, n + 1) / (soft * many)) ** 2)
    wide = np.concatenate((np.repeat(x[:1], n, 0), x, np.repeat(x[-1:], n, 0)))
    y = np.stack([np.convolve(c, bell / bell.sum(), "valid") for c in wide.T], 1)
    y += (x[0] - y[0]) * ((1 - v) ** 3)[:, None] + (x[-1] - y[-1]) * (v**3)[:, None]
    wrist = units(y[:, :3])
    return wrist * y[:, 6:], units(y[:, 3:6] - wrist * dots(wrist, y[:, 3:6])[:, None])
