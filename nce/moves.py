"""A few movements made of rules, for any character: nothing recorded, nothing learned. They are here so that one can see how movements
flow into each other; better ones come from NeuralMotion or from your own .motion.json files.

    python -m nce.moves examples/sam.glb examples/moves      writes them as files"""

import sys
from pathlib import Path

import numpy as np

from .limbs import Moment, Way
from .motion import Motion
from .rig import ARMS, MAIN, SIDE, Rig
from .turns import UP, ease, level, quats, rot, unit

FPS = 30
LEFT, AHEAD = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])


class Maker:
    """takes the way a character stands and changes it"""

    def __init__(self, rig):
        self.rig, self.stand = rig, Moment.of(rig, rig.stand, rig.base)
        self.shoulder = [rig.J[a[1]] - rig.J[0] for a in ARMS]

    def moment(self, down=0.0, aside=0.0, ahead=0.0, trunk=(0, 0, 0, 0, 0), turn=0.0, tilt=0.0, feet=(None, None), hands=(None, None)):
        """down, aside, ahead: how far the hips go, metres; trunk: how far hips, spine, chest, neck and head are bent ahead; turn, tilt: of the
        chest to the left, to the right side; feet: where they go from where they stand; hands: (place from the shoulder, fingers, palm, elbow)"""
        m = Moment.of(self.rig, self.rig.stand, self.rig.base)
        m.places[0] += [aside, -down, ahead]
        for k, a in enumerate(trunk):
            u = (0.0, 0.5, 1.0, 0.6, 0.3)[k]
            m.turns[k] = rot(UP * turn * u) @ rot(AHEAD * tilt * u) @ rot(LEFT * a) @ m.turns[k]
        for s, by in enumerate(feet):
            if by is not None:
                m.places[1 + s] += by
        for s, hand in enumerate(hands):
            C = m.turns[2]
            S = m.places[0] + C @ (self.shoulder[s])
            if hand is None:  # it hangs, and goes along with the chest
                hang = self.stand.places[3 + s] - self.stand.places[0] - self.shoulder[s]
                m.places[3 + s] = S + rot(LEFT * 0.6 * trunk[2]).T @ C @ hang
                m.turns[7 + s] = C @ self.stand.turns[7 + s]
                m.poles[2 + s] = C @ self.stand.poles[2 + s]
                continue
            at, point, palm, elbow = (C @ (np.array(v, float) * [SIDE[s], 1, 1]) for v in hand)
            m.places[3 + s] = S + at * self.rig.arm[s] / 0.475
            x = unit(point) * SIDE[s]
            y = -unit(palm - unit(point) * (palm @ unit(point)))
            m.turns[7 + s] = np.stack((x, y, np.cross(x, y)), 1)
            m.poles[2 + s] = elbow
        return m

    # ---- the movements: (seconds, moments, does it go round) ----
    def idle(self):
        a = self.moment(0.004, 0.018, trunk=(0, 0.01, 0.02, 0, 0), tilt=0.03, turn=0.03)
        b = self.moment(0.004, -0.018, trunk=(0, 0.0, 0.0, 0, 0), tilt=-0.03, turn=-0.03)
        return (0.0, 3.0, 6.0), [a, b, a], True

    def wave(self):
        hand = lambda out: ((0.24 + out, 0.16, 0.14), (0.05 + 3 * out, 1.0, 0.05), (0.0, 0.0, 1.0), (0.9, -0.6, -0.1))
        up = lambda out: self.moment(0.0, -0.012, trunk=(0, 0, -0.02, 0, 0), tilt=0.02, hands=(None, hand(out)))
        s = self.moment()
        return (0.0, 0.8, 1.05, 1.3, 1.55, 1.8, 2.05, 2.9), [s, up(0.0), up(0.07), up(-0.07), up(0.07), up(-0.07), up(0.02), s], True

    def squat(self):
        ahead = ((0.02, 0.0, 0.40), (0.0, 0.1, 1.0), (-0.3, -1.0, 0.0), (0.6, -0.8, 0.0))
        L, s = float(self.rig.leg.mean()), self.moment()
        low = self.moment(0.42 * L, 0.0, -0.17 * L, (0.62, 0.66, 0.62, 0.35, 0.10), hands=(ahead, ahead))
        half = self.moment(0.16 * L, 0.0, -0.09 * L, (0.32, 0.34, 0.32, 0.18, 0.05), hands=(ahead, ahead))
        return (0.0, 0.7, 1.3, 1.6, 2.2, 3.0), [s, half, low, low, half, s], True

    def step_touch(self):
        """a step to the side, the other foot beside it, and back"""
        far = 0.30
        fist = lambda s, up: ((0.10, -0.24 + up, 0.20), (-0.2, 0.35, 1.0), (-1.0, 0.1, 0.0), (0.6, -0.8, -0.5))
        apart, over = np.array([far, 0, 0]), np.array([far, 0, 0])
        beat = lambda x, l, r, low, up: self.moment(
            low, x, 0.0, (0.05, 0.04, 0.03, 0, 0), 0.06 * up, 0.04 * up, (l, r), (fist(0, 0.05 * up), fist(1, -0.05 * up))
        )
        m = [
            beat(far, over, apart * 0.94, 0.025, 1.0),
            beat(0.5 * far, over, 0 * apart, 0.05, 0.0),
            beat(0.0, 0.06 * apart, 0 * apart, 0.025, -1.0),
            beat(0.5 * far, over, 0 * apart, 0.05, 0.0),
        ]
        return (0.0, 0.55, 1.1, 1.65, 2.2), [m[2], m[3], m[0], m[1], m[2]], True

    def bow(self):
        s = self.moment()
        low = self.moment(0.0, 0.0, -0.09, (0.48, 0.62, 0.70, 0.62, 0.55))
        return (0.0, 1.1, 1.7, 2.8), [s, low, low, s], False

    def stretch(self):
        up = lambda s: ((0.06, 0.44, 0.02), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (1.0, 0.0, -0.2))
        s = self.moment()
        out = lambda k: ((0.42, 0.10, 0.06), (1.0, 0.3, 0.0), (0.0, 0.3, 1.0), (0.2, -1.0, -0.3))
        high = lambda tilt: self.moment(0.0, -0.10 * tilt, 0.0, (-0.02, -0.05, -0.08, -0.12, -0.15), 0.0, tilt, hands=(up(0), up(1)))
        wide = self.moment(hands=(out(0), out(1)))
        return (0.0, 0.8, 1.6, 2.4, 3.2, 4.0, 4.8), [s, wide, high(0.10), high(-0.10), high(0.0), wide, s], False


ALL = {"idle": "Stand at ease", "wave": "Wave", "squat": "Squat", "step_touch": "Step touch", "bow": "Bow", "stretch": "Stretch"}


def make(rig, name):
    """one of these movements for this character"""
    if name not in ALL:
        raise ValueError(f"no movement is called {name!r}; there are {', '.join(ALL)}")
    return woven(rig, name, *getattr(Maker(rig), name)())


def woven(rig, name, times, moments, loop):
    """a movement out of moments and the seconds at which they are reached"""
    way = Way(rig, times, moments, loop)
    long = way.long * rig.beat
    n = max(2, round(long * FPS)) + (not loop)
    turns, hips = [], []
    bones = [j for j in range(len(MAIN)) if rig.real[j] >= 0]  # fingers go along with the hand
    feet = [np.stack([m.places[1 + s] for m in moments]) for s in (0, 1)]
    for k in range(n):
        t = way.long * k / (n if loop else n - 1)
        m = way.moment(t)
        for s in (0, 1):  # a foot that goes somewhere else is lifted on its way
            i = min(int(np.searchsorted(times, t, side="right")) - 1, len(times) - 2)
            far = float(np.linalg.norm(level(feet[s][i + 1] - feet[s][i])))
            u = (t - times[i]) / (times[i + 1] - times[i])
            m.places[1 + s] = feet[s][i] + (feet[s][i + 1] - feet[s][i]) * ease(u) + UP * min(0.05, 0.25 * far) * np.sin(np.pi * u) ** 2
        R, h = m.pose(rig)
        turns.append(quats(R[bones]))
        hips.append(h / rig.rest[0, 1])
    about = dict(author="made of rules by NeuralCharacterEngine", licence="CC0-1.0")
    return Motion([rig.names[j] for j in bones], turns, hips, FPS, loop, name, about=about)


def main(character, folder):
    from .character import load

    rig, folder = Rig(load(character)), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ALL:
        m = make(rig, name)
        m.save(folder / f"{name}.motion.json")
        print(f"{name}: {m.seconds:.1f} s, {(folder / f'{name}.motion.json').stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
