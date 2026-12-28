"""The engine in a browser. Python is about five times slower there than usual, and two pieces take most of the time: how the joints have to
pull, and going over from one movement into another. There they are worked out in JavaScript (js/sums.js, js/limbs.js), by the same steps:

    from nce import browser
    browser.install()

It needs the stand-in for MuJoCo that lies in js/python, and its bridge (js/physics.js). tests/browser.mjs compares everything with the
Python that runs elsewhere."""

import json

import js
import mujoco
import numpy as np
from pyodide.ffi import to_js

from . import body, limbs, living
from .rig import ARMS, CHEST, HEAD, HIPS, LEGS, NECK, SPINE


def plain(**x):
    """a dict as an object of JavaScript"""
    return to_js(x, dict_converter=js.Object.fromEntries)


class Balance(body.Balance):
    def __init__(self, b):
        super().__init__(b)
        self.joints, self.wide = len(body.PARTS) - 1, self.n + 2
        self.out = np.zeros(4 * self.joints + 6)
        self.id = mujoco.BRIDGE.balance(
            self.d.id,
            plain(
                feet=[k + 1 for k in body.FEET],
                soles=[s.tolist() for s in b.brim],
                total=b.total,
                most=b.most.tolist(),
                tired=body.TIRED,
                rub=self.RUB,
            ),
        )

    def follow(self, what, at, part):
        n = self.n
        o = np.empty(3 * n + 3)
        mujoco.BRIDGE.follow(self.d.id, what, mujoco.address(o), *at.tolist(), part + 1, n)
        return o[: 3 * n].reshape(3, n), o[3 * n :]

    def point(self, part, at):
        return self.follow(0, at, part)

    def turn(self, part):
        return self.follow(1, self.d.xpos[part + 1], part)

    def solve(self, wishes, feet):
        n, rows = self.n, sum(len(w) for w, _, _ in wishes)
        block = np.empty(rows * self.wide + n)
        t, k = block[: rows * self.wide].reshape(rows, self.wide), 0
        for w, J, a in wishes:
            m = len(w)
            t[k : k + m, :n], t[k : k + m, n], t[k : k + m, n + 1] = J, w, a
            k += m
        block[rows * self.wide :] = self.given
        if self.last is None:  # somebody has begun anew
            mujoco.BRIDGE.forget(self.id)
        mujoco.BRIDGE.solve(self.id, mujoco.address(block), rows, mujoco.address(self.out), n, float(feet[0]), float(feet[1]))
        q, self.last = self.joints, True
        self.effort = self.out[3 * q : 4 * q].copy()
        self.force[:] = self.out[4 * q :].reshape(2, 3)
        return self.out[: 3 * q].copy()


def figure(rig):
    """the bones as js/limbs.js wants them"""
    return dict(
        up=rig.up.tolist(),
        rest=rig.rest.tolist(),
        axes={str(j): a.ravel().tolist() for j, a in rig.axes.items()},
        legs=[list(l) for l in LEGS],
        arms=[list(a) for a in ARMS],
        kids=[[int(k) for k in rig.kids(j)] for j in range(len(rig.names))],
        **{k: getattr(rig, k).tolist() for k in ("thigh", "shin", "upper", "fore", "arm")},
        bends=[bool(b) for b in rig.bends],
        **dict(HIPS=HIPS, SPINE=SPINE, CHEST=CHEST, NECK=NECK, HEAD=HEAD),
    )


class Fade(limbs.Fade):
    def __init__(self, rig):
        super().__init__(rig)
        if not hasattr(rig, "in_js"):
            rig.in_js = mujoco.BRIDGE.limbs(plain(**figure(rig)))
        self.id = mujoco.BRIDGE.fade()

    def __del__(self):
        mujoco.BRIDGE.faded(self.id)

    def mix(self, A, B, u):
        if u >= 1:
            return B
        (R0, h0), (R1, h1), m = A, B, 9 * len(A[0])
        v = np.concatenate((R0.ravel(), h0, R1.ravel(), h1))
        mujoco.BRIDGE.mix(self.rig.in_js, self.id, mujoco.address(v), float(u))
        return v[:m].reshape(-1, 3, 3), v[m : m + 3]


def install():
    """before the first engine is made"""
    from . import engine

    living.Balance = body.Balance = Balance
    engine.Fade = limbs.Fade = Fade


class Door:
    """between a page and a module such as live.py. Only text and bytes go through it (js/start.js is on the other side)"""

    def __init__(self, world):
        self.world = world
        self.step = world.step

    def begin(self, files, options):
        self.world.begin({name: bytes(b) for name, b in files.to_py().items()}, json.loads(options))

    def give(self, name, data):
        self.world.give(name, data.to_bytes() if data else None)

    def say(self, orders):
        self.world.say(json.loads(orders))

    def news(self):
        """-> text with a list of heads, and all numbers behind each other; `size` says how many bytes belong to a head"""
        heads, data = [], []
        for head, numbers in self.world.news():
            if numbers is not None:
                head = dict(head, size=len(numbers))
                data.append(numbers)
            heads.append(head)
        return json.dumps(heads, separators=(",", ":")), b"".join(data)
