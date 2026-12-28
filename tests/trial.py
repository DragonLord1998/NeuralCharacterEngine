"""What tests/browser.mjs lets a character do, natively and in the WebAssembly of a browser: always the same, so that both can be compared.

python tests/trial.py examples/sam.glb"""

import json
import sys
from pathlib import Path


def trial(path):
    """{name: [[x, y, z of the hips, of the head and of the left hand] for some moments, state at the end]}"""
    import nce

    c = nce.load(path)
    e, out = nce.Engine(c), {}
    look = [c.roles[r] for r in ("hips", "head", "hand_l")]

    def run(name, moments):
        rows = []
        for k in range(moments):
            e.step(1 / 60)
            if k % 10 == 9:
                rows.append([round(float(v), 6) for v in e.places[look].ravel()])
        out[name] = [rows, e.state]

    run("standing", 60)
    e.play("wave")
    run("a movement", 120)
    e.play("squat")
    run("another one", 60)
    e.walk((1.2, 0.8), 1.0)
    run("walking", 180)
    e.place(0, 0, 0)
    run("standing again", 30)
    e.push("chest", None, (0, 0, 180))
    run("a push", 30)
    run("after it", 150)
    e.push("chest", None, (700, 0, 300))
    run("a fall", 60)
    run("on the floor and up", 600)
    e.place(0, 0, 0)
    e.boxes([[0, 0.45, 0.62, 1.2, 0.9, 0.5, 0]])
    e.push("chest", None, (0, 0, 260))
    run("against a box", 40)
    run("and away from it", 260)
    return out


def twins(path):
    """Only in a browser: how far what is worked out in JavaScript is from the Python it stands for, in the same moments"""
    from time import perf_counter

    import nce
    import numpy as np
    from nce import browser, living
    from nce.rig import placed

    e, out = nce.Engine(nce.load(path)), {}

    far, took = 0.0, [0.0, 0.0]
    playing = {name: e.motion(name) for name in ("wave", "squat", "stretch", "step_touch")}
    for a, b in (("wave", "squat"), ("stretch", "step_touch"), ("squat", "stretch")):
        for heading in (0.0, 1.5, 3.0, 3.13, 3.15, 3.3, -2.0):  # where they are half a turn apart, the shorter way changes
            both = browser.Fade.__base__(e.rig), browser.Fade(e.rig)
            for k in range(25):
                A, B, got = playing[a].at(k / 30), placed(e.rig, *playing[b].at(k / 30), (0.4, 0.1, heading)), []
                for i, fade in enumerate(both):
                    t = perf_counter()
                    got.append(np.concatenate([np.ravel(x) for x in fade.mix(A, B, k / 24)]))
                    took[i] += perf_counter() - t
                far = max(far, float(np.abs(got[0] - got[1]).max()))
    out["from one movement into another"] = [far, 1e-7, *took]

    pulls, spent = [0.0], [0.0, 0.0]

    class Both(browser.Balance):
        def __init__(self, b):
            super().__init__(b)
            self.python = browser.Balance.__base__(b)

        def solve(self, wishes, feet):
            t0 = perf_counter()
            self.python.given[:] = self.given
            one = self.python.solve(wishes, feet)
            t1 = perf_counter()
            other = super().solve(wishes, feet)
            spent[0], spent[1] = spent[0] + t1 - t0, spent[1] + perf_counter() - t1
            pulls.append(float(np.abs(one - other).max()))
            return other

    usual, living.Balance = living.Balance, Both
    e = nce.Engine(nce.load(path))
    living.Balance = usual
    for force in ((0, 0, 250), (200, 0, -150), (500, 0, 500)):
        e.push("chest", None, force)
        for _ in range(60):
            e.step(1 / 30)
    out["how the joints pull, Nm"] = [max(pulls), 0.01, *spent]

    from scipy.spatial import cKDTree

    x, y = e.rig.v, e.rig.v[::7] + 0.01
    d, i = cKDTree(x).query(y, 3)
    all_ = np.stack([np.sort(np.linalg.norm(x - p, axis=1))[:3] for p in y])
    out["nearest points"] = [float(max(np.abs(d - all_).max(), np.abs(np.linalg.norm(x[i] - y[:, None], axis=2) - d).max())), 1e-12, 0, 0]
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    print(json.dumps(trial(sys.argv[1])))
