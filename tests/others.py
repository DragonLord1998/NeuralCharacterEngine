"""The characters of the tests: Alex, Sam, and others made out of Sam by longer legs, a wider trunk, other names, more bones and fewer."""

from functools import lru_cache
from pathlib import Path

import numpy as np

import nce
from nce import Character

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def shaped(c, height, legs=1.0, arms=1.0, trunk=1.0, wide=1.0):
    """the same skeleton with other proportions. legs, arms, trunk: how much longer; wide: how much thicker; height in metres"""
    S = np.ones((len(c.names), 3))
    for j in range(len(c.names)):
        chain, k = [], j
        while k >= 0:
            chain.append(k)
            k = c.parent[k]
        part = next(
            (r for r in ("head", "hand", "upper_arm", "foot", "thigh") if any(c.roles.get(f"{r}{s}") in chain for s in ("", "_l", "_r"))), "trunk"
        )
        S[j] = {
            "head": (1, 1, 1),
            "hand": (1, 1, 1),
            "foot": (wide**0.5, 1, 1),
            "upper_arm": (arms, wide, wide),
            "thigh": (wide, legs, wide),
            "trunk": (wide, trunk, wide),
        }[part]
    J = np.zeros_like(c.joints)
    for j, p in enumerate(c.parent):
        J[j] = c.joints[j] if p < 0 else J[p] + S[p] * (c.joints[j] - c.joints[p])
    points = sum(c.weights[:, [k]] * (S[c.bones[:, k]] * (c.points - c.joints[c.bones[:, k]]) + J[c.bones[:, k]]) for k in range(c.bones.shape[1]))
    s = height / np.ptp(points[:, 1])
    return Character(c.names, c.parent, J * s, points * s, c.faces, c.bones, c.weights, parts=c.parts)


def renamed(c, more=True):
    """names as another program writes them, in another order. more: extra bones in the middle of limbs and trunk; otherwise as few as
    possible: no collar bones, no toes, no fingers, no eyes"""
    names, parent, J, bones, weights = list(c.names), list(c.parent), list(c.joints), c.bones.copy(), c.weights.copy()
    role = {j: r for r, j in c.roles.items()}
    words = dict(
        collar="Shoulder", upper_arm="Arm", forearm="ForeArm", hand="Hand", thigh="UpLeg", shin="Leg", foot="Foot", toes="ToeBase", eye="Eye"
    )
    trunk = dict(hips="Hips", spine="Spine", chest="Spine2", neck="Neck", head="Head")
    keep = []
    for j, n in enumerate(names):
        r = role.get(j, n)
        side, base = {"l": "Left", "r": "Right"}.get(r[-1]) if r[-2:] in ("_l", "_r") else None, r[:-2]
        if side:
            finger = base[-1].isdigit()
            names[j] = "rig:" + side + (f"Hand{base[:-2].title().replace('Little', 'Pinky')}{base[-1]}" if finger else words[base])
            keep.append(not finger and base not in ("collar", "toes", "eye"))
        else:
            names[j] = "rig:" + trunk.get(r, "Spine1")
            keep.append(r in trunk)
    if more:
        for r in ("upper_arm_l", "upper_arm_r", "thigh_l", "thigh_r", "shin_l", "shin_r", "neck"):
            a = c.roles[r]
            b = next(k for k in range(len(c.parent)) if c.parent[k] == a)
            new = len(names)
            names.append(names[a] + "Twist" if r != "neck" else "rig:Neck1")
            parent.append(a)
            parent[b] = new
            J.append((J[a] + J[b]) / 2)
            t = (c.points - J[a]) @ (J[b] - J[a]) / ((J[b] - J[a]) @ (J[b] - J[a]))
            for k in range(bones.shape[1]):
                bones[(bones[:, k] == a) & (t > 0.5), k] = new
    else:
        up = lambda j: j if keep[j] else up(parent[j])
        to = {j: k for k, j in enumerate(j for j in range(len(names)) if keep[j])}
        bones = np.vectorize(lambda j: to[up(j)])(bones)
        parent = [to[up(parent[j])] if parent[j] >= 0 else -1 for j in to]
        names, J = [names[j] for j in to], [J[j] for j in to]
    mixed = np.random.default_rng(3).permutation(len(names))  # the order of the bones in the file says nothing
    back = np.argsort(mixed)
    parent = [back[parent[j]] if parent[j] >= 0 else -1 for j in mixed]
    return Character([names[j] for j in mixed], parent, np.array(J)[mixed], c.points, c.faces, back[bones], weights, parts=c.parts)


@lru_cache
def character(which):
    if which in ("alex", "sam"):
        return nce.load(EXAMPLES / f"{which}.glb")
    c = character("sam")
    return {
        "small": lambda: shaped(c, 1.45, legs=0.94),
        "tall": lambda: shaped(c, 1.95, legs=1.12, arms=1.06),
        "heavy": lambda: shaped(c, 1.70, legs=0.97, wide=1.28),
        "more bones": lambda: renamed(c, True),
        "few bones": lambda: renamed(c, False),
    }[which]()


ALL = ("alex", "sam", "small", "tall", "heavy", "more bones", "few bones")
