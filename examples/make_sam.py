"""Makes the free example character "Sam" from the body data of MakeHuman, which is CC0 (https://github.com/makehumancommunity/makehuman, LICENSE.ASSETS.md).

    python examples/make_sam.py [folder for the downloads]

Sam is an average adult, halfway between the six young adults of MakeHuman, and wears a short suit that is part of the model.
163 bones become 54: the ones a character needs, with fingers and eyes."""

import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nce.gltf import Writer  # noqa: E402
from suit_marks import SEEN, covered  # noqa: E402

FROM = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/"
WHO = [f"targets/macrodetails/{a}-{g}-young.target" for a in ("african", "asian", "caucasian") for g in ("female", "male")]
SUIT, SKIN, EYES = 0, 1, 2
LOOK = (("suit", (0.05, 0.10, 0.17), 0.85), ("skin", (0.62, 0.40, 0.29), 0.5), ("eyes", (0.75, 0.75, 0.73), 0.2))

# our bone: the one it hangs on, where it begins, and the bones of MakeHuman it takes over
BONES = {
    "hips": (None, "root____tail", r"root|pelvis\..|pelvis"),
    "spine": ("hips", "spine05____tail", r"spine0[54]"),
    "belly": ("spine", "spine03____head", r"spine03"),
    "chest": ("belly", "spine02____head", r"spine0[21]|breast\.."),
    "neck": ("chest", "neck01____head", r"neck0\d"),
    "head": ("neck", "head____head", r"head|jaw|special.*|levator.*|oculi.*|orbicularis.*|oris.*|risorius.*|temporalis.*|tongue.*"),
}
for s in "LR":
    t = s.lower()
    BONES |= {
        f"eye_{t}": ("head", f"eye.{s}____head", rf"eye\.{s}"),
        f"collar_{t}": ("chest", f"clavicle.{s}____head", rf"(clavicle|shoulder01)\.{s}"),
        f"upper_arm_{t}": (f"collar_{t}", f"upperarm01.{s}____head", rf"upperarm0\d\.{s}"),
        f"forearm_{t}": (f"upper_arm_{t}", f"lowerarm01.{s}____head", rf"lowerarm0\d\.{s}"),
        f"hand_{t}": (f"forearm_{t}", f"wrist.{s}____head", rf"(wrist|metacarpal\d)\.{s}"),
        f"thigh_{t}": ("hips", f"upperleg01.{s}____head", rf"upperleg0\d\.{s}"),
        f"shin_{t}": (f"thigh_{t}", f"lowerleg01.{s}____head", rf"lowerleg0\d\.{s}"),
        f"foot_{t}": (f"shin_{t}", f"foot.{s}____head", rf"foot\.{s}"),
        f"toes_{t}": (f"foot_{t}", f"toe2-1.{s}____head", rf"toe\d-\d\.{s}"),
    }
    for i, f in enumerate(("thumb", "index", "middle", "ring", "little"), 1):
        for k in (1, 2, 3):
            BONES[f"{f}_{k}_{t}"] = (f"hand_{t}" if k == 1 else f"{f}_{k - 1}_{t}", f"finger{i}-{k}.{s}____head", rf"finger{i}-{k}\.{s}")


def fetch(name, folder):
    p = folder / name.replace("/", "_")
    if not p.exists():
        with urllib.request.urlopen(FROM + name, timeout=60) as r:
            p.write_bytes(r.read())
    return p.read_text()


def smooth(x, f, on, rounds):
    """the middle of its neighbours, again and again, only for these points"""
    e = np.concatenate([f[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))])
    e = np.unique(np.sort(e, 1), axis=0)
    many = np.bincount(e.ravel(), minlength=len(x))[:, None]
    for _ in range(rounds):
        s = np.zeros_like(x)
        np.add.at(s, e[:, 0], x[e[:, 1]])
        np.add.at(s, e[:, 1], x[e[:, 0]])
        x = np.where(on[:, None], 0.5 * x + 0.5 * s / np.maximum(many, 1), x)
    return x


def normals(x, tri):
    n = np.zeros_like(x)
    c = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    for k in range(3):
        np.add.at(n, tri[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def rounded(x, tri, on, wide=0.26, full=0.35, end=0.7):
    """Firm fabric spans smoothly over the tips of the chest. Around the foremost of these points on each side every point moves
    onto a curved surface through its neighbourhood: wholly up to `full` from there, and less and less until `end`. In decimetres."""
    n, new = normals(x, tri), x.copy()
    around = np.linalg.norm(np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), axis=1)
    area = np.bincount(tri.ravel(), np.repeat(around, 3), len(x))  # points stand closer at the tips, and must not count for more there
    for side in (1, -1):
        mine = np.flatnonzero(on & (x[:, 0] * side > 0))
        d = x[mine] - x[mine[x[mine, 2].argmax()]]
        close = np.linalg.norm(d, axis=1) < 0.4
        out = n[mine[close & (n[mine, 2] > 0.2)]].mean(0)
        out /= np.linalg.norm(out)
        a = np.cross(out, [0, 1.0, 0])
        a /= np.linalg.norm(a)
        flat, high = np.c_[d @ a, d @ np.cross(out, a)], d @ out
        far = np.linalg.norm(flat, axis=1)
        near = (n[mine] @ out > 0.1) & (abs(high) < 0.9) & (far < end + 3 * wide)
        for i in np.flatnonzero(near & (far < end)):
            e = flat[near] - flat[i]
            w = np.sqrt(area[mine[near]] * np.exp(-(e**2).sum(1) / 2 / wide**2))[:, None]
            surface = np.c_[np.ones(len(e)), e, e**2, e[:, :1] * e[:, 1:]]
            there = np.linalg.lstsq(surface * w, high[near] * w[:, 0], rcond=None)[0][0]
            t = np.clip((far[i] - full) / (end - full), 0, 1)
            new[mine[i]] += out * (there - high[i]) * (1 - t * t * (3 - 2 * t))
    return new


def lips(uv):
    """how much each point belongs to the lips, 0 to 255: found by the unwrapping, which is the same for every body made from MakeHuman's base mesh"""
    across = abs(uv[:, 1] - 0.5168) / 0.0218  # 0 in the middle, 1 at the corner of the mouth
    down = uv[:, 0] - 0.9095  # along the face; 0 where the lips meet
    round_ = np.maximum(1 - across**2, 1e-9)
    wide = np.where(down < 0, 0.0142 * round_**0.7, 0.0165 * round_**0.6)
    return np.round(255 * np.where(across < 1, np.clip((1.12 - abs(down) / wide) / 0.24, 0, 1), 0)).astype(np.uint8)


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    x, uv, faces, group = [], [], defaultdict(list), None
    for line in fetch("3dobjs/base.obj", folder).splitlines():
        w = line.split()
        if line.startswith("v "):
            x.append([float(a) for a in w[1:4]])
        elif line.startswith("vt "):
            uv.append([float(a) for a in w[1:3]])
        elif line.startswith("g "):
            group = w[1]
        elif line.startswith("f "):
            faces[group].append([[int(a) - 1 for a in c.split("/")[:2]] for c in w[1:]])
    x, uv = np.array(x), np.array(uv)
    for name in WHO:
        for line in fetch(name, folder).splitlines():
            if line and line[0] != "#":
                i, *d = line.split()
                x[int(i)] += np.array(d, float) / len(WHO)
    rig, given = json.loads(fetch("rigs/default.mhskel", folder)), json.loads(fetch("rigs/default_weights.mhw", folder))["weights"]
    place = {n: x[i].mean(0) for n, i in rig["joints"].items()}
    joints = np.array([place[b[1]] for b in BONES.values()])
    W = np.zeros((len(x), len(BONES)))
    for n, rows in given.items():
        k = next(k for k, b in enumerate(BONES.values()) if re.fullmatch(b[2], n))
        for i, w in rows:
            W[int(i), k] += w
    names = list(BONES)
    for t in "lr":  # the eyeballs hang on the eyes alone
        W[np.unique([c[0] for f in faces[f"helper-{t}-eye"] for c in f])] = np.eye(len(names))[names.index(f"eye_{t}")]

    body = np.array([[c[0] for c in f] for f in faces["body"]])
    # the suit: trunk, upper arms halfway to the elbow, thighs halfway to the knee; smoothed and a little off the skin, like fabric
    J = dict(zip(names, joints))
    main_bone = W.argmax(1)
    along = lambda a, b: (x - J[a]) @ (J[b] - J[a]) / ((J[b] - J[a]) @ (J[b] - J[a]))
    is_ = lambda *n: np.isin(main_bone, [names.index(k) for k in n])
    suit = is_("hips", "spine", "belly", "chest", "collar_l", "collar_r") & (np.linalg.norm((x - J["neck"]) * [1, 0.8, 1], axis=1) > 0.95)
    for t in "lr":
        suit |= is_(f"upper_arm_{t}") & (along(f"upper_arm_{t}", f"forearm_{t}") < 0.5)
        suit |= is_(f"thigh_{t}") & (along(f"thigh_{t}", f"shin_{t}") < 0.5)
    used = np.zeros(len(x), bool)
    used[body] = True
    suit &= used
    x = smooth(x, body, suit, 14)
    tri = np.concatenate((body[:, [0, 1, 2]], body[:, [0, 2, 3]]))
    x += normals(x, tri) * np.where(suit, 0.05, 0)[:, None]
    x = rounded(x, tri, suit & is_("chest", "belly", "collar_l", "collar_r"))

    parts = []
    on = suit[body].sum(1) >= 3
    quads = {
        SUIT: [f for f, s in zip(faces["body"], on) if s],
        SKIN: [f for f, s in zip(faces["body"], on) if not s],
        EYES: faces["helper-l-eye"] + faces["helper-r-eye"],
    }
    corner, number = [], {}
    for k, q in quads.items():
        t = []
        for f in q:
            c = [number.setdefault((k, a, b), len(number)) for a, b in f]
            t += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] if len(c) == 4 and c[2] != c[3] else [c[:3]]
        parts.append(np.array(t))
    corner = np.array(list(number))
    p = x[corner[:, 1]] * 0.1  # decimetres to metres
    every = np.concatenate(
        [np.array([[c[0] for c in f][:3] for f in q] + [[f[0][0], f[2][0], f[3][0]] for f in q if len(f) == 4]) for q in quads.values()]
    )
    n = normals(x, every)[corner[:, 1]]
    low = p[:, 1].min()
    p[:, 1] -= low
    joints = joints * 0.1 - [0, low, 0]

    w4 = np.argsort(-W, 1)[:, :4]
    s4 = np.take_along_axis(W, w4, 1)
    s4 /= s4.sum(1, keepdims=True).clip(1e-9)
    s4 = np.round(s4 * 65535).astype(int)
    s4[:, 0] += 65535 - s4.sum(1)

    g = Writer()
    up = [names.index(b[0]) if b[0] else -1 for b in BONES.values()]
    nodes = [dict(name=k, translation=(joints[i] - (joints[up[i]] if up[i] >= 0 else 0)).round(6).tolist()) for i, k in enumerate(names)]
    for i, u in enumerate(up):
        if u >= 0:
            nodes[u].setdefault("children", []).append(i)
    bind = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
    bind[:, 3, :3] = -joints  # by columns, as glTF wants it
    a = dict(POSITION=g.add(p.astype(np.float32), target=34962), NORMAL=g.add(n.astype(np.float32), target=34962))
    uv = (uv[corner[:, 2]] * [1, -1] + [0, 1]).astype(np.float32)
    a["TEXCOORD_0"] = g.add(uv, target=34962)
    a["JOINTS_0"] = g.add(w4[corner[:, 1]].astype(np.uint8), target=34962)
    a["WEIGHTS_0"] = g.add(s4[corner[:, 1]].astype(np.uint16), normalized=True, target=34962)
    marks = np.zeros((len(p), 4), np.uint8)  # lip, nail, moist, and how far from what the suit always covers
    marks[:, 0] = np.where(corner[:, 0] == SKIN, lips(uv), 0)
    marks[:, 3] = covered(p, np.asarray(parts[SUIT]), dict(zip(names, joints)), SEEN["sam"])
    a["_MARKS"] = g.add(marks, normalized=True, target=34962)
    mesh = dict(
        name="sam",
        primitives=[
            dict(attributes=a, indices=g.add(t.astype(np.uint16 if len(p) < 65536 else np.uint32).ravel(), target=34963), material=k)
            for k, t in enumerate(parts)
        ],
    )
    look = [dict(name=n, pbrMetallicRoughness=dict(baseColorFactor=[*c, 1], metallicFactor=0, roughnessFactor=r)) for n, c, r in LOOK]
    out = Path(__file__).with_name("sam.glb")
    roles = {n: n for n in names if n != "belly"}
    g.save(
        out,
        asset=dict(version="2.0", generator="make_sam.py", copyright="CC0 1.0, made from the body data of MakeHuman"),
        scene=0,
        scenes=[dict(nodes=[0, len(names)])],
        nodes=[*nodes, dict(name="sam", mesh=0, skin=0)],
        meshes=[mesh],
        materials=look,
        skins=[dict(joints=list(range(len(names))), inverseBindMatrices=g.add(bind.reshape(-1, 16)), skeleton=0)],
        extras=dict(neural_character=dict(version=1, roles=roles)),
    )
    print(f"{out}: {len(p):,} points, {sum(map(len, parts)):,} triangles, {len(names)} bones, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache" / "neural-character-engine")
