"""What stays covered on Alex and Sam when they wear a dress and the suit gives way to skin: the fourth byte of `_MARKS`, see docs/formats.md.

    python examples/suit_marks.py examples/alex.glb

It changes the marks and the normals along the hems of a finished file, and nothing else. `make_sam.py` does the same for Sam.

There is no skin under the suit in either file; a shader draws skin in its place. Two zones always stay suit: the bust, and hips, seat and lap. Above,
the one of the bust ends below the necklines and armholes of the dresses, so that a dress shows skin and no suit. The mark is the distance from the
edge of the nearer zone, so whoever wants to cover more only has to draw the line farther out."""

import json
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

EDGE, STEPS = 55, 10  # the mark on the edge of a zone, and how much it grows with every cm away from it; less is inside
# All in metres, the same for both. The bust goes so far down from its foremost point, and round the side until so far before the shoulder joints; its
# corners are rounded over so many metres across and to the back
DOWN, SIDE = 0.125, 0.02
ROUND, DEEP = 0.15, 0.06
# How far down one can see the body in front past any of the seven dresses of NeuralCloth, all round the front, level and from 15 degrees above: the
# height at so many metres from the middle, measured on the sewn dresses. The zone ends SPARE below, but never nearer than CLEAR above the foremost point
ACROSS = (0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16)
SEEN = dict(
    alex=(1.301, 1.306, 1.318, 1.321, 1.318, 1.315, 1.285, 1.286, 1.303),
    sam=(1.279, 1.279, 1.290, 1.305, 1.275, 1.256, 1.228, 1.222, 1.218),
)
SPARE, CLEAR = 0.015, 0.03
# Hips, seat and lap: up from the hip joints, higher behind than in front as a pelvis is, and down from the crotch
ABOVE, TILT, BELOW = 0.10, 0.25, 0.045
EASE = 0.012  # from the hem, within which the suit takes over the normals of the skin


def landmarks(points, faces, joints):
    """-> the foremost point of the bust, on the left and on the right in one, the depth of its edge at the side, the hip joints and the crotch"""
    x = points[faces]
    across = (x[..., 0].min(1) <= 1e-4) & (x[..., 0].max(1) >= -1e-4)
    arms, legs = (np.mean([joints[f"{r}_{s}"] for s in "lr"], 0) for r in ("upper_arm", "thigh"))
    chest = x[(abs(x[..., 0]) > 0.04) & (x[..., 1] > (arms[1] + legs[1]) / 2)]
    tips = [max(chest[chest[:, 0] * side > 0], key=lambda p: p[2]) for side in (-1, 1)]
    return np.mean(np.abs(tips), 0), arms[2] + SIDE, legs, x[across][..., 1].min()


def upper(across, tip, seen):
    """how high the zone of the bust goes, so far from the middle: a line without corners, for the triangles are up to 7 cm long there"""
    x = np.arange(-0.25, 0.2501, 0.001)
    line = gaussian_filter1d(minimum_filter1d(np.interp(abs(x), ACROSS, seen) - SPARE, 7), 20)
    clear = tip[1] + np.sqrt(np.maximum(CLEAR**2 - (across - tip[0]) ** 2, 0))
    return np.maximum(np.interp(across, x, line), np.where(clear > tip[1], clear, 0))


def bust(p, tip, side, seen):
    """below 0 inside: a bowl that is open to the front, with its corners rounded"""
    across, middle = abs(p[..., 0]), tip[1] - DOWN / 4
    up = p[..., 1] - middle
    up = np.where(up > 0, up / (upper(across, tip, seen) - middle), -up / (0.75 * DOWN))
    wide = np.maximum(across - tip[0], 0) / ROUND
    deep = np.maximum(side + DEEP - p[..., 2], 0) / DEEP
    return (wide**3 + up**3 + deep**3) ** (1 / 3) - 1


def hips(p, legs, crotch):
    """below 0 inside: between two nearly level cuts"""
    return np.maximum(p[..., 1] - legs[1] - ABOVE + TILT * (p[..., 2] - legs[2]), crotch - BELOW - p[..., 1])


def edge(points, faces, zone):
    """places close together on the line where a zone ends, on the faces and not only between corners: those are up to 7 cm apart"""
    n = 12
    a, b = (v.ravel() for v in np.meshgrid(range(n + 1), range(n + 1)))
    grid = np.stack((a, b, n - a - b), 1)[a + b <= n]
    name = {tuple(g): i for i, g in enumerate(grid.tolist())}
    pairs = [(name[(i, j, k)], name[to]) for i, j, k in name for to in ((i + 1, j - 1, k), (i + 1, j, k - 1), (i, j + 1, k - 1)) if to in name]
    p = np.einsum("gk,fkd->fgd", grid / n, points[faces])
    v, (a, b) = zone(p), np.array(pairs).T
    f, k = np.nonzero((v[:, a] < 0) != (v[:, b] < 0))
    p, q, v, w = p[f, a[k]], p[f, b[k]], v[f, a[k], None], v[f, b[k], None]
    return p + (q - p) * v / (v - w)


def covered(points, faces, joints, seen):
    """the mark of each point, 0 to 255; faces: those of the suit. Points of other parts get 0"""
    marks, own, points = np.zeros(len(points), np.uint8), np.unique(faces), points.astype(float)
    tip, side, legs, crotch = landmarks(points, faces, joints)
    far = np.full(len(own), np.inf)
    for zone in (lambda p: bust(p, tip, side, seen), lambda p: hips(p, legs, crotch)):
        away = cKDTree(edge(points, faces, zone)).query(points[own])[0]
        far = np.minimum(far, np.where(zone(points[own]) < 0, -away, away))
    marks[own] = np.clip(np.round(EDGE + STEPS * 100 * far), 0, 255)
    return marks


def like_the_skin(points, normals, skin, theirs):
    """Along the hem, suit and skin have points at the same places. There the suit gets the normals of the skin, or one would see a crease once it is
    drawn as skin; further on it keeps its own"""
    place = lambda x: [tuple(p) for p in np.round(x * 1e5).astype(int).tolist()]
    at = dict(zip(place(skin), theirs))
    hem = np.array([i for i, p in enumerate(place(points)) if p in at])
    wanted = np.array([at[p] for p in place(points[hem])])
    far = np.linalg.norm(points[:, None] - points[hem], axis=2)
    near = np.exp(-(((far - far.min(1, keepdims=True)) / 0.004) ** 2))
    near[hem] = far[hem] < 1e-5
    t = np.clip(1 - far.min(1) / EASE, 0, 1)
    share = (t * t * (3 - 2 * t))[:, None]
    new = normals * (1 - share) + share * (near @ wanted) / near.sum(1, keepdims=True)
    return np.where(share > 0, new / np.linalg.norm(new, axis=1, keepdims=True), normals)


def evened(points, faces, normals, some):
    """The normals of some points between those of their neighbours, over both parts, the nearer ones counting more; all others are held. What was made
    apart and sewn together turns too fast there, and the light would show it as a line"""
    a, b = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), 1), axis=0).T
    a, b = np.r_[a, b], np.r_[b, a]
    a, b = a[some[a]], b[some[a]]
    near = 1 / np.linalg.norm(points[a] - points[b], axis=1).clip(1e-6)[:, None]
    normals = normals.copy()
    for _ in range(60):
        new = np.zeros_like(normals)
        np.add.at(new, a, near * normals[b])
        normals[some] = new[some] / np.linalg.norm(new[some], axis=1, keepdims=True)
    return normals


def islands(points, faces, skin, mark):
    """between two zones a strip can be left that touches no real skin: it stays suit as well"""
    one = np.unique(np.round(points * 1e5).astype(int), axis=0, return_inverse=True)[1].ravel()
    e = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    a, b = e[(mark[e] > EDGE).all(1)].T
    piece = connected_components(coo_matrix((np.ones(len(a)), (one[a], one[b])), (one.max() + 1,) * 2), directed=False)[1][one]
    hem = cKDTree(skin).query(points)[0] < 1e-5
    mark[(mark > EDGE) & ~np.isin(piece, piece[hem])] = EDGE


def main(path):
    data = bytearray(Path(path).read_bytes())
    size = struct.unpack("<I", data[12:16])[0]
    g = json.loads(data[20 : 20 + size])

    def read(i):
        a = g["accessors"][i]
        kind, wide = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]], {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        at = 28 + size + g["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(data, kind, a["count"] * wide, at).reshape(-1, wide)

    place, todo = {}, [(k, np.zeros(3)) for k in g["scenes"][0]["nodes"]]
    while todo:
        k, at = todo.pop()
        node = g["nodes"][k]
        place[node.get("name")] = at = at + node.get("translation", [0, 0, 0])
        todo += [(c, at) for c in node.get("children", [])]
    joints = {role: place[name] for role, name in g["extras"]["neural_character"]["roles"].items()}

    parts = {g["materials"][p["material"]]["name"]: p for m in g["meshes"] for p in m["primitives"]}
    x, normals, marks = (read(parts["suit"]["attributes"][k]) for k in ("POSITION", "NORMAL", "_MARKS"))
    skin, theirs = (read(parts["skin"]["attributes"][k]) for k in ("POSITION", "NORMAL"))
    marks[:, 3] = covered(x, read(parts["suit"]["indices"]).reshape(-1, 3).astype(int), joints, SEEN[Path(path).stem])
    islands(x, read(parts["suit"]["indices"]).reshape(-1, 3).astype(int), skin, marks[:, 3])
    normals[:] = like_the_skin(x, normals, skin, theirs)

    every, tris = np.concatenate((x, skin)), [read(parts[k]["indices"]).reshape(-1, 3).astype(int) for k in ("suit", "skin")]
    _, first, one = np.unique(np.round(every * 1e5).astype(int), axis=0, return_index=True, return_inverse=True)  # points of the hem are there twice
    one, own, others = one.ravel(), np.zeros(len(first), bool), np.zeros(len(first), bool)
    own[one[: len(x)]], others[one[len(x) :]] = True, True
    faces = one[np.concatenate((tris[0], tris[1] + len(x)))]
    new = evened(every[first].astype(float), faces, np.concatenate((normals, theirs))[first].astype(float), own & others)[one]
    hem = (own & others)[one]
    normals[hem[: len(x)]], theirs[hem[len(x) :]] = new[: len(x)][hem[: len(x)]], new[len(x) :][hem[len(x) :]]
    Path(path).write_bytes(data)
    print(f"{path}: {np.mean(marks[:, 3] <= EDGE):.0%} of the points of the suit always stay suit")


if __name__ == "__main__":
    main(sys.argv[1])
