"""A character: its skin, its bones, and which bone is which.

Whatever pose the file was made in, here every character stands in the same one: upright, facing +z, its left at +x, arms level to
the sides with palms down, legs straight down. All turns in this series are counted from there, along the axes of the room. That is
why a movement made for one character fits another."""

import numpy as np

from . import roles as names_of
from .gltf import Glb
from .prepared import beside, read

X, Y, Z = np.eye(3)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def frame(a, b):
    """axes along a, and as near to b as they can be"""
    a = unit(a)
    b = unit(b - a * (a @ b))
    return np.stack((a, b, np.cross(a, b)), 1)


def arc(a, b):
    """the shortest turn from one direction to another"""
    a, b = unit(a), unit(b)
    n, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        n = unit(np.cross(a, X if abs(a[0]) < 0.9 else Y))
        return 2 * np.outer(n, n) - np.eye(3)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


class Character:
    """
    names, parent   of every bone; a parent always comes before its children
    roles           {'hips': 0, 'forearm_l': 9, ...}, see roles.py
    joints          where the bones begin, in the common pose, feet on the floor (metres)
    points, faces   the skin in the common pose; bones, weights: the four bones each point hangs on
    made            the turn that brings each bone from the pose of the file into the common pose
    hair            from a .glb file: its strands and what leads them (see hair_of), or None
    known           what was worked out about its body beforehand (see prepared.py), or None; so it has to be after a change of the skin or the bones
    uv, looks       from a .glb file: where each point lies on the pictures; {part: {'colour': (r, g, b), 'picture': (kind, bytes) or None}}
    """

    def __init__(self, names, parent, joints, points, faces, bones, weights, roles=None, parts=None):
        order = sorted(range(len(names)), key=lambda i: self.depth(parent, i))
        to = np.empty(len(names), int)
        to[order] = np.arange(len(names))
        self.names = [names[i] for i in order]
        self.parent = np.array([to[parent[i]] if parent[i] >= 0 else -1 for i in order])
        joints, points = np.asarray(joints, float)[order], np.asarray(points, float)
        self.faces, self.bones, self.weights = np.asarray(faces, np.int64), to[np.asarray(bones)], np.asarray(weights, float)
        self.weights = self.weights / np.maximum(self.weights.sum(1, keepdims=True), 1e-9)
        self.uv, self.looks, self.hair, self.known = np.zeros((len(points), 2)), {}, None, None
        self.parts = parts or [("skin", 0, len(self.faces))]  # (material, from, to) of the faces
        self.roles = names_of.find(self.names, list(self.parent), note=roles)
        names_of.check(self.roles, self.names, list(self.parent))
        r = self.roles
        # metres, and facing +z
        tall = np.ptp(points[:, 1])
        self.scale = 0.01 if tall > 40 else 0.1 if tall > 6 else 1.0
        left = joints[r["thigh_l"]] - joints[r["thigh_r"]]
        x, z = unit(left * [1, 0, 1])[[0, 2]]
        self.facing = np.array([[x, 0, z], [0, 1, 0], [-z, 0, x]])  # only round, never over
        self.file_joints = joints @ self.facing.T * self.scale
        self.file_points = points @ self.facing.T * self.scale
        self.upright()

    @staticmethod
    def depth(parent, i):
        n = 0
        while parent[i] >= 0:
            i, n = parent[i], n + 1
        return n

    # ---- into the common pose ----
    def upright(self):
        r, J, P = self.roles, self.file_joints, self.parent
        turn = {}
        for s, way in (("l", X), ("r", -X)):
            a, b, c = (J[r[f"{k}_{s}"]] for k in ("upper_arm", "forearm", "hand"))
            hinge = np.cross(b - a, c - b)
            if np.linalg.norm(hinge) > 0.12 * np.linalg.norm(b - a) * np.linalg.norm(c - b):  # the elbow is bent: it shows how the arm is turned
                to = frame(way, np.cross(way, Z))
                turn[r[f"upper_arm_{s}"]], turn[r[f"forearm_{s}"]] = to @ frame(b - a, hinge).T, to @ frame(c - b, hinge).T
            else:
                turn[r[f"upper_arm_{s}"]], turn[r[f"forearm_{s}"]] = arc(b - a, way), arc(c - b, way)
            f = {k: J[r[f"{k}_1_{s}"]] for k in names_of.FINGERS if f"{k}_1_{s}" in r}
            if "middle" in f and "index" in f and ("little" in f or "ring" in f):
                turn[r[f"hand_{s}"]] = frame(way, Z) @ frame(f["middle"] - c, f["index"] - f.get("little", f.get("ring"))).T
            a, b, c = (J[r[f"{k}_{s}"]] for k in ("thigh", "shin", "foot"))
            turn[r[f"thigh_{s}"]], turn[r[f"shin_{s}"]] = arc(b - a, -Y), arc(c - b, -Y)
            toes = self.ahead(s) * [1, 0, 1]
            turn[r[f"foot_{s}"]] = arc(unit(toes), Z)
        self.made = np.empty((len(P), 3, 3))
        for j, p in enumerate(P):  # every other bone goes along with the one it hangs on
            self.made[j] = turn[j] if j in turn else self.made[p] if p >= 0 else np.eye(3)
        for s in "lr":
            for k in ("collar",):
                if f"{k}_{s}" in r:
                    self.made[r[f"{k}_{s}"]] = np.eye(3)
        self.joints = J.copy()
        for j, p in enumerate(P):
            if p >= 0:
                self.joints[j] = self.joints[p] + self.made[p] @ (J[j] - J[p])
        self.points = self.skin(np.broadcast_to(np.eye(3), self.made.shape), self.joints)
        down = self.points[:, 1].min()
        self.joints[:, 1] -= down
        self.points[:, 1] -= down
        self.height = float(self.points[:, 1].max())
        self.tall = float(self.joints[r["hips"], 1])  # how high the hips are: movements are measured in this

    def ahead(self, s):
        """where a foot points in the file: to its toes, or to the point of it that is furthest from the ankle"""
        r, J = self.roles, self.file_joints
        if f"toes_{s}" in r:
            return J[r[f"toes_{s}"]] - J[r[f"foot_{s}"]]
        own = self.file_points[self.bones[np.arange(len(self.bones)), self.weights.argmax(1)] == r[f"foot_{s}"]] - J[r[f"foot_{s}"]]
        return own[np.linalg.norm(own * [1, 0, 1], axis=1).argmax()]

    # ---- in any pose ----
    def places(self, turns, hips=None):
        """where the joints are. turns: of every bone, from the common pose, in the room (n x 3 x 3); hips: where the hips are"""
        at = np.empty((len(self.parent), 3))
        for j, p in enumerate(self.parent):
            at[j] = (
                (self.joints[j] if hips is None or j != self.roles["hips"] else hips)
                if p < 0
                else at[p] + turns[p] @ (self.joints[j] - self.joints[p])
            )
        if hips is not None and self.parent[self.roles["hips"]] >= 0:
            at += hips - at[self.roles["hips"]]
        return at

    def skin(self, turns, at, points=None):
        """the skin when the bones are turned like this and begin at these places"""
        R = turns @ self.made
        move = at - np.einsum("jab,jb->ja", R, self.file_joints)
        x = self.file_points if points is None else points
        out = np.zeros_like(x)
        for k in range(self.bones.shape[1]):
            b = self.bones[:, k]
            out += self.weights[:, k, None] * (np.einsum("nab,nb->na", R[b], x) + move[b])
        return out

    def matrices(self, turns, at):
        """n x 3 x 4 for a graphics card: they move the points of the file (metres, facing +z)"""
        R = turns @ self.made
        return np.concatenate((R, (at - np.einsum("jab,jb->ja", R, self.file_joints))[..., None]), 2)

    def main(self):
        """the bone that holds most of each point"""
        return self.bones[np.arange(len(self.bones)), self.weights.argmax(1)]


def load(file, roles=None, prepared=None):
    """a character from a .glb file, or from its bytes. roles: {'hips': 'name of the bone', ...} if they are not found by themselves.
    prepared: path or content of the file that `nce.prepare` has written; if it lies beside the .glb, it is found. False: without it"""
    g = Glb(file)
    d, nodes = g.json, g.json["nodes"]
    parent = [-1] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children", ()):
            parent[c] = i
    world = {}

    def place(i):
        if i not in world:
            world[i] = (place(parent[i]) if parent[i] >= 0 else np.eye(4)) @ local(nodes[i])
        return world[i]

    if not d.get("skins"):
        raise ValueError(f"{g.path or 'this file'} has no skeleton")
    used = sorted({j for s in d["skins"] for j in s["joints"]})
    own = {j: k for k, j in enumerate(used)}
    P, B, W, F, T, parts, looks, n = [], [], [], [], [], [], {}, 0
    bind, begins = {}, {}  # begins: where the points of a primitive lie in the one list; several primitives may share theirs
    for i, node in enumerate(nodes):
        if "mesh" not in node or "skin" not in node:
            continue
        s = d["skins"][node["skin"]]
        inverse = (
            g.array(s["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
            if "inverseBindMatrices" in s
            else np.tile(np.eye(4), (len(s["joints"]), 1, 1))
        )
        for j, m in zip(s["joints"], inverse):
            bind.setdefault(j, np.linalg.inv(m.astype(float)))
        for q in d["meshes"][node["mesh"]]["primitives"]:
            a = q["attributes"]
            if q.get("mode", 4) != 4 or "JOINTS_0" not in a:
                continue
            shared = (node["skin"], *sorted(a.items()))
            if shared not in begins:
                begins[shared] = n
                x = g.array(a["POSITION"])
                P.append(x)
                T.append(g.array(a["TEXCOORD_0"]) if "TEXCOORD_0" in a else np.zeros((len(x), 2)))
                B.append(np.array([own[j] for j in s["joints"]])[g.array(a["JOINTS_0"]).astype(int)])
                W.append(g.array(a["WEIGHTS_0"]).astype(float))
                n += len(x)
            f = g.array(q["indices"]).astype(np.int64) if "indices" in q else np.arange(d["accessors"][a["POSITION"]]["count"])
            name = d["materials"][q["material"]].get("name", "") if "material" in q else ""
            size = sum(len(k) for k in F)
            parts.append((name or f"part {len(parts)}", size, size + len(f) // 3))
            looks[parts[-1][0]] = look(g, q.get("material"))
            F.append(f.reshape(-1, 3) + begins[shared])
    joints = np.array([(bind[j] if j in bind else place(j))[:3, 3] for j in used])

    def above(j):  # the next bone up that belongs to the skeleton
        j = parent[j]
        while j >= 0 and j not in own:
            j = parent[j]
        return own.get(j, -1)

    note = roles or d.get("extras", {}).get("neural_character", {}).get("roles")
    ext = d.get("extensions", {})
    vrm = None if note else ext.get("VRMC_vrm") or ext.get("VRM")
    if vrm:
        note = {r: nodes[k].get("name", str(k)) for r, k in names_of.from_vrm(vrm).items()}
    names = [nodes[j].get("name", str(j)) for j in used]
    c = Character(
        names, [above(j) for j in used], joints, np.concatenate(P), np.concatenate(F), np.concatenate(B), np.concatenate(W), roles=note, parts=parts
    )
    c.uv, c.looks = np.concatenate(T).astype(float), looks
    c.hair = hair_of(g, c)
    if prepared is None and g.path:
        prepared = beside(g.path)
    c.known = read(prepared, g.data, c.roles) if prepared else None
    return c


def hair_of(g, c):
    """The hair of a file, or None. In the pose of the file like `file_points`, in metres and facing +z:
    strands   count x points x 3, root first;  guides: the few strands that are moved, guides x points x 3
    led_by    the three guides of every strand;  share: how much each of them counts
    colour    as light;  stiffness: 0 to 1;  role: the bone it grows on"""
    h = g.json.get("extras", {}).get("neural_character", {}).get("hair")
    if not h:
        return None
    place = lambda x, shape: (x.reshape(*shape, 3) @ c.facing.T * c.scale).astype(np.float32)
    return dict(
        strands=place(g.array(h["strands"]) * h["size"], (h["count"], h["points"])),
        guides=place(g.array(h["guides"]), (-1, h["guide_points"])),
        led_by=g.array(h["led_by"]).astype(int),
        share=g.array(h["share"]).astype(np.float32),
        colour=tuple(h["colour"]),
        stiffness=float(h["stiffness"]),
        role=h["role"],
    )


def look(g, material):
    """colour (as light, not as it is stored in pictures) and picture of a part"""
    m = g.json["materials"][material].get("pbrMetallicRoughness", {}) if material is not None else {}
    picture = None
    if "baseColorTexture" in m:
        image = g.json["images"][g.json["textures"][m["baseColorTexture"]["index"]].get("source", 0)]
        if "bufferView" in image:
            v = g.json["bufferViews"][image["bufferView"]]
            at = v.get("byteOffset", 0)
            picture = image.get("mimeType", "image/png"), bytes(g.bin[at : at + v["byteLength"]])
    return dict(colour=tuple(m.get("baseColorFactor", (1, 1, 1, 1))[:3]), picture=picture)


def local(n):
    """the 4 x 4 matrix of a node"""
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = n.get("rotation", (0, 0, 0, 1))
    M = np.eye(4)
    M[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    M[:3, :3] *= np.array(n.get("scale", (1, 1, 1)), float)
    M[:3, 3] = n.get("translation", (0, 0, 0))
    return M
