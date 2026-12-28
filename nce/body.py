"""The physical body of a character: bones with the weight of its own shape, joints as strong as a person's, feet on a floor.

The physics is MuJoCo: 17 parts, 16 ball joints. Many times a second `Balance` works out how the joints have to pull."""

import numpy as np
import mujoco
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .rig import HEAVY, LEGS, NAMES, SIDE
from .turns import crosses, length, unit

mujoco.set_mju_user_warning(lambda text: None)  # a push that breaks the physics is noticed in living.py

G, DENSITY = 9.81, 985.0  # m/s2; kg/m3 of a human body
EDGE = np.array([0.013, 0.0, 0.014])  # metres: nobody likes the weight closer to the edge of a foot,
BRIM = 0.35  # but can hold it up to this share of that
BOXES = 14  # so many walls and pieces of furniture around can be bumped into
CELL = 0.015  # the shape is weighed in columns of this width
SHEET = 0.02  # an open piece with less than this share of the whole surface is no part of the body
TIRED = 14.0  # radians a second: a joint that turns faster gets weaker, and at twice that nothing pulls it on any more
STEP, EVERY = 1 / 480, 3  # seconds of one step of the physics; the joints get new orders after so many steps
# part, the one its joint hangs on, the strongest pull of the joint in Nm, how firmly it keeps its pose (1/s2), points of the skin that feel
# the floor, and how many degrees the joint can turn away from the common pose
PARTS = (
    ("hips", None, 0, 0, 16, 0),
    ("spine", "hips", 260, 160, 14, 60),
    ("chest", "spine", 220, 160, 18, 60),
    ("neck", "chest", 45, 200, 6, 60),
    ("head", "neck", 30, 200, 14, 60),
    ("upper_arm_l", "chest", 90, 60, 8, 165),
    ("forearm_l", "upper_arm_l", 70, 80, 8, 145),
    ("hand_l", "forearm_l", 16, 120, 8, 85),
    ("upper_arm_r", "chest", 90, 60, 8, 165),
    ("forearm_r", "upper_arm_r", 70, 80, 8, 145),
    ("hand_r", "forearm_r", 16, 120, 8, 85),
    ("thigh_l", "hips", 260, 40, 12, 135),
    ("shin_l", "thigh_l", 230, 40, 10, 145),
    ("foot_l", "shin_l", 150, 60, 8, 70),
    ("thigh_r", "hips", 260, 40, 12, 135),
    ("shin_r", "thigh_r", 230, 40, 10, 145),
    ("foot_r", "shin_r", 150, 60, 8, 70),
)
PART = {p[0]: k for k, p in enumerate(PARTS)}
ON = [PART[p[1]] if p[1] else -1 for p in PARTS]  # the part before each one
BONES = np.array([NAMES.index(p[0]) for p in PARTS])  # their numbers in the rig
FEET, KNEES, THIGHS = ([PART[f"{w}_{s}"] for s in "lr"] for w in ("foot", "shin", "thigh"))
ARMED = [[PART[f"{w}_{s}"] for w in ("upper_arm", "forearm", "hand")] for s in "lr"]
LIMBS = {PART[f"{w}_{s}"] for w in ("forearm", "hand", "shin", "foot") for s in "lr"}
# what keeps the limbs out of each other: pieces of a part, from and to along the way to the next joint, as thick as the body is there
THICK = {"chest": ((-0.2, 0.9),), "neck": ((0.6, 1.5),)}
for _s in "lr":
    THICK |= {f"upper_arm_{_s}": ((0.25, 1.0),), f"forearm_{_s}": ((0.0, 1.0),), f"hand_{_s}": ((0.0, 0.8),)}
    THICK |= {f"thigh_{_s}": ((0.22, 0.6), (0.6, 1.0)), f"shin_{_s}": ((0.0, 0.5), (0.5, 1.0)), f"foot_{_s}": ((0.0, 1.0),)}
FIRM, SOFT = 2, 4  # what a round piece is for the others: limbs, chest and neck meet each other, the belly stops only forearms and hands
CLOTHES = 0.006  # metres: so much thicker, for what is worn
CORD, BACKWARDS = 0.05, 0.05  # metres from a joint where its cords are fixed; radians that knee or elbow can be bent the wrong way
# how far a hip lets the thigh go, in degrees: not more than the second number away from a direction (out, up, ahead)
HIP = {"swing": ((0.0, -0.64, 0.77), 75), "across": ((1.0, 0.0, 0.0), 118)}  # 25 back, 125 ahead; 28 across the other leg
HIP_TURN = 65  # and so far it can turn about itself
BETWEEN = 0.025  # metres between the legs of somebody who stands: the weight can shift without one pushing the other


# ---- how heavy is it, and where ----
def welded(v, f):
    """points that lie on each other become one: files split them where the material changes"""
    _, first, same = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = same.ravel()[f]
    return v[first], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


def open_edges(f):
    """of a welded skin: how many edges of every face have nothing on their other side; none at all if it is closed"""
    e = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    way = np.where(e[:, 0] < e[:, 1], 1, -1)
    _, k = np.unique(np.sort(e, 1), axis=0, return_inverse=True)
    free = np.bincount(k.ravel(), way) != 0
    return free[k.ravel()].reshape(3, -1).sum(0)


def without_sheets(v, f):
    """a welded skin without small loose sheets such as lashes: they hold no flesh, but would count as holes in the body"""
    v, f = welded(v, f)
    links = coo_matrix((np.ones(2 * len(f)), (f[:, :2].ravel(), f[:, 1:].ravel())), shape=(len(v), len(v)))
    piece = connected_components(links, directed=False)[1][f[:, 0]]
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    small = np.bincount(piece, area) < SHEET * area.sum()
    loose = np.bincount(piece, open_edges(f)) > 0.1 * np.bincount(piece)
    return v, f[~(small & loose)[piece]]


def solid(v, f, cell=CELL):
    """points spread evenly through a closed body: where columns along z go in and out of its surface"""
    a, b, c = (v[f[:, k]] for k in range(3))
    lo = v.min(0) - cell
    n = np.ceil((v.max(0) - lo) / cell).astype(int) + 1
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    good = np.abs(det) > 1e-12
    a, b, c, det = a[good], b[good], c[good], det[good]
    i0 = np.ceil((np.minimum(np.minimum(a, b), c)[:, :2] - lo[:2]) / cell).astype(int)
    i1 = np.floor((np.maximum(np.maximum(a, b), c)[:, :2] - lo[:2]) / cell).astype(int)
    hits = []
    for dx in range(int((i1 - i0)[:, 0].max()) + 1):
        for dy in range(int((i1 - i0)[:, 1].max()) + 1):
            k = np.flatnonzero((i0[:, 0] + dx <= i1[:, 0]) & (i0[:, 1] + dy <= i1[:, 1]))
            x, y = lo[0] + (i0[k, 0] + dx) * cell + 1e-7, lo[1] + (i0[k, 1] + dy) * cell + 1e-7
            s = ((x - a[k, 0]) * (c[k, 1] - a[k, 1]) - (c[k, 0] - a[k, 0]) * (y - a[k, 1])) / det[k]
            t = ((b[k, 0] - a[k, 0]) * (y - a[k, 1]) - (x - a[k, 0]) * (b[k, 1] - a[k, 1])) / det[k]
            on = (s >= 0) & (t >= 0) & (s + t <= 1)
            z = a[k, 2] + s * (b[k, 2] - a[k, 2]) + t * (c[k, 2] - a[k, 2])
            hits.append(np.stack(((i0[k, 0] + dx) * n[1] + i0[k, 1] + dy, z, np.sign(det[k])), 1)[on])
    h = np.concatenate(hits)
    h = h[np.lexsort((h[:, 1], h[:, 0]))]
    zs = lo[2] + np.arange(n[2]) * cell + 1e-7
    out, starts = [np.zeros((0, 3))], np.flatnonzero(np.r_[True, np.diff(h[:, 0]) > 0, True])
    for s, e in zip(starts, starts[1:]):
        inside = -np.cumsum(h[s:e, 2])  # +1 between going in and coming out
        k = np.searchsorted(h[s:e, 1], zs)
        z = zs[(k > 0) & (np.abs(np.r_[0, inside])[k] > 0.5) & (k < e - s)]
        ix, iy = divmod(int(h[s, 0]), n[1])
        out.append(np.stack((np.full(len(z), lo[0] + ix * cell), np.full(len(z), lo[1] + iy * cell), z), 1))
    return np.concatenate(out)


def mostly(v, f, cell=CELL):
    """the same for a skin with holes: a place is inside if two of three directions say so. And the share of places that the third denies"""
    found = []
    for turn in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):  # the same way round, so that in and out stay in and out
        x = solid(v[:, turn], f, cell)
        found.append(np.round((x[:, np.argsort(turn)] - v.min(0)) / cell).astype(np.int64))
    k, n = np.unique(np.concatenate(found), axis=0, return_counts=True)
    return v.min(0) + k[n >= 2] * cell, 1 - (n == 3).sum() / max((n >= 2).sum(), 1)


class Body:
    """
    weight    kilograms of the character, from the volume of its skin
    doubt     the share of its inside that is not certain, because the skin has holes; close to 0: the weight can be trusted
    mass      of every part, as if the character weighed as much as everybody in here
    """

    def __init__(self, rig):
        self.rig = rig
        part_of = np.full(len(rig.names), -1)
        part_of[BONES] = np.arange(len(PARTS))
        for j in range(len(rig.names)):  # every bone belongs to the part above it
            part_of[j] = part_of[j] if part_of[j] >= 0 else part_of[rig.up[j]]
        self.part_of = part_of
        skin, known = part_of[rig.main], rig.c.known
        if known:  # it was worked out beforehand
            self.weight, self.doubt = known["weight"], known["doubt"]
            self.parts = [(m, np.array(c), np.array(turning)) for m, c, turning in known["parts"]]
            self.touch = {k: np.array(p) for k, p in enumerate(known["touch"])}
        else:
            self.weight, self.doubt, self.parts = self.weighed(skin)
            self.touch = self.felt(skin)
        self.force = self.weight / HEAVY  # newtons in the room for one newton in here
        self.mass = np.array([p[0] for p in self.parts])
        self.total = float(self.mass.sum())
        self.feet(rig.skin(rig.stand, rig.J), skin)
        self.thick = {PART[n]: self.tubes(PART[n], skin == PART[n], pieces) for n, pieces in THICK.items()}
        self.belly = [self.core(k) for k in (0, 1)]  # arms cannot go through it; thighs may press into it
        self.model = mujoco.MjModel.from_xml_string(self.words())
        self.cord = self.model.tendon_range[:, 1].copy()
        self.data = mujoco.MjData(self.model)
        self.most = np.array([p[2] for p in PARTS[1:]], float)
        self.set(rig.stand, rig.base)
        self.part_legs()

    def weighed(self, skin):
        """from the space that its skin encloses. skin: the part each of its points belongs to"""
        rig = self.rig
        v, f = without_sheets(rig.v, rig.f)
        x, doubt = mostly(v, f) if open_edges(f).any() else (solid(v, f), 0.0)
        part = self.divided(x, skin[cKDTree(rig.v).query(x)[1]])
        dense, parts = HEAVY / max(len(x), 1), []  # kilograms of one point
        for k, b in enumerate(BONES):
            p = x[part == k] - rig.rest[b]
            if len(p) < 3:
                raise ValueError(f"no skin was found on the bone of {PARTS[k][0]}, so it has no weight")
            m, c = len(p) * dense, p.mean(0)
            d = p - c
            parts.append((m, c, (np.eye(3) * (d**2).sum() - d.T @ d) * dense + np.eye(3) * m * CELL**2 / 12))
        return len(x) * CELL**3 * DENSITY * rig.size**3, doubt, parts

    def felt(self, skin):
        """points of every part that feel the floor: as far apart from each other as possible, a little under the skin"""
        rig, touch = self.rig, {}
        for k, (_, _, _, _, many, _) in enumerate(PARTS):
            c = self.parts[k][1]
            q = rig.v[(skin == k) & (rig.v[:, 1] > (0.04 if k in FEET else -9))] - rig.rest[BONES[k]]  # the soles are there already
            i = [int(np.linalg.norm(q - c, axis=1).argmax())]
            d = np.linalg.norm(q - q[i[0]], axis=1)
            while len(i) < min(many, len(q)):
                i.append(int(d.argmax()))
                d = np.minimum(d, np.linalg.norm(q - q[i[-1]], axis=1))
            q = q[i]
            touch[k] = q - (q - c) * np.minimum(0.4, 0.012 / np.maximum(np.linalg.norm(q - c, axis=1), 1e-6))[:, None]
        return touch

    def divided(self, x, part):
        """rigs differ in which bone holds the belly and the seat: the trunk is cut where its joints are"""
        r, trunk = self.rig.rest[BONES], part < 3
        for k in (1, 2):
            n = unit(r[k + 1] - r[k - 1])
            part = np.where(trunk & ((x - r[k]) @ n < 0) & (part >= k), k - 1, np.where(trunk & ((x - r[k]) @ n >= 0) & (part < k), k, part))
        return part

    def feet(self, v, skin):
        """where the soles touch the floor, as far out as one trusts them, and as far as they carry"""
        rig = self.rig
        self.soles, self.safe, self.brim = [], [], []
        for k, l in zip(FEET, LEGS):
            R, at = rig.stand[l[2]], rig.J[l[2]]
            q = v[(skin == k) & (v[:, 1] < 0.035)]
            wide = v[(skin == k) & (v[:, 1] < 0.06)]
            z0, z1 = q[:, 2].min() + 0.008, q[:, 2].max() - 0.006
            spots = []
            for z in (z0, z0 + 0.65 * (z1 - z0), z1):
                w = wide[np.abs(wide[:, 2] - z) < 0.02]
                spots += [[w[:, 0].min() + 0.004, 0.0, z], [w[:, 0].max() - 0.004, 0.0, z]]
            spots = np.array(spots)
            m = spots.mean(0)
            half = np.abs(spots - m).max(0) + [0, 1, 0]
            for some, edge in ((self.soles, 0 * EDGE), (self.safe, EDGE), (self.brim, EDGE * BRIM)):
                some.append((m + (spots - m) * (1 - edge / half) - at) @ R)

    def tubes(self, k, on, pieces):
        """round pieces that fill a part: both ends in the axes of its bone, and how thick"""
        rig, b = self.rig, BONES[k]
        kids = [BONES[i] for i in range(len(PARTS)) if ON[i] == k]
        p = rig.v[on] - rig.rest[b]
        to = rig.rest[kids[0]] - rig.rest[b] if kids else p[np.linalg.norm(p, axis=1).argmax()]
        t = p @ to / (to @ to)
        out = []
        for a, e in pieces:
            q = p[(t > a - 0.05) & (t < e + 0.05)]
            q = q if len(q) else p
            m = np.clip(q @ to / (to @ to), a, e)[:, None] * to
            mid = (q - m).mean(0)
            mid -= to * (mid @ to) / (to @ to)  # the bone does not lie in the middle of the flesh
            wide = float(np.median(np.linalg.norm(q - m - mid, axis=1))) + CLOTHES
            cut = min(0.45 * (e - a), wide / length(to)) if k not in (*THIGHS, *KNEES) else 0.0
            out.append((mid + to * (a + cut * (a > 0)), mid + to * (e - cut), wide))
        return out

    def words(self):
        """the model as MuJoCo reads it. The axes of every part are those of the common pose"""
        num = lambda v: " ".join(f"{x:.6g}" for x in np.ravel(v))
        r = self.rig.rest[BONES]
        cords = self.cords(r)

        def body(k):
            a, (m, c, I) = ON[k], self.parts[k]
            t = f'<body name="b{k}" pos="{num(r[k] if a < 0 else r[k] - r[a])}">'
            most = f'limited="true" range="0 {PARTS[k][5]}" solreflimit="0.02 1"'
            t += "<freejoint/>" if a < 0 else f'<joint type="ball" damping="{0.6 if PARTS[k][2] > 40 else 0.15}" armature="0.008" {most}/>'
            t += f'<inertial pos="{num(c)}" mass="{m:.5g}" fullinertia="{num((I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]))}"/>'
            if k in FEET:
                for p in self.soles[FEET.index(k)]:
                    t += f'<geom type="sphere" size="0.008" pos="{num(p + [0, 0.008, 0])}" contype="0" conaffinity="1" friction="0.9 0.01 0.001"/>'
            for p in self.touch[k]:
                t += f'<geom type="sphere" size="0.01" pos="{num(p)}" contype="0" conaffinity="1" friction="0.7 0.01 0.001" priority="1" solref="0.01 1"/>'
            piece_ = lambda a, e, wide, own, meets: (
                f'<geom type="capsule" size="{wide:.4g}" fromto="{num(a)} {num(e)}" contype="{own}" conaffinity="{meets}" condim="1" solref="0.012 1"/>'
            )
            lower_arm = PARTS[k][0].split("_")[0] in ("forearm", "hand")
            t += "".join(piece_(*piece, FIRM, FIRM + SOFT * lower_arm) for piece in self.thick.get(k, ()))
            t += "".join(piece_(*piece, SOFT, 0) for part, _, *piece in self.belly if part == k)
            for name, (_, *ends) in cords.items():
                t += "".join(f'<site name="{name}_{q}" pos="{num(p)}" size="0.004"/>' for q, (i, p) in enumerate(ends) if i == k)
            return t + "".join(body(i) for i in range(len(PARTS)) if ON[i] == k) + "</body>"

        box = '<geom type="box" size=".1 .1 .1" contype="1" conaffinity="0" friction="0.6 0.01 0.001"/>'
        return (
            f'<mujoco><option timestep="{STEP:.8g}" gravity="0 {-G} 0" integrator="implicitfast" cone="elliptic" impratio="10"><flag midphase="disable"/></option>'
            '<worldbody><geom name="floor" type="plane" size="99 99 .1" zaxis="0 1 0" contype="1" conaffinity="0" friction="0.9 0.01 0.001"/>'
            + body(0)
            + "".join(f'<body name="box{i}" mocap="true" pos="0 -9 0">{box}</body>' for i in range(BOXES))
            + "</worldbody><tendon>"
            + "".join(
                f'<spatial name="{name}" limited="true" range="0 {most:.5g}" solreflimit="0.01 1"><site site="{name}_0"/><site site="{name}_1"/></spatial>'
                for name, (most, *_) in cords.items()
            )
            + "</tendon></mujoco>"
        )

    def cords(self, r):
        """What keeps joints from bending in ways that hurt: cords that do not stretch, as in a real knee. Behind a knee or an elbow lies one
        that gets tight when it is bent backwards; two at its sides get tight when it is bent sideways, or when a knee is twisted. A hip has
        three: each holds a point near the joint so close to another one that the thigh stays within a cone.
        -> {name: (how long at most, (part, place on it), (part, place on it))}"""
        out = {}
        for s, side in enumerate("lr"):
            hip, along = r[THIGHS[s]] - r[0], self.rig.axes[int(BONES[THIGHS[s]])][:, 0]
            aside = np.array([SIDE[s], 0.0, 0.0])
            cones = [(name, unit(np.array(way) * [SIDE[s], 1, 1]), along, most) for name, (way, most) in HIP.items()]
            for name, way, own, most in (*cones, ("turn", aside, aside, HIP_TURN)):
                out[f"hip_{name}_{side}"] = 2 * CORD * np.sin(np.radians(most) / 2), (0, hip + way * CORD), (THIGHS[s], own * CORD)
            for what, a, b in (("knee", THIGHS[s], KNEES[s]), ("elbow", ARMED[s][0], ARMED[s][1])):
                along, hinge, inside = self.rig.axes[int(BONES[a])].T * CORD
                joint = r[b] - r[a]
                tight = CORD * np.hypot(np.cos(BACKWARDS) + 1, np.sin(BACKWARDS) + 1)
                out[f"{what}_{side}"] = tight, (a, joint - along + inside), (b, along)
                for k, h in enumerate((hinge, -hinge)):
                    if what == "knee":
                        out[f"{what}_{side}{k}"] = CORD * 1.10, (a, joint + h), (b, h + along)
                    else:  # a forearm may turn about itself
                        out[f"{what}_{side}{k}"] = CORD * np.sqrt(2.3), (a, joint + h), (b, along)
        return out

    def loosen(self):
        """after `set`: a joint that is already bent further than its cords allow is not torn back at once"""
        self.model.tendon_range[:, 1] = np.maximum(self.cord, self.data.ten_length + 0.0005)

    def part_legs(self):
        """strong thighs touch when somebody just stands. Flesh gives way there, so the legs are only as thick as leaves room to shift the weight"""
        m, d = self.model, self.data
        legs = [[g for g in range(m.ngeom) if m.geom_contype[g] == FIRM and m.geom_bodyid[g] - 1 in l] for l in zip(THIGHS, KNEES, FEET)]
        for a in legs[0]:
            for b in legs[1]:
                gap = mujoco.mj_geomDistance(m, d, a, b, 1.0, None)
                if gap < BETWEEN:
                    m.geom_size[[a, b], 0] = np.maximum(m.geom_size[[a, b], 0] - 0.5 * (BETWEEN - gap), 0.03)

    def surround(self, boxes):
        """the things around: rows of x, y, z, width, height, depth, angle"""
        m, d = self.model, self.data
        for i in range(BOXES):
            b = boxes[i] if i < len(boxes) else (0, -9, 0, 0.2, 0.2, 0.2, 0)
            k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"box{i}")
            g, half = m.body_geomadr[k], np.array(b[3:6], float) / 2
            m.geom_size[g], m.geom_rbound[g] = half, np.linalg.norm(half)
            m.geom_aabb[g] = [0, 0, 0, *half]
            d.mocap_pos[m.body_mocapid[k]] = b[:3]
            d.mocap_quat[m.body_mocapid[k]] = [np.cos(b[6] / 2), 0, np.sin(b[6] / 2), 0]

    # ---- between the bones of the rig and this body ----
    def write(self, qpos, R, at):
        """turns of the 17 parts in the room and the place of the hips, as MuJoCo writes them"""
        qpos[:3] = at
        qpos[3:7] = mat2quat(R[0])
        for i in range(1, len(PARTS)):
            qpos[3 + 4 * i : 7 + 4 * i] = mat2quat(R[ON[i]].T @ R[i])

    def set(self, R, hips, w=None, v=None):
        """a pose of the rig. w: how fast each bone turns (in the room), v: how fast the hips move"""
        d = self.data
        R = R[BONES]
        self.write(d.qpos, R, hips)
        w = np.zeros((len(PARTS), 3)) if w is None else w[BONES]
        d.qvel[:3] = 0 if v is None else v
        d.qvel[3:6] = R[0].T @ w[0]
        for i in range(1, len(PARTS)):
            d.qvel[3 + 3 * i : 6 + 3 * i] = R[i].T @ (w[i] - w[ON[i]])
        mujoco.mj_forward(self.model, d)

    def rounds(self):
        """the round pieces that the body consists of, as thick as they are here: part, bone, both ends in its axes, how thick"""
        m, out = self.model, []
        for k in self.thick:
            wide = [m.geom_size[g, 0] for g in range(m.ngeom) if m.geom_contype[g] == FIRM and m.geom_bodyid[g] == k + 1]
            out += [(k, BONES[k], a, b, float(w)) for (a, b, _), w in zip(self.thick[k], wide)]
        return out + self.belly

    def core(self, k):
        """a round piece as thick as the trunk is from front to back where it is thinnest: part, bone, both ends in its axes, how thick"""
        rig, b = self.rig, BONES[k]
        p, to = rig.v[self.part_of[rig.main] < 3] - rig.rest[b], rig.rest[BONES[k + 1]] - rig.rest[b]
        t, slices = p @ to / (to @ to), []
        for at in np.linspace(0, 1, 6):
            z = p[(np.abs(t - at) < 0.15) & (np.abs(p[:, 0]) < 0.05), 2]
            if len(z) > 3:
                slices.append((0.5 * np.ptp(z), z.min() + 0.5 * np.ptp(z)))
        thick, z = min(slices) if slices else (0.08, 0.0)
        return k, b, np.array([0.0, 0.0, z]), to + [0.0, 0.0, z], float(thick)

    def contacts(self):
        """parts of the body that lie in each other: how deep in metres, and which two, by their numbers in PARTS"""
        d, m = self.data, self.model
        return [
            (-c.dist, *sorted(int(m.geom_bodyid[g]) - 1 for g in (c.geom1, c.geom2)))
            for c in d.contact[: d.ncon]
            if min(m.geom_contype[[c.geom1, c.geom2]]) >= FIRM
        ]

    def against(self):
        """which parts of the body touch the things around, by their numbers in PARTS, and the level direction away from those things"""
        d, m, away = self.data, self.model, np.zeros(3)
        pairs = {tuple(sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))) for c in d.contact[: d.ncon]}
        pairs = [(a, b) for a, b in pairs if 0 < a <= len(PARTS) < b]
        for a, b in pairs:
            turn = d.xmat[b].reshape(3, 3)
            at = (d.xipos[a] - d.xpos[b]) @ turn  # in the axes of the thing
            off = abs(at) - m.geom_size[m.body_geomadr[b]]
            k = 0 if off[0] > off[2] else 2
            away += turn[:, k] * np.sign(at[k])
        return sorted({a - 1 for a, _ in pairs}), away

    def touching(self, folded=True):
        """how deep the limbs lie in each other or in the trunk, metres. folded: also the thighs against the trunk, as in a deep squat"""
        return max([0.0, *(deep for deep, a, b in self.contacts() if folded or not (b in THIGHS and a in (0, 1, 2, *THIGHS)))])


def mat2quat(M):
    """w x y z, as MuJoCo writes it"""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(M, float).ravel())
    return q


# ---- how the joints pull ----
class Balance:
    """All wishes about how the body moves are weighed against each other; what the floor can give, and how strong the joints are,
    are limits. The feet can only push, never pull, and only so far sideways."""

    RUB = 0.75  # how much of the weight on a foot it can hold sideways

    def __init__(self, body):
        self.B, m = body, body.model
        self.m, self.d = m, body.data
        n = self.n = m.nv
        self.M, self.jp, self.jr, self.dj = np.zeros((n, n)), np.zeros((3, n)), np.zeros((3, n)), np.zeros((3, n))
        self.edges = np.array([[self.RUB, 1, 0], [-self.RUB, 1, 0], [0, 1, self.RUB], [0, 1, -self.RUB]])
        self.edges /= np.linalg.norm(self.edges, axis=1)[:, None]
        self.k = np.repeat([p[3] for p in PARTS[1:]], 3).astype(float)
        self.force = np.zeros((2, 3))
        self.given = np.zeros(n)  # what hands do to the body; it feels that
        self.effort, self.last = np.zeros(len(PARTS) - 1), None

    def point(self, part, at):
        """how a point of a part moves with the joints, and what of its acceleration comes from the speed alone"""
        mujoco.mj_jac(self.m, self.d, self.jp, None, at, part + 1)
        mujoco.mj_jacDot(self.m, self.d, self.dj, None, at, part + 1)
        return self.jp.copy(), self.dj @ self.d.qvel

    def turn(self, part):
        at = self.d.xpos[part + 1]
        mujoco.mj_jac(self.m, self.d, None, self.jr, at, part + 1)
        mujoco.mj_jacDot(self.m, self.d, None, self.dj, at, part + 1)
        return self.jr.copy(), self.dj @ self.d.qvel

    def soles(self, s, brim=False):
        k = FEET[s]
        return self.d.xpos[k + 1] + (self.B.brim if brim else self.B.safe)[s] @ self.d.xmat[k + 1].reshape(3, 3).T

    def solve(self, wishes, feet):
        """wishes: (weight, rows, what they should give). feet: which of them stand (0 to 1). -> the pull of every joint"""
        m, d, n = self.m, self.d, self.n
        full_mass(m, d, self.M)
        M, h = self.M, d.qfrc_bias - d.qfrc_passive - self.given
        A = np.concatenate([np.sqrt(w)[:, None] * J for w, J, _ in wishes])
        b = np.concatenate([np.sqrt(w) * a for w, _, a in wishes])
        cols, stand = [], []
        for s in (0, 1):
            if feet[s] > 0:
                stand.append(s)
                mujoco.mj_jacBody(m, d, self.jp, self.jr, FEET[s] + 1)
                away = self.soles(s, True) - d.xpos[FEET[s] + 1]
                J = self.jp + np.stack([crosses(self.jr, a) for a in away])  # points x 3 x joints
                cols.append((self.edges @ J).reshape(-1, n))
        H = A.T @ A
        H[np.diag_indices(n)] += 1e-4
        g = A.T @ b
        keep = 60.0  # the trunk has no joint to the world: only the floor moves it as a whole
        scale = 1 / self.B.total
        Mb, hb = M[:6] * scale, h[:6] * scale
        w = keep**2
        H += w * Mb.T @ Mb
        g -= w * Mb.T @ hb
        if cols:
            Jt = np.concatenate(cols).T  # joints x edges
            C = Jt[:6] * scale
            L = np.linalg.cholesky(H)
            U = np.linalg.solve(L, np.column_stack((w * Mb.T @ C, g)))
            U, y = U[:, :-1], U[:, -1]
            soft = np.repeat([2e-7 / feet[s] ** 2 for s in stand], len(cols[0])) * w
            S = w * C.T @ C - U.T @ U
            S[np.diag_indices(len(S))] += soft
            f = self.last = positive(S, w * C.T @ hb + U.T @ y, self.last)
            x = np.linalg.solve(L.T, y + U @ f)
            pull = M[6:] @ x + h[6:] - Jt[6:] @ f
            F = (f.reshape(-1, 4) @ self.edges).reshape(-1, 6, 3).sum(1)
            self.force[:] = 0
            for i, s in enumerate(stand):
                self.force[s] = F[i]
        else:
            x = np.linalg.solve(H, g)
            pull = M[6:] @ x + h[6:]
            self.force[:] = 0
        t = pull.reshape(-1, 3)
        size = np.linalg.norm(t, axis=1)
        self.effort = size / self.B.most
        t = t * np.minimum(1, self.B.most / np.maximum(size, 1e-9))[:, None]
        turn = d.qvel[6:].reshape(-1, 3)
        fast = np.linalg.norm(turn, axis=1)
        for k in np.flatnonzero(fast > TIRED):  # a muscle that shortens this fast has no strength left; braking it still can
            n = turn[k] / fast[k]
            t[k] -= n * max(0.0, t[k] @ n) * min(1.0, fast[k] / TIRED - 1)
        return t.ravel()


def full_mass(m, d, M):
    """the masses as a square matrix; newer versions of MuJoCo want it asked in another way"""
    mujoco.mj_fullM(m, M, d.qM) if hasattr(d, "qM") else mujoco.mj_fullM(m, d, M)


def positive(S, r, start=None, rounds=60):
    """the f >= 0 with the least f S f / 2 - r f: first a guess which of them press, then corrected until it fits"""
    n = len(r)
    on = start > 1e-9 if start is not None and len(start) == n else np.ones(n, bool)
    f = np.zeros(n)
    for k in range(rounds):
        f[:] = 0
        i = np.flatnonzero(on)
        if len(i):
            f[i] = np.linalg.solve(S[np.ix_(i, i)], r[i])
        g = r - S @ f
        bad = f < -1e-9
        more = ~on & (g > 1e-7 * (1 + np.abs(r).max()))
        if not bad.any() and not more.any():
            return f
        if k < 12:
            on = (on & ~bad) | more
        else:  # one after the other, so that it cannot go round in circles
            i = np.flatnonzero(bad | more).max()
            on[i] = ~on[i]
    return np.maximum(f, 0)


class Work:
    """How hard every joint works in a movement that is not made by the physics: what turns and speeds need, and the weight that feet,
    hands, knees or the seat carry"""

    NEAR = 0.02  # metres: skin this close to the floor carries weight

    def __init__(self, body, every=1):
        """every: it changes slowly, so on a slow device it is enough to look at every so many steps"""
        self.every, self.steps, self.time = every, 0, 0.0
        self.B, self.m, self.d = body, body.model, mujoco.MjData(body.model)
        self.q, self.v, self.a, self.pull = None, None, None, np.zeros(len(PARTS) - 1)
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self.edges = np.array([[0.75, 1, 0], [-0.75, 1, 0], [0, 1, 0.75], [0, 1, -0.75]])

    def forget(self):
        self.q, self.steps, self.time = None, 0, 0.0

    def see(self, R, hips, dt):
        """the next pose, dt later -> Nm of every joint, for somebody of 60 kg"""
        self.steps, self.time = self.steps + 1, self.time + dt
        if (self.steps - 1) % self.every:
            return self.pull
        dt, self.time = self.time, 0.0
        m, d = self.m, self.d
        q = np.zeros(m.nq)
        q[:] = m.qpos0
        self.B.write(q, R[BONES], hips)
        if self.q is None:
            self.q, self.v, self.a = q, np.zeros(m.nv), np.zeros(m.nv)
        v = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, v, dt, self.q, q)
        v = np.clip(v, -15, 15)
        k = 1 - np.exp(-dt * 14)  # differences of differences are rough: smoothed
        self.a += (np.clip((v - self.v) / dt, -60, 60) - self.a) * k
        self.q, self.v = q, v
        d.qpos[:], d.qvel[:], d.qacc[:] = q, v, self.a
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fwdVelocity(m, d)
        need = np.zeros(m.nv)
        full = np.zeros((m.nv, m.nv))
        full_mass(m, d, full)
        need = full @ self.a + d.qfrc_bias
        rows = []
        for k, places in self.near():
            mujoco.mj_jacBody(m, d, self.jp, self.jr, k + 1)
            for x in places:
                rows.append(self.edges @ (self.jp + crosses(self.jr, x - d.xpos[k + 1])))
        if rows:
            C = np.concatenate(rows).T
            b = C[:6] / self.B.total
            S = b.T @ b
            S[np.diag_indices(len(S))] += 1e-9 + 1e-3 * np.trace(S) / len(S)
            need = need - C @ positive(S, b.T @ (need[:6] / self.B.total))
        now = np.linalg.norm(need[6:].reshape(-1, 3), axis=1)
        self.pull += (now - self.pull) * (1 - np.exp(-dt * 12))
        return self.pull

    def near(self):
        """the points of every part that rest on the floor"""
        d = self.d
        for k in range(len(PARTS)):
            q = [self.B.touch[k]] + ([self.B.soles[FEET.index(k)]] if k in FEET else [])
            x = d.xpos[k + 1] + np.concatenate(q) @ d.xmat[k + 1].reshape(3, 3).T
            x = x[x[:, 1] < self.NEAR]
            if len(x):
                yield k, x[np.argsort(x[:, 1])[:4]] * [1, 0, 1]
