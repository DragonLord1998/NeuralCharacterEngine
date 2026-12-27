"""Loads the example character, finds its bones, and brings files of other makers into the common pose."""

import json
import inspect
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import nce
from nce import roles
from nce.gltf import Glb
from nce.motion import Motion, matrices

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_common_pose(who="alex"):
    c = nce.load(EXAMPLES / f"{who}.glb")
    at = lambda r: c.joints[c.roles[r]]
    for s, way in (("l", 1), ("r", -1)):
        arm = at(f"hand_{s}") - at(f"upper_arm_{s}")
        assert abs(arm[0] * way / np.linalg.norm(arm) - 1) < 1e-6, "arms are level"
        leg = at(f"foot_{s}") - at(f"thigh_{s}")
        assert abs(-leg[1] / np.linalg.norm(leg) - 1) < 1e-6, "legs are straight"
        assert at(f"toes_{s}")[2] > at(f"foot_{s}")[2] + 0.05, "toes point ahead"
        assert at(f"index_1_{s}")[2] > at(f"little_1_{s}")[2] + 0.03, "palms look down"
    assert abs(c.points[:, 1].min()) < 1e-9 and 1.5 < c.height < 1.9
    assert np.abs(c.skin(np.tile(np.eye(3), (len(c.parent), 1, 1)), c.joints) - c.points).max() < 1e-9


def test_examples_are_found():
    assert nce.example() == nce.example("alex") and all(Path(nce.example(w)).samefile(EXAMPLES / f"{w}.glb") for w in ("alex", "sam"))
    try:
        nce.example("nobody")
    except FileNotFoundError as e:
        assert "alex" in str(e)
    else:
        raise AssertionError("an example that is not there was found")


def test_names_of_other_rigs():
    trunk = {
        "mixamo": ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"],
        "unreal": ["pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head"],
    }
    arm = {"mixamo": ["{S}Shoulder", "{S}Arm", "{S}ForeArm", "{S}Hand"], "unreal": ["clavicle_{s}", "upperarm_{s}", "lowerarm_{s}", "hand_{s}"]}
    leg = {"mixamo": ["{S}UpLeg", "{S}Leg", "{S}Foot", "{S}ToeBase"], "unreal": ["thigh_{s}", "calf_{s}", "foot_{s}", "ball_{s}"]}
    for kind in trunk:
        pre = "mixamorig:" if kind == "mixamo" else ""
        names, parent = [pre + n for n in trunk[kind]], [-1, 0, 1, 2, 3, 4]
        for s, S in (("l", "Left"), ("r", "Right")):
            for chain, on in ((arm, 3), (leg, 0)):
                for k, n in enumerate(chain[kind]):
                    parent.append(on if k == 0 else len(names) - 1)
                    names.append(pre + n.format(s=s, S=S))
            if kind == "unreal":  # bones that only help the skin must not be taken for real ones
                parent.append(names.index(f"upperarm_{s}"))
                names.append(f"upperarm_twist_01_{s}")
        r = roles.find(names, parent)
        assert names[r["chest"]].lower().endswith(("spine2", "spine_03")), r
        assert names[r["shin_l"]] in ("mixamorig:LeftLeg", "calf_l") and names[r["upper_arm_r"]] in ("mixamorig:RightArm", "upperarm_r")
        assert "toes_l" in r and "collar_r" in r
    names, parent = ["Hips", "Spine", "Chest", "Neck", "Head"], [-1, 0, 1, 2, 3]
    for s in ("Left", "Right"):  # as many avatars for virtual worlds are made
        for chain, on in ((["shoulder", "arm", "elbow", "wrist"], 2), (["leg", "knee", "ankle", "toe"], 0)):
            for k, n in enumerate(chain):
                parent.append(on if k == 0 else len(names) - 1)
                names.append(f"{s} {n}")
    r = roles.find(names, parent)
    assert (names[r["thigh_l"]], names[r["shin_l"]], names[r["forearm_r"]], names[r["hand_r"]]) == (
        "Left leg",
        "Left knee",
        "Right elbow",
        "Right wrist",
    )
    # makers who use a word in another sense: which bone it is, its place in the skeleton says
    want = ("thigh", "shin", "foot", "toes", "upper_arm", "forearm", "hand")
    for leg, arm in (
        (["LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase"], ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]),  # NVIDIA SOMA
        (["left_hip", "left_knee", "left_ankle", "left_foot"], ["left_collar", "left_shoulder", "left_elbow", "left_wrist"]),  # SMPL-X
        (["Leg1.Left", "Leg2.Left", "Foot.Left", "Toe.Left"], ["Collar.Left", "Arm1.Left", "Arm2.Left", "Hand.Left"]),
        (["LeftUpLeg", "LeftLegTwist", "LeftLeg", "LeftFoot", "LeftToeBase"], ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]),
    ):
        names, parent = ["Hips", "Spine", "Chest", "Neck", "Head"], [-1, 0, 1, 2, 3]
        for old, new in (("", ""), ("Left", "Right")):
            for chain, on in ((leg, 0), (arm, 2)):
                for k, n in enumerate(chain):
                    parent.append(on if k == 0 else len(names) - 1)
                    names.append(n.replace(old, new).replace(old.lower(), new.lower()))
        r = roles.find(names, parent)
        assert [names[r[f"{k}_l"]] for k in want] == [n for n in leg if "Twist" not in n] + arm[1:], r
        assert names[r["collar_l"]] == arm[0] and all(
            names[r[f"{k}_r"]] == names[r[f"{k}_l"]].replace("Left", "Right").replace("left", "right") for k in want
        )


def test_turned_and_in_centimetres(who="alex"):
    """the same character, looking the other way and a hundred times as large, is the same in the common pose"""
    c = nce.load(EXAMPLES / f"{who}.glb")
    turn, roles = np.diag([-1.0, 1.0, -1.0]), {r: c.names[j] for r, j in c.roles.items()}
    d = nce.Character(c.names, list(c.parent), c.file_joints @ turn.T * 100, c.file_points @ turn.T * 100, c.faces, c.bones, c.weights, roles)
    assert np.abs(d.points - c.points).max() < 1e-6 and np.abs(d.joints - c.joints).max() < 1e-6


def test_points_as_in_the_file():
    """parts that share their points in the file share them here too, and every triangle lies where the file has it"""
    for who, count in (("alex", 24201), ("sam", 14824)):
        c, g = nce.load(EXAMPLES / f"{who}.glb"), Glb(EXAMPLES / f"{who}.glb")
        pieces = [q for m in g.json["meshes"] for q in m["primitives"]]
        lists = list(dict.fromkeys(q["attributes"]["POSITION"] for q in pieces))
        assert len(c.points) == len(c.uv) == len(c.bones) == len(c.weights) == count == sum(g.json["accessors"][i]["count"] for i in lists)
        assert len(c.parts) == len(pieces) and c.parts[-1][2] == len(c.faces)
        assert np.allclose(c.file_points, np.concatenate([g.array(i) for i in lists]) @ c.facing.T * c.scale)
        for q, (_, a, b) in zip(pieces, c.parts):
            for name, mine in (("POSITION", c.file_points), ("TEXCOORD_0", c.uv)):
                want = g.array(q["attributes"][name])[g.array(q["indices"]).astype(int)].astype(float)
                want = want @ c.facing.T * c.scale if name == "POSITION" else want
                assert np.allclose(mine[c.faces[a:b]].reshape(want.shape), want), (who, name)


def test_hair():
    """grows out of the head, hangs together with the strands that lead it, and is None where there is none"""
    assert nce.load(EXAMPLES / "sam.glb").hair is None
    c = nce.load(EXAMPLES / "alex.glb")
    h, head = c.hair, c.file_points[c.main() == c.roles["head"]]
    count, points = h["strands"].shape[:2]
    assert h["led_by"].shape == h["share"].shape == (count, 3) and h["led_by"].max() < len(h["guides"])
    assert np.abs(h["share"].sum(1) - 1).max() < 1e-3 and 0 <= h["stiffness"] <= 1 and h["role"] in c.roles
    assert cKDTree(head).query(h["strands"][:, 0])[0].max() < 0.01
    # the three guides of a strand grow beside it, and are not some others by a mix-up of numbers
    beside = np.linalg.norm(h["guides"][h["led_by"], 0] - h["strands"][:, None, 0], axis=2)
    print(
        f"      {count} strands of {points} points, {len(h['guides'])} guides, on average {100 * (beside * h['share']).sum(1).mean():.1f} cm beside them"
    )
    assert (beside * h["share"]).sum(1).mean() < 0.03


def test_motion_file(who="alex"):
    c = nce.load(EXAMPLES / f"{who}.glb")
    n, bones = 30, ["hips", "chest", "forearm_l"]
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    turns = np.zeros((n, 3, 4))
    turns[..., 3] = 1
    turns[:, 2] = np.stack([0 * a, np.sin(0.4 * np.sin(a)), 0 * a, np.cos(0.4 * np.sin(a))], 1)
    m = Motion(bones, turns, np.stack([0 * a, 1 + 0 * a, 0 * a], 1), loop=True, name="wave")
    with tempfile.TemporaryDirectory() as d:
        m.save(Path(d) / "wave.motion.json")
        k = Motion.load(Path(d) / "wave.motion.json")
    assert k.loop and k.seconds == 1.0 and np.abs(k.turns - m.turns).max() < 1e-4
    R, hips = k.on(c, 0.25)
    assert abs(hips[1] - c.tall) < 1e-6
    hand, arm = c.roles["hand_l"], c.roles["forearm_l"]
    assert np.allclose(R[hand], R[arm]) and np.allclose(matrices(k.at(0.0)[0])[2], np.eye(3), atol=1e-3)
    assert np.abs(R[arm] @ R[arm].T - np.eye(3)).max() < 1e-9


def test_prepared(who="alex"):
    """What lies ready beside an example is what would be found out today, and the character moves the same with it. One that does not fit is
    left aside. If this fails after a change of the engine: python -m nce prepare examples/alex.glb examples/sam.glb"""
    file = EXAMPLES / f"{who}.glb"
    c, anew = nce.load(file), nce.load(file, prepared=False)
    assert c.known and not anew.known, f"{who}.prepared.json is older than {who}.glb or than the code"
    assert [c.names[j] for j in c.roles.values()] == [c.known["bones"][j] for j in c.known["roles"].values()]
    one, other = nce.Engine(c), nce.Engine(anew)
    near = lambda a, b: np.allclose(a, b, atol=1e-9, rtol=1e-9)
    assert near(one.weight, other.weight) and near(one.rig.stand, other.rig.stand) and near(one.rig.base, other.rig.base)
    assert all(near(a, b) for p, q in zip(one.body.parts, other.body.parts) for a, b in zip(p, q))
    for e in (one, other):
        e.place(0, 0, 0)
    assert np.abs(np.ravel(other.matrices) - c.known["pose"]).max() < 1e-3
    for e in (one, other):
        e.push("chest", force=[0, 0, 300])
        for _ in range(30):
            e.step(1 / 30)
    assert near(one.places, other.places) and one.state == other.state

    data, kept = file.read_bytes(), file.with_suffix(".prepared.json").read_text(encoding="utf-8")
    assert nce.load(data, prepared=kept).known and not nce.load(data).known
    for old in (kept.replace('"format": 1', '"format": 0'), kept.replace('"code": "', '"code": "0'), kept[:-9], b"[]", "nowhere.json"):
        assert nce.load(data, prepared=old).known is None
    assert nce.load(data + bytes(8), prepared=kept).known is None


def test_list_for_the_browser():
    """browser.json names what a page can load from here while it runs: every module of Python, and nothing that is not there"""
    root = Path(__file__).resolve().parents[1]
    d = json.loads((root / "browser.json").read_text(encoding="utf-8"))
    for p in d["python"].values():
        there = {f.relative_to(root / p["at"]).as_posix() for f in (root / p["at"]).rglob("*.py")} - {"demo.py", "__main__.py"}
        assert there == set(p["files"]), there ^ set(p["files"])
    assert set(d["modules"].values()) == {f"js/{f.name}" for f in (root / "js").glob("*.js")}
    for f in (f for v in d["files"].values() for f in v):
        assert (root / f).is_file(), f


if __name__ == "__main__":
    for name, run in list(globals().items()):
        if name.startswith("test_"):
            for who in ("alex", "sam"):
                run(who) if "who" in inspect.signature(run).parameters else run()
            print("ok  ", name)
