"""Loads the example character, finds its bones, and brings files of other makers into the common pose."""

from pathlib import Path
import tempfile
import numpy as np

import nce
from nce import roles
from nce.motion import Motion, matrices

ALEX = Path(__file__).resolve().parents[1] / "examples" / "alex.glb"


def test_common_pose():
    c = nce.load(ALEX)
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


def test_turned_and_in_centimetres():
    """the same character, looking the other way and a hundred times as large, is the same in the common pose"""
    c = nce.load(ALEX)
    turn = np.diag([-1.0, 1.0, -1.0])
    d = nce.Character(c.names, list(c.parent), c.file_joints @ turn.T * 100, c.file_points @ turn.T * 100, c.faces, c.bones, c.weights)
    assert np.abs(d.points - c.points).max() < 1e-6 and np.abs(d.joints - c.joints).max() < 1e-6


def test_motion_file():
    c = nce.load(ALEX)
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


if __name__ == "__main__":
    for name, run in list(globals().items()):
        if name.startswith("test_"):
            run()
            print("ok  ", name)
