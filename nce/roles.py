"""Which bone is which? Every rig names its bones differently; here they get the same roles.

First the file itself may say it (our own note in it, or the humanoid note of VRM files). Otherwise the names decide, as they are
used by Mixamo, Unreal, Blender's Rigify and most others, and the skeleton is checked: a forearm must hang on an upper arm."""

import re

TRUNK = ("hips", "spine", "chest", "neck", "head")
SIDED = ("collar", "upper_arm", "forearm", "hand", "thigh", "shin", "foot", "toes")
FINGERS = ("thumb", "index", "middle", "ring", "little")
NEEDED = [*TRUNK, *(f"{r}_{s}" for r in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot") for s in "lr")]
ALL = [*TRUNK, *(f"{r}_{s}" for r in SIDED for s in "lr"), *(f"{f}_{k}_{s}" for f in FINGERS for k in (1, 2, 3) for s in "lr"), "eye_l", "eye_r"]

VRM = dict(
    upperArm="upper_arm", lowerArm="forearm", hand="hand", upperLeg="thigh", lowerLeg="shin", foot="foot", toes="toes", shoulder="collar", eye="eye"
)
WORDS = (  # the first that fits a name counts
    ("forearm", r"fore_?arm|lower_?arm|elbow"),
    ("upper_arm", r"upper_?arm|up_?arm|^arm$"),
    ("collar", r"clavicle|collar|shoulder"),
    ("hand", r"^hand$|wrist"),
    ("thigh", r"thigh|up_?leg|upper_?leg"),
    ("shin", r"shin|calf|knee|low(er)?_?leg|^leg$"),
    ("toes", r"toe|^ball$"),
    ("foot", r"foot|ankle"),
    ("eye", r"^eye$|^eye_?ball$"),
)
SKIP = re.compile(r"twist|roll|_end$|nub|helper|^ik|_ik|pole|target|ctrl|control|mch|metacarpal|socket|weapon")


def plain(name):
    """'mixamorig:LeftForeArm' -> ('fore_arm', 'l')"""
    n = name.split(":")[-1].split("|")[-1]
    n = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", n)
    n = re.sub(r"[\s.\-]+", "_", n).lower().strip("_")
    n = re.sub(r"^(mixamorig\d*|def|bip\d*|b|j|jnt|bone|valvebiped|cc_base)_(?=.)", "", n)
    side = None
    for word, s in (("left", "l"), ("right", "r"), ("l", "l"), ("r", "r")):
        if m := re.search(rf"(?:^|_){word}(?=_|$)", n):
            side = s
            n = (n[: m.start()] + n[m.end() :]).strip("_")
            break
    return n, side


def find(names, parents, note=None, vrm=None):
    """{role: number of the bone}. Raises ValueError and says what is missing"""
    if note:
        return {r: names.index(n) for r, n in note.items() if n in names}
    if vrm:
        return check(from_vrm(vrm), names, parents)
    roles, plains = {}, [plain(n) for n in names]
    if any(n == "knee" for n, _ in plains) and not any(re.search("thigh|up_?leg|upper_?leg", n) for n, _ in plains):
        plains = [("thigh" if n == "leg" else n, s) for n, s in plains]  # 'left leg, left knee': here the leg is the upper one
    depth = [0] * len(names)
    for i, p in enumerate(parents):
        depth[i] = depth[p] + 1 if p >= 0 else 0
    for i in sorted(range(len(names)), key=lambda i: depth[i]):  # the one nearest to the hips wins: 'upperarm_01' before 'upperarm_02'
        n, side = plains[i]
        if SKIP.search(n):
            continue
        for f in FINGERS:
            if side and re.search({"little": "pinky|little"}.get(f, f), n) and "toe" not in n:
                k = next((k for k in (1, 2, 3) if f"{f}_{k}_{side}" not in roles), None)
                if k:
                    roles[f"{f}_{k}_{side}"] = i
                break
        else:
            for r, words in WORDS:
                if side and re.search(words, re.sub(r"_?\d+$", "", n)):
                    roles.setdefault(f"{r}_{side}", i)
                    break
    up = lambda i: [] if i < 0 else [i, *up(parents[i])]
    legs = [roles[k] for k in ("thigh_l", "thigh_r") if k in roles]
    if len(legs) == 2:
        roles["hips"] = next((i for i in up(legs[0])[1:] if i in up(legs[1])), -1)
    heads = [i for i in range(len(names)) if plains[i][0] == "head"]
    if heads and "hips" in roles:
        roles["head"] = min(heads, key=lambda i: depth[i])
        way = up(roles["head"])[1:]
        way = way[: way.index(roles["hips"])][::-1] if roles["hips"] in way else []
        arms = [i for i in way if any(i in up(roles.get(f"{r}_l", -1)) for r in ("collar", "upper_arm"))]
        if arms:  # the chest is the last bone before neck and arms part
            roles["chest"] = arms[-1]
            above = way[way.index(arms[-1]) + 1 :]
            if above:
                roles["neck"] = above[0]
            if way[0] != arms[-1]:
                roles["spine"] = way[0]
    return check(roles, names, parents)


def from_vrm(ext):
    bones = ext.get("humanoid", {}).get("humanBones", {})
    bones = {b["bone"]: b for b in bones} if isinstance(bones, list) else bones
    roles = {r: bones[r]["node"] for r in TRUNK if r in bones}
    for word, r in VRM.items():
        for side, s in (("left", "l"), ("right", "r")):
            if b := bones.get(side + word[0].upper() + word[1:]):
                roles[f"{r}_{s}"] = b["node"]
    return roles


def check(roles, names, parents):
    """is everything there, and does it hang together?"""
    missing = [r for r in NEEDED if roles.get(r, -1) < 0]
    if missing:
        raise ValueError(f"these bones were not found: {', '.join(missing)}. Name them with roles={{'hips': 'name of the bone', ...}}")
    up = lambda i: [] if i < 0 else [i, *up(parents[i])]
    chains = [["hips", "spine", "chest", "neck", "head"]]
    chains += [c for s in "lr" for c in (["chest", f"upper_arm_{s}", f"forearm_{s}", f"hand_{s}"], ["hips", f"thigh_{s}", f"shin_{s}", f"foot_{s}"])]
    for c in chains:
        for a, b in zip(c, c[1:]):
            if roles[a] not in up(roles[b])[1:]:
                raise ValueError(f"{b} ({names[roles[b]]}) does not hang on {a} ({names[roles[a]]}); name the bones with roles={{...}}")
    return roles
