"""The physical life, in numbers. Every test says what it measured:

python tests/test_engine.py              all of them, for Alex and for Sam: about ten minutes
python tests/test_engine.py push         only those with this word in their name
python tests/test_engine.py push sam     and only for this one"""

import inspect
import sys
import time
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from openings import around, openings, poses
from others import ALL, EXAMPLES, character

import nce
from nce import Engine, moves
from nce.body import without_sheets
from nce.engine import FADE
from nce.gltf import Glb
from nce.limbs import Fade
from nce.rig import ARMS, CHEST, HEAD, HIPS, LEGS, SIDE, SPINE
from nce.rise import Up, depth
from nce.many import Skin, dots, joints, units

sys.path.append(str(EXAMPLES))
from suit_marks import ACROSS, SEEN  # noqa: E402

DT = 1 / 30  # the engine makes smaller steps inside, as many as it needs


@lru_cache
def engine(name):
    return Engine(character(name))


def fresh(name):
    """a character that stands in the middle of an empty room; made only once, because weighing it takes a second"""
    e = engine(name)
    e.boxes([])
    e.look(None)
    e.play(None)
    e.place(0, 0)
    return e


def go(e, seconds, until=(), every=4):
    """lets time pass. -> what was seen: names of the events, lowest point of the skin, how deep limbs were in each other"""
    names, low, deep = [], 9.0, 0.0
    for k in range(int(seconds / DT)):
        e.step(DT)
        names += [n for n, _ in e.events]
        if k % every == 0:
            low = min(low, float(e.rig.skin(*e.shown, slice(None, None, 3))[:, 1].min()) * e.rig.size)
            if not e.living.on:
                e.body.set(*e.last)
            deep = max(deep, e.body.touching(folded=False) * e.rig.size)
        if any(n in until for n, _ in e.events):
            break
    return names, low, deep


def shove(e, newtons, angle):
    """at the chest, for 0.15 s; newtons for somebody of 60 kg, others get more or less by their weight"""
    f = newtons * e.body.force
    e.push("chest", force=[f * np.sin(angle), 0.0, f * np.cos(angle)])


def test_weight():
    for name in ALL:
        e = fresh(name)
        v, f = without_sheets(e.character.points, e.character.faces)
        a, b, c = (v[f[:, k]] for k in range(3))
        exact = 985 * float(np.einsum("ni,ni->", a, np.cross(b, c))) / 6
        assert e.closed and abs(e.weight / exact - 1) < 0.01 and 15 < e.weight / e.character.height**2 < 36, (name, e.weight, exact)
        print(f"      {name}: {e.character.height:.2f} m, {e.weight:.1f} kg, {len(e.character.names)} bones, skin closed")


def test_weight_of_an_open_skin():
    """a skin with holes has no volume of its own; the weight is still about right, and the engine says that it is a guess"""
    c = character("sam")
    e = Engine(c)
    middle = c.points[c.faces].mean(1)
    holes = (middle[:, 1] > c.height - 0.12) | (middle[:, 1] < 0.02)
    d = nce.Character(c.names, c.parent, c.joints, c.points, c.faces[~holes], c.bones, c.weights)
    f = Engine(d)
    print(f"      {e.weight:.1f} kg closed, {f.weight:.1f} kg without the top of the head and the soles")
    assert e.closed and not f.closed and abs(f.weight / e.weight - 1) < 0.08


def test_the_suit_covers(who="alex"):
    """the suit is one piece without holes and folds: it ends only at the neck, the sleeves and the legs, and there it is sewn to the skin, point by
    point with the same bones, so that no gap can open in any pose. And no face is turned against its normals, which would be seen as a dark spot"""
    c, g = character(who), Glb(EXAMPLES / f"{who}.glb")
    of = {name: c.faces[a:b] for name, a, b in c.parts}
    _, same = np.unique(np.round(c.points, 5), axis=0, return_inverse=True)  # points of the seams are there twice
    same, suit, skin = same.ravel(), of["suit"], of["skin"]
    edges = np.sort(same[np.concatenate((suit[:, [0, 1]], suit[:, [1, 2]], suit[:, [2, 0]]))], 1)
    edges, faces = np.unique(edges, axis=0, return_counts=True)
    rim = edges[faces == 1]
    hems = coo_matrix((np.ones(len(rim)), rim.T), shape=(len(c.points),) * 2)
    hems = len(np.unique(connected_components(hems, directed=False)[1][rim]))
    carried = np.zeros((len(c.points), len(c.names)))
    np.add.at(carried, (np.arange(len(carried))[:, None], c.bones), c.weights)
    sewn = [
        min((abs(carried[i] - carried[j]).max() for j in np.unique(skin[same[skin] == k])), default=1.0)
        for i in np.unique(suit)
        for k in [same[i]]
        if k in rim
    ]
    q = next(q for m in g.json["meshes"] for q in m["primitives"] if g.json["materials"][q["material"]]["name"] == "suit")
    x, n, f = g.array(q["attributes"]["POSITION"]), g.array(q["attributes"]["NORMAL"]), g.array(q["indices"]).reshape(-1, 3).astype(int)
    turned = units(np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]))
    along = dots(turned, units(n[f].sum(1)))
    print(
        f"      {hems} hems, seams {max(sewn):.4f} apart in what moves them; faces at most {np.degrees(np.arccos(along.min())):.0f} degrees off their normals"
    )
    assert hems == 5 and faces.max() == 2 and max(sewn) < 1e-3 and along.min() > 0.5


def test_what_a_suit_always_covers(who="alex"):
    """bust, hips, seat and lap are found here by their shape, not by the rule of examples/suit_marks.py. Not one of their corners may ever be drawn as
    skin, of the bust all from 3 cm above its foremost point down, or 2.5 cm below what is seen past a dress; and what is seen there may. The marks run
    evenly, all that may be skin hangs together with real skin, and no crease shows there"""
    c, g = character(who), Glb(EXAMPLES / f"{who}.glb")
    parts = {g.json["materials"][q["material"]]["name"]: q for m in g.json["meshes"] for q in m["primitives"]}
    corners = {name: np.unique(g.array(q["indices"])).astype(int) for name, q in parts.items()}
    of = lambda name, what: g.array(parts[name]["attributes"][what])[corners[name]]
    faces = {name: np.searchsorted(corners[name], g.array(parts[name]["indices"])).reshape(-1, 3) for name in ("suit", "skin")}
    assert not any(of(name, "_MARKS")[:, 3].any() for name in parts if name != "suit")
    x, n, mark = of("suit", "POSITION").astype(float), of("suit", "NORMAL"), np.round(255 * of("suit", "_MARKS")[:, 3])
    cm, f = (mark - 55) / 10, faces["suit"]

    arm, hip = (np.mean([c.file_joints[c.roles[f"{r}_{s}"]] for s in "lr"], 0) for r in ("upper_arm", "thigh"))
    middle = (x[f][..., 0].min(1) <= 1e-4) & (x[f][..., 0].max(1) >= -1e-4)
    crotch = x[f][middle][..., 1].min()
    a, b = np.unique(np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), 1), axis=0).T

    def front(height):
        """how far the front of the trunk reaches there, for every corner beside its own place across"""
        on = (x[a, 1] < height) != (x[b, 1] < height)
        t = (height - x[a[on], 1]) / (x[b[on], 1] - x[a[on], 1])
        p = x[a[on]] + t[:, None] * (x[b[on]] - x[a[on]])
        p = p[(p[:, 2] > arm[2]) & (abs(p[:, 0]) < abs(c.file_joints[c.roles["upper_arm_l"]][0]))]
        p = p[np.argsort(p[:, 0])]
        return np.interp(x[:, 0], p[:, 0], p[:, 2])

    low, high = hip[1] + 0.15, arm[1]
    t = (x[:, 1] - low) / (high - low)
    bust = (t > 0) & (t < 1) & (x[:, 2] > front(low) * (1 - t) + front(high) * t + 0.03)  # 3 cm before a straight line from belly to collarbones
    lap = (x[:, 1] > crotch - 0.03) & (x[:, 1] < hip[1] + np.where(x[:, 2] < hip[2], 0.085, 0.05))  # and hips and seat
    top = x[bust][x[bust][:, 2].argmax()]
    round_it = (np.hypot(abs(x[:, 0]) - abs(top[0]), x[:, 1] - top[1]) < 0.03) & (x[:, 2] > arm[2])
    line = np.interp(abs(x[:, 0]), ACROSS, SEEN[who])
    seen = (x[:, 2] > arm[2] + 0.02) & (x[:, 1] > line)
    bust = bust & (x[:, 1] < np.minimum(top[1] + 0.03, line - 0.025)) | round_it
    assert bust.sum() > 50 and lap.sum() > 100 and seen.sum() > 30
    assert cm[bust].max() < 0 and cm[lap].max() <= -0.5 and cm[seen].min() > 0

    inside = (mark[a] > 0) & (mark[a] < 255) & (mark[b] > 0) & (mark[b] < 255)
    jump = (abs(cm[a] - cm[b]) - 100 * np.linalg.norm(x[a] - x[b], axis=1))[inside].max()  # no more than the way from one to the other
    near, place = cKDTree(of("skin", "POSITION")).query(x)
    hem = near < 1e-5
    crease = np.degrees(np.arccos(np.clip(dots(n[hem], of("skin", "NORMAL")[place[hem]]), -1, 1))).max()
    may = cm > 0
    both = may[a] & may[b]
    spot = np.unique(np.round(x * 1e5).astype(int), axis=0, return_inverse=True)[1].ravel()
    piece = connected_components(coo_matrix((np.ones(both.sum()), (spot[a[both]], spot[b[both]])), (len(x), len(x))), directed=False)[1][spot]
    alone = may & ~np.isin(piece, piece[hem])
    print(
        f"      {may.mean():.0%} of the corners of the suit may be skin; bust {-cm[bust].max():.1f} cm or more inside, hips, seat and lap "
        f"{-cm[lap].max():.1f}; what is seen past dresses {cm[seen].min():.1f} cm or more outside, hems {cm[hem].min():.1f}, {crease:.2f} degrees"
    )
    assert jump < 0.11 and may[hem].all() and not alone.any() and hem.sum() > 100 and crease < 0.5 and 0.1 < may.mean() < 0.7


def test_nobody_sees_inside(who="alex"):
    """there is no skin under the suit: a hole in it would show the inside of the model. Pictures from all round, in poses that pull at the suit, in
    movements and on the way up from the floor; and once with a hole cut into the belly, to see that this test finds one"""
    e, ways = fresh(who), around(48)
    c, rig = e.character, e.rig
    seen = lambda R, k, **more: openings(c, rig.skin(R, rig.joints(R, rig.base)), ways[k % 4 :: 4], **more)
    made = {name: int(seen(R, k).sum()) for k, (name, R) in enumerate(poses(rig).items())}
    moving = {}
    for name in ("stretch", "bow"):
        e.place(0, 0)
        e.play(name)
        go(e, 1.2, every=1000)
        moving[name] = e.last[0]
    e.place(0, 0)
    shove(e, 700, 0.0)
    go(e, 20, until=("getting up",), every=1000)
    way = way_up(e)[0]
    moving |= {f"getting up {share:.0%}": way[int(share * len(way))] for share in (0.1, 0.3, 0.5)}
    folds = {name: (int(seen(R, k).sum()), int(seen(R, k, size=8).sum())) for k, (name, R) in enumerate(moving.items())}
    a, b = next((a, b) for n, a, b in c.parts if n == "suit")
    middle = rig.skin(rig.stand, rig.J)[c.faces].mean(1)
    belly = middle[a:b][abs(middle[a:b, :2] - [0, 1.01]).max(1) < 0.03]
    hole = np.linalg.norm(middle - belly[belly[:, 2].argmax()], axis=1) < 0.05
    hole[:a] = hole[b:] = False
    cut = seen(rig.stand, 0, faces=c.faces[~hole])
    print(
        f"      {len(made)} poses, 12 pictures of each: {sum(made.values())} places show the inside; with a hole in the belly {cut.sum()}, in {(cut > 0).sum()} of 12"
    )
    print("      in movements, 4 mm wide and 1 cm wide: " + ", ".join(f"{name} {few} and {many}" for name, (few, many) in folds.items()))
    assert not any(made.values()) and not any(many for _, many in folds.values()) and (cut > 0).sum() > 2, (made, folds)


def test_stands_still(who="alex"):
    c = character(who)
    e, feet, P = Engine(c), [c.roles["foot_l"], c.roles["foot_r"]], []
    for _ in range(int(20 / DT)):
        P.append(e.step(DT)[1][[*feet, c.roles["head"]]])
    P = np.array(P)
    drift, sway = np.ptp(P[:, :2], axis=0).max(), np.ptp(P[:, 2], axis=0).max()
    e.hold("hand_l")  # a hand that does not pull: now it stands by its own strength
    Q = np.array([e.step(DT)[1][[*feet, c.roles["head"]]] for _ in range(int(20 / DT))])
    slip, lean = np.ptp(Q[:, :2], axis=0).max(), np.linalg.norm(np.ptp(Q[len(Q) // 2 :, 2], axis=0))
    print(
        f"      at ease: feet {1000 * drift:.1f} mm, head {1000 * sway:.0f} mm; by its own strength: feet {1000 * slip:.1f} mm, head {1000 * lean:.0f} mm"
    )
    assert drift < 1e-6 and sway < 0.08 and slip < 0.004 and lean < 0.03 and e.state == "balancing"


def test_pushes(who="alex"):
    """8 directions, 3 strengths"""
    e, held, low, deep = fresh(who), {}, 9.0, 0.0
    for newtons in (150, 300, 450):
        for k in range(8):
            e.place(0, 0)
            shove(e, newtons, k * np.pi / 4)
            names, l, d = go(e, 20, until=("balanced", "falling"))
            held.setdefault(newtons, []).append("balanced" in names)
            low, deep = min(low, l), max(deep, d)
    speeds = {n: n * 0.15 / 60 for n in held}
    print("      " + "; ".join(f"{n} N ({speeds[n]:.2f} m/s): {sum(v)} of 8 held" for n, v in held.items()))
    print(f"      lowest point of the skin {100 * low:.1f} cm, limbs in each other {100 * deep:.1f} cm")
    assert sum(held[150]) == 8 and sum(held[300]) >= 5 and low > -0.04 and deep < 0.03


def test_pushed_beside_a_box(who="alex"):
    """40 pushes of 100 to 350 N towards a box, 2 to 45 cm away and knee-high to taller than a person: whoever stumbles against it finds
    their feet soon, or falls, and does not go on stepping against it"""
    e, dice = fresh(who), np.random.default_rng(11)
    fell, took, steps = 0, [], []
    for _ in range(40):
        way, gap, high = dice.uniform(0, 2 * np.pi), dice.uniform(0.02, 0.45), dice.choice([0.45, 0.85, 1.1, 2.0])
        far = 0.49 + gap
        e.place(0, 0)
        e.boxes([[far * np.sin(way), high / 2, far * np.cos(way), dice.uniform(0.6, 1.8), high, 0.5, way]])
        toward = way + dice.normal(0, 0.6)
        force = dice.uniform(100, 350) * e.body.force
        e.push("chest", force=[force * np.sin(toward), 0, force * np.cos(toward)])
        began, names = e.time, go(e, 20, until=("balanced", "falling"), every=1000)[0]
        if "falling" in names:
            fell += 1
        else:
            took.append(e.time - began)
            steps.append(names.count("step"))
    print(f"      {fell} of 40 fell; the others stood after {np.median(took):.1f} s, at most {max(took):.1f} s and {max(steps)} steps")
    assert fell <= 5 and max(took) < 8 and max(steps) < 25


def test_falls_and_gets_up(who="alex"):
    e = fresh(who)
    for k, name in enumerate(("ahead", "to the left", "back", "to the right")):
        e.time = 0.0
        e.place(0, 0)
        shove(e, 700, k * np.pi / 2)
        fall, low, deep = go(e, 20, until=("getting up",))
        up, low2, deep2 = go(e, 12, until=("standing",))
        print(
            f"      {name}: up after {e.time:.1f} s; lowest point {100 * low:.1f} cm while falling, {100 * low2:.1f} cm while getting up; "
            f"limbs in each other {100 * deep:.1f} and {100 * deep2:.1f} cm"
        )
        assert "falling" in fall and "standing" in up and min(low, low2) > -0.06 and max(deep, deep2) < 0.08, (name, fall, up)
        assert e.places[e.character.roles["head"]][1] > 0.8 * e.character.height


def way_up(e):
    """from the moment when it begins to get up until it stands. -> every pose of it, and the seconds since then"""
    poses = [(*e.last, 0.0)]
    while e.state != "standing" and len(poses) < 15 / DT:
        e.step(DT)
        poses.append((*e.last, poses[-1][2] + DT))
    assert e.state == "standing", e.state
    return [np.stack(a) for a in zip(*poses)]


def test_comes_to_rest_late_and_gets_up_in_time(who="alex"):
    """Between a table, chairs and a board even the first way up takes long to find, and whoever lies at the edge of something may slide again
    and again: neither of them may keep somebody on the floor"""
    e = fresh(who)
    things = [[0.9, 0.72, 0.9, 1.6, 0.04, 0.85, 0], [0.5, 0.23, 0.25, 0.44, 0.46, 0.44, 0.2], [0.5, 0.66, 0.05, 0.42, 0.3, 0.05, 0.2]]
    things += [[-0.75, 0.21, 0.6, 0.6, 0.42, 0.66, 0.6], [-1.0, 0.55, 0.25, 0.6, 0.7, 0.12, 0.6], [0.2, 0.25, 1.75, 1.8, 0.5, 0.4, 0]]
    things += [[0.9 + a, 0.35, 0.9 + b, 0.05, 0.7, 0.05, 0] for a in (-0.75, 0.75) for b in (-0.38, 0.38)]
    late, slides = [], 0
    for k in range(8):
        e.boxes(things)
        e.place(-0.1, -0.3, 2.4 * k)
        shove(e, 800, 0.23 * k - 0.9)
        L = e.living
        for _ in range(int(15 / DT)):
            e.step(DT)
            if e.up or not L.on:
                break
            if L.phase == "fall" and L.t >= 0.6:  # is it moved off something just now, and would it still be after a second on the floor?
                keep, L.landed = (L.landed, L.slid, L.side, L.stuck, dict(L.tried)), 0.0
                slides += L.off(0.0)
                L.landed = 1.01
                assert not L.off(0.0)
                L.landed, L.slid, L.side, L.stuck, L.tried = keep
        if e.up:
            up = Up(e.routes, *e.up.lies, e.things, 0.6, 3.0)  # as if it had taken three seconds until it lay still
            while not up.t:
                up.run(DT)
            late.append(3.0 + up.lain)
    print(f"      lies there for {min(late):.1f} to {max(late):.1f} s if it comes to rest after 3 s; seen sliding in {slides} moments")
    assert slides and max(late) < 5
    e.boxes([])


def test_gets_up_however_it_lies(who="alex"):
    """thrown over in ways that nobody chose: the four of the test before would show too kind a picture. Measured on the body as it is drawn"""
    e, dice, seen = fresh(who), np.random.default_rng(3), []
    some = np.arange(0, len(e.rig.v), 6)
    skin, limbs, rig = Skin(e.rig, some), e.routes.limbs, e.rig
    part = rig.main[some]  # fingers count as the hand, toes as the foot
    for a in (*ARMS, *LEGS):
        whole = a[3] if a in ARMS else a[2]
        part[np.isin(part, rig.kids(whole))] = whole
    for _ in range(8):
        e.place(0, 0)
        shove(e, dice.uniform(550, 850), dice.uniform(0, 2 * np.pi))
        go(e, 20, until=("getting up",), every=1000)
        assert e.up, "it did not fall, or does not get up"
        R, h, t = way_up(e)
        P = joints(e.rig, R, h)
        deep = limbs.look(R, P)[0]
        deep = (deep - np.maximum(0.0, deep[0]) * np.maximum(0.0, 1 - t / 1.5)[:, None]) * e.rig.size  # what lies in each other may take a moment
        fast = np.linalg.norm(np.diff(P, axis=0), axis=2).max() * rig.size / DT
        high = skin.heights(R, P) * rig.size
        # flesh gives way: whatever is less than 1 cm higher than the lowest point carries as well
        carry = [set(part[h < h.min() + 0.01]) for h in high]
        low_down = P[:, HIPS, 1] < 0.5 * rig.J[HIPS][1]  # later it stands on the front foot while the other one comes up beside it
        alone = DT * sum(len(c) < 2 and not c & {HIPS, SPINE, CHEST} for c in np.array(carry)[low_down])
        seen.append((deep[:, limbs.legs].max(), deep[:, ~limbs.legs].max(), -high.min(), fast, high.min(1).max(), alone))
    legs, arms, low, fast, floats, alone = np.array(seen).T
    print(
        f"      8 falls by chance: legs in each other {100 * legs.max():.1f} cm at most, arms in anything {100 * arms.max():.1f} cm "
        f"({100 * np.median(arms):.1f} cm as a rule), {100 * low.max():.1f} cm under the floor, fastest point {fast.max():.1f} m/s"
    )
    print(
        f"      lowest point never higher than {100 * floats.max():.1f} cm above the floor; as long as the hips are low, on a single foot, knee or hand for {alone.max():.1f} s at most"
    )
    assert legs.max() < 0.05 and arms.max() < 0.1 and low.max() < 0.05 and fast.max() < 4
    assert floats.max() < 0.012 and alone.max() < 1.2


def test_lies_as_long_on_a_slow_computer(who="alex"):
    """how long it lies there does not depend on the pictures a second, or on how much stands around; and no picture has to wait. Whole steps are
    looked at from the moment when it is down: while the physics brings the last arm to rest, and while it thinks about getting up"""
    e, ring = fresh(who), [[r * np.cos(a), 0.4, r * np.sin(a), 0.4, 0.8, 0.4, -a] for r in (1.6, 2.3) for a in np.arange(12) * np.pi / 6]

    def lies(angle, things):
        """-> milliseconds of one processor for every step from when it is down until it begins to get up"""
        e.boxes(things)
        e.place(0, 0)
        shove(e, 750, angle)
        steps = []
        for _ in range(20 * fps):
            t = time.process_time()
            e.step(1 / fps)
            if e.state == "getting up":
                break
            if e.state == "lying":
                steps.append(1000 * (time.process_time() - t))
        return steps

    for fps in (12, 30, 60):
        waits, long = [], []
        for k, angle in enumerate((0.0, 1.6, 2.9, 4.5)):
            # the same fall three times over: other programs slow down now this step, now that one
            took = [lies(angle, ring if k % 2 else []) for _ in range(3)]
            waits.append(len(took[0]) / fps)
            long.append(np.min(took, axis=0).max())
        print(f"      {fps} steps a second: lies there {min(waits):.1f} to {max(waits):.1f} s, longest step {max(long):.0f} ms of one processor")
        assert 1.5 < min(waits) and max(waits) < 5 and max(long) < 40
    e.boxes([])


def test_other_characters():
    """held, thrown over, up again: whatever the size, the weight and the bones are"""
    for name in ALL[2:]:
        e = fresh(name)
        shove(e, 200, 0.8)
        held, low, _ = go(e, 15, until=("standing", "falling"), every=8)
        shove(e, 700, 2.6)
        fell, low2, _ = go(e, 25, until=("standing",), every=8)
        print(f"      {name}: a push held in {held.count('step')} steps, thrown over and up again; lowest point {100 * min(low, low2):.1f} cm")
        assert "balanced" in held and "falling" in fell and "standing" in fell and min(low, low2) > -0.08, (name, held, fell)


def test_movements_flow(who="alex"):
    """from one movement into the next: no jump, feet on the floor, and a foot that stands stays there"""
    e, c = fresh(who), character(who)
    last, under, fast, low, high, slide = None, (), 0.0, 9.0, -9.0, 0.0
    main = c.main()
    feet = [np.flatnonzero(np.isin(main, [j for j in range(len(c.names)) if e.rig.own[j] in e.rig.kids(l[2])]))[::15] for l in LEGS]
    soles = lambda R, P: [
        np.einsum("nab,nb->na", M[main[f]][..., :3], c.file_points[f]) + M[main[f]][..., 3] for M in [c.matrices(R, P)] for f in feet
    ]
    for name in ("wave", "squat", "step_touch", "stretch", None):
        e.play(name)
        for k in range(55):
            R, P = e.step(DT)
            if last is not None:
                fast = max(fast, np.linalg.norm(P - last, axis=1).max() / DT)
                for x, x1 in zip(soles(R, P), under):  # the points of each foot that touch the floor now and did before
                    on = (x[:, 1] < 0.001) & (x1[:, 1] < 0.001)
                    slide = max(slide, float(np.linalg.norm((x - x1)[on][:, [0, 2]], axis=1).max(initial=0)) / DT)
            last, under = P.copy(), soles(R, P)
            if k % 3 == 0:
                y = c.skin(R, P)[:, 1].min()
                low, high = min(low, y), max(high, y)
    print(
        f"      fastest point {fast:.1f} m/s, soles {1000 * low:.1f} to {1000 * high:.1f} mm from the floor, feet on the floor slide {100 * slide:.0f} cm/s at most, while they land"
    )
    assert fast < 5 and low > -0.005 and high < 0.02 and slide < 0.2


def test_no_jolt_between_movements(who="alex"):
    """every movement into every later one, looking into 12 directions: the numbers a turn is written with depend on where one looks, the way
    from one pose to the other must not"""
    e, worst, n = fresh(who), (0.0,), round(FADE / DT)
    known = {name: e.motion(name) for name in moves.ALL} | {"standing": None}
    for a, b in combinations(known, 2):
        most = []
        for k in range(12):
            spot, fade, P = (0.0, 0.0, 2 * np.pi * k / 12 + 0.01), Fade(e.rig), []
            for name, t in ((a, 0.3 * k), (b, 0.0)):
                if known[name]:
                    known[name].begin()
                    known[name].run(t)
            for i in range(1, n + 1):
                A, B = (e.pose(known[name], spot) for name in (a, b))
                P.append(e.rig.joints(*fade.mix(A, B, i / n)) * e.rig.size)
                for name in (a, b):
                    if known[name]:
                        known[name].run(DT)
            most.append(np.linalg.norm(np.diff(P, 2, axis=0), axis=2).max() / DT**2 / 9.81)
        worst = max(worst, (max(most), a, b))
    print(f"      {len(known) * (len(known) - 1) // 2} pairs, no joint gets more than {worst[0]:.1f} g ({worst[1]} to {worst[2]})")
    assert worst[0] < 8, worst


def test_movements_with_parts_and_with_a_way(who="alex"):
    """a movement that stays (sitting, say) goes on until it is asked for something else, and then out of it; one that travels ends where it went"""
    e = fresh(who)
    low = moves.make(e.rig, "squat")
    low.loop, low.parts = False, {"in": [0, 39], "loop": [39, 48], "out": [48, len(low.hips)]}
    e.play(low)
    go(e, 6, every=1000)
    stays = e.places[e.character.roles["hips"]][1] / e.character.tall
    e.play("wave")
    names, _, _ = go(e, 4, until=("done",), every=1000)
    go(e, 0.5, every=1000)
    assert stays < 0.75 and "done" in names and e.now.motion.name == "wave", (stays, names)
    walk = moves.make(e.rig, "idle")
    walk.loop = False
    walk.hips[:, 2] += np.linspace(0, 1.2 / e.character.tall, len(walk.hips))
    e.play(walk)
    names, _, _ = go(e, 10, until=("done",), every=1000)
    go(e, 1.5, every=1000)
    x, z, _ = e.place_and_heading
    print(f"      stayed {100 * (1 - stays):.0f}% lower for as long as it was let; a movement of 1.2 m took it {z:.2f} m ahead")
    assert "done" in names and abs(x) < 0.1 and abs(z - 1.2) < 0.05 and abs(e.places[e.character.roles["head"]][2] - z) < 0.15


def test_movements_at_another_speed_and_again(who="alex"):
    """twice as quick it is over in half the time; asked for again and again it goes on until something else is played"""
    e = fresh(who)
    wave = moves.make(e.rig, "wave")
    wave.loop = False
    took = []
    for speed in (1.0, 2.0):
        e.play(wave, fade=0.2, speed=speed)
        since = e.time
        names, _, _ = go(e, 20, until=("done",), every=1000)
        took.append(e.time - since)
        go(e, 1.5, every=1000)
    e.play(wave, fade=0.2, again=True)
    rounds = 0
    for _ in range(int(3 * took[0] / DT)):
        e.step(DT)
        rounds += sum(n == "done" for n, _ in e.events)
    e.play(None)
    go(e, 2, every=1000)
    print(f"      a movement took {took[0]:.1f} s, and {took[1]:.1f} s at twice the speed; in {3 * took[0]:.0f} s it began {rounds} times anew")
    assert 0.45 < took[1] / took[0] < 0.65 and rounds in (3, 4) and e.state == "standing"


def test_taken_by_the_hand(who="alex"):
    """whoever walks comes along by the nearer hand, wherever one takes hold of them; whoever stands is pulled at the chest"""
    e, c = fresh(who), character(who)
    e.walk((0.0, 3.0))
    go(e, 1.5, every=1000)
    hands = {s: e.places[c.roles[f"hand_{s}"]].copy() for s in "lr"}
    at = 0.5 * (hands["l"] + e.places[c.roles["chest"]])
    e.take("chest", at)
    assert e.state != "falling" and e.walker.held and e.walker.held[0] == 0
    to = np.array([0.9, 0.0, 0.6])
    for k in range(120):
        e.draw(at + to * min(1.0, k / 60))
        e.step(DT)
    off = np.linalg.norm(e.places[c.roles["hand_l"]] - hands["l"] - to)
    state = e.state
    e.let_go()
    go(e, 4, every=1000)
    e.take("chest")
    pulled = e.living.on and not e.walker.held
    e.let_go()
    go(e, 4, every=1000)
    print(f"      {state} by the left hand, which was {100 * off:.1f} cm from where it was drawn to; in the end: {e.state}")
    assert state == "led" and off < 0.12 and pulled and e.state == "standing"


def test_walks_and_is_led(who="alex"):
    e, c = fresh(who), character(who)
    e.boxes([[1.0, 0.4, 0.0, 0.5, 0.8, 0.5, 0.0]])
    e.walk([[0.0, 1.2], [1.4, 1.2]], 1.0)
    names, low, _ = go(e, 15, until=("arrived",))
    x, z, a = e.place_and_heading
    assert "arrived" in names and np.hypot(x - 1.4, z - 1.2) < 0.03 and abs(a - 1.0) < 0.05 and low > -0.005
    hand = e.places[c.roles["hand_l"]].copy()
    for k in range(90):
        e.lead("l", hand + np.array([0.7, 0.1, 0.5]) * min(1.0, k / 45))
        e.step(DT)
    off = np.linalg.norm(e.places[c.roles["hand_l"]] - hand - [0.7, 0.1, 0.5])
    e.let_go()
    names, _, _ = go(e, 6, until=("arrived",))
    print(f"      walked to {x:.2f}, {z:.2f} facing {a:.2f}; led by the hand, which was {100 * off:.1f} cm from where it was drawn to")
    assert off < 0.08 and "arrived" in names


def test_nobody_goes_through_a_wall(who="alex"):
    """pushed along a wall, into a corner, and from 3 m away towards a wall, 10 cm thick each, with chairs closer than the walls"""
    e, z = fresh(who), engine(who).rig.size
    chairs = [[x, 0.2, y, 0.3, 0.4, 0.3, 0.0] for x in (-1.6, -1.1, -0.55, 0.55, 1.1) for y in (-1.2, -0.7, 0.8, 1.3)]
    for name, away, facing, angle, forces in (
        ("along a wall", 0.35, np.pi / 2, 1.1, (300, 450, 600, 900)),
        ("into a corner", 0.7, 0.0, np.pi / 4, (450, 600, 900)),
        ("from 3 m away", 3.0, np.pi / 2, 0.0, (1300, 1500)),
    ):
        behind, rising = [], [0.0]
        for f in forces:
            e.boxes([])
            e.place(-away if name == "into a corner" else 0.0, -away, facing)
            e.step(DT)
            walls = [[0, 1.25, 0.05, 12, 2.5, 0.1, 0]] + [[0.05, 1.25, -3, 0.1, 2.5, 6, 0]] * (name == "into a corner")
            e.boxes([*walls, *(np.array(chairs) + [0, 0, -away, 0, 0, 0, 0])])
            shove(e, f, angle)
            far = -9.0
            for k in range(int(20 / DT)):
                e.step(DT)
                if e.state == "standing" and k > 10:
                    break
                skin = e.rig.skin(*e.shown, slice(None, None, 3)) * z
                deep = float(skin[:, (0, 2) if name == "into a corner" else 2].max())
                if e.state == "getting up":
                    rising.append(deep)
                else:
                    far = max(far, deep)
            behind.append(far)
        print(
            f"      {name}: at most {100 * max(behind):.1f} cm behind its face, at {', '.join(map(str, forces))} N; "
            f"getting up beside it {100 * max(rising):.1f} cm"
        )
        assert max(behind) < 0.05 and max(rising) < 0.12, name
    e.boxes([])


def test_nobody_hangs_over_things(who="alex"):
    """thrown over a sofa and a table it slides down, and gets up from the floor"""
    e = fresh(who)
    sofa, table = [[0, 0.22, 0.65, 2, 0.44, 0.8, 0], [0, 0.45, 1.1, 2, 0.9, 0.15, 0]], [[0, 0.36, 0.75, 1.2, 0.72, 0.8, 0]]
    for name, things in (("a sofa", sofa), ("a table", table)):
        high, took = [], []
        for f in (700, 850, 1000):
            e.boxes([])
            e.place(0, 0)
            e.step(DT)
            e.boxes(things)
            shove(e, f, 0.0)
            for k in range(int(9 / DT)):
                e.step(DT)
                if not e.living.on:
                    break
                hips = e.living.d.xpos[1][1]
            assert e.up, (name, f, e.state)
            high.append(hips * e.rig.size)
            took.append(k * DT)
        print(f"      {name}: hips {100 * max(high):.0f} cm above the floor when it gets up, {max(took):.1f} s after the push")
        assert max(high) < 0.36 and max(took) < 7, name
    e.boxes([])


def test_nobody_lies_there_for_long(who="alex"):
    """from the moment when it is down until it gets up, however long it takes to come to rest: free, against a sideboard and onto things"""
    e = fresh(who)
    board, wall = [0, 0.25, 0.75, 1.8, 0.5, 0.45, 0], [0, 1.25, 1.05, 4, 2.5, 0.1, 0]
    sofa, table = [[0, 0.22, 0.65, 2, 0.44, 0.8, 0], [0, 0.45, 1.1, 2, 0.9, 0.15, 0]], [[0, 0.36, 0.75, 1.2, 0.72, 0.8, 0]]
    for name, things in (("on free floor", []), ("against a sideboard", [board, wall]), ("over a sofa", sofa), ("over a table", table)):
        lay = []
        for angle, facing in ((0.0, 0.0), (0.4, 2.0), (-0.3, 4.0)):
            e.boxes(things)
            e.place(0, 0, facing)
            shove(e, 800, angle)
            seen = []
            while "getting up" not in seen and len(seen) < 20 / DT:
                e.step(DT)
                seen.append(e.state)
            lay.append((len(seen) - seen.index("lying")) * DT if "lying" in seen else 0.0)
        print(f"      {name}: lies there for {', '.join(f'{t:.1f}' for t in lay)} s")
        assert max(lay) < 5, name
    e.boxes([])


def test_who_lies_on_something_rests_on_it(who="alex"):
    """thrown over a bench and lying on it with a part of the body, nobody drops through it when they begin to get up"""
    e, c = fresh(who), character(who)
    box, deeper = [0, 0.225, 1.3, 1.6, 0.45, 0.4, 0], []
    within = lambda: float(depth(c.skin(e.turns, e.places)[::5], np.array([box])))
    for angle, facing in ((0.0, 0.0), (0.3, 2.0), (-0.3, 4.0), (0.0, 3.1)):
        e.boxes([box])
        e.place(0, 0, facing)
        shove(e, 800, angle)
        lay, k = 0.0, 0
        while e.state != "getting up" and k < 20 / DT:
            lay, k = within() if e.state == "lying" else lay, k + 1
            e.step(DT)
        drop = []
        while e.state == "getting up" and len(drop) < 0.25 / DT:
            drop.append(within() - max(0.0, lay))
            e.step(DT)
        deeper += [max(drop, default=0.0)]
    print(f"      in the first quarter of a second at most {', '.join(f'{100 * max(0, d):.1f}' for d in deeper)} cm deeper in the bench than it lay")
    assert max(deeper) < 0.06
    e.boxes([])


def test_boxes_in_the_way(who="alex"):
    """grazed, it goes past; straight ahead, it stops in front and says so; with the corners given, it goes round"""
    e, c = fresh(who), character(who)
    ways = (
        ("at the edge", [0.5, 0.4, 1.2, 0.6, 0.8, 0.5, 0.0], [[0.0, 2.4]], 0.05),
        ("straight ahead", [0.0, 0.4, 1.2, 0.8, 0.8, 0.5, 0.0], [[0.0, 2.4]], None),
        ("with corners", [0.0, 0.4, 1.2, 0.8, 0.8, 0.5, 0.0], [[0.75, 0.6], [0.75, 1.8], [0.0, 2.4]], 0.05),
    )
    for name, box, way, most in ways:
        e.place(0, 0)
        e.boxes([box])
        e.walk(way)
        deep, short = 0.0, None
        for k in range(450):
            e.step(DT)
            if k % 3 == 0:
                x = np.abs(c.skin(e.turns, e.places) - box[:3]) - np.array(box[3:6]) / 2
                deep = max(deep, float((-x.max(1)).max()))
            short = next((more["short"] for n, more in e.events if n == "arrived"), None)
            if short is not None:
                break
        print(f"      box {name}: ended {short:.2f} m short of the place, at most {100 * deep:.1f} cm in the box")
        # what goes in is a hanging hand: 24 cm are kept between the box and the middle of the body
        assert deep < 0.10 and (short < most if most else 1.4 < short < 2.0), name
    e.boxes([])


def test_gaze_effort_and_breath(who="alex"):
    e, c = fresh(who), character(who)
    go(e, 1)
    head = c.roles["head"]
    e.look([1.0, c.height, 1.0])
    go(e, 1.5)
    ahead = e.turns[head] @ [0, 0, 1]
    turned = np.degrees(np.arctan2(ahead[0], ahead[2]))
    calm = dict(e.effort)
    e.play("squat")
    knee = 0.0
    for _ in range(75):
        e.step(DT)
        knee = max(knee, e.effort["shin_l"])
    print(f"      head turned {turned:.0f} of 45 degrees; knee works at {100 * calm['shin_l']:.0f}% standing, {100 * knee:.0f}% in a squat")
    assert 25 < turned < 46 and calm["shin_l"] < 0.15 and knee > calm["shin_l"] + 0.1 and set(e.effort) <= set(c.roles)


def test_a_hand_at_the_mouth(who="alex"):
    """whoever drinks and is looked at from the side looks back with the eyes only, or the cup would be at the cheek; with the hand down again
    the head turns as ever. The same movement with somebody to look at and without"""
    c, seen = character(who), []
    for at in (None, [3.0, 1.5, 0.0]):
        e = Engine(c)
        rig, maker = e.rig, moves.Maker(e.rig)
        mouth = rig.J[HEAD] + [0.0, 0.03, 0.10]
        fingers = np.array([-0.8, 0.3, 0.4])
        wrist = mouth + [0.0, -0.02, 0.06] - fingers * 0.08 / np.linalg.norm(fingers) * [SIDE[0], 1, 1] - rig.J[ARMS[0][1]]
        drink = maker.moment(hands=((wrist * [SIDE[0], 1, 1] / rig.arm[0] * 0.475, fingers, (0.0, 0.0, -1.0), (0.5, -1.0, 0.0)), None))
        e.look(at)
        go(e, 2, every=1000)
        e.play(moves.woven(rig, "drink", (0.0, 1.2, 4.2, 5.4), [maker.moment(), drink, drink, maker.moment()], False))
        path = []
        for _ in range(int(8 / DT)):
            e.step(DT)
            R, P = e.shown
            path.append((P[HEAD] + R[HEAD] @ (mouth - rig.J[HEAD]), R[CHEST].T @ R[HEAD]))
        seen.append([np.stack(x) for x in zip(*path)])
    (still, plain), (looks, turned) = seen
    angle = lambda A, B: np.degrees(np.arccos(np.clip((np.einsum("tab,tab->t", A, B) - 1) / 2, -1, 1)))
    there = slice(int(1.3 / DT), int(4.1 / DT))
    off = 1000 * np.linalg.norm(looks - still, axis=1)[there].max() * rig.size
    before, after, fast = angle(turned, plain)[0], angle(turned, plain)[-1], angle(turned[1:], turned[:-1]).max() / DT
    print(
        f"      the mouth is {off:.1f} mm off at most; the head turned {before:.0f} degrees before and {after:.0f} after, {fast:.0f} a second at most"
    )
    assert off < 5 and before > 45 and after > 45 and fast < 300


def test_the_head_turns_calmly(who="alex"):
    """somebody to look at appears on the other side: the head goes there without haste, and is there soon"""
    e = fresh(who)
    sides = []
    for at in ([2.0, 1.5, 1.0], [-2.0, 1.5, 1.0]):
        e.look(at)
        for _ in range(90):
            e.step(1 / 30)
            R = np.asarray(e.turns).reshape(-1, 3, 3)
            R = R[e.character.roles["chest"]].T @ R[e.character.roles["head"]]
            sides.append(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
    fast, way = 30 * np.abs(np.diff(sides)).max(), np.array(sides[90:])
    there = np.argmax(abs(way - way[-1]) < 0.1 * abs(way[-1] - sides[89])) / 30
    print(f"      from {sides[89]:.0f} to {way[-1]:.0f} degrees: at most {fast:.0f} degrees a second, nearly there after {there:.2f} s")
    assert abs(way[-1] - sides[89]) > 60 and fast < 160 and there < 1.4


def test_effort_now_and_then():
    """on a slow device it is enough to look at every fourth step how hard the joints work"""
    seen = []
    for every in (1, 4):
        e = Engine(character("sam"), effort_every=every)
        e.play("squat")
        t = time.process_time()
        rows = [list(e.effort.values()) for _ in range(180) if e.step(1 / 60)]
        seen.append((np.array(rows), (time.process_time() - t) / 180 * 1000))
    (often, a), (seldom, b) = seen
    off = np.abs(often - seldom).max(), np.abs(often - seldom).mean()
    print(f"      a step of 1/60 s takes {b:.1f} ms instead of {a:.1f}; effort is off by {100 * off[0]:.0f}% at most, {100 * off[1]:.1f}% on average")
    assert off[0] < 0.15 and off[1] < 0.02


def test_rude_treatment(who="alex"):
    """everything at once, by chance: nothing breaks, and in the end it stands again"""
    dice = np.random.default_rng(5)
    e, c, low = fresh(who), character(who), 9.0
    e.boxes([[1.3, 0.4, 0.0, 0.8, 0.8, 1.2, 0.3]])
    for k in range(int(20 / DT)):
        if k % 23 == 0:
            what, role = dice.integers(7), str(dice.choice(["chest", "head", "hand_l", "forearm_r", "hips", "shin_l"]))
            at = e.places[c.roles[role]] + dice.uniform(-0.6, 0.6, 3)
            [
                lambda: e.push(role, force=dice.uniform(-400, 400, 3)),
                lambda: e.hold(role),
                lambda: e.pull(at),
                e.let_go,
                lambda: e.walk(dice.uniform(-1.5, 1.5, 2)),
                lambda: e.lead("r", e.places[c.roles["hand_r"]] + dice.uniform(-0.4, 0.4, 3)),
                lambda: e.play(str(dice.choice(list(moves.ALL)))),
            ][what]()
        R, P = e.step(DT)
        assert np.isfinite(P).all() and np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max() < 1e-6
        low = min(low, P[:, 1].min())
    e.let_go()
    e.play(None)
    for _ in range(25):
        go(e, 1, every=1000)
        if e.state == "standing":
            break
    print(f"      lowest joint {100 * low:.1f} cm; in the end: {e.state}")
    assert e.state == "standing" and low > -0.08


def test_speed(who="alex"):
    e, times = fresh(who), {}
    dt = 1 / 60
    for name, start in (("standing", lambda: 0), ("squat", lambda: e.play("squat")), ("pushed", lambda: shove(e, 250, 0.0))):
        start()
        e.step(dt)
        t = time.process_time()  # other programs may be running
        for _ in range(90):
            e.step(dt)
        times[name] = (time.process_time() - t) / 90 * 1000
    print("      milliseconds of one processor for a step of 1/60 s: " + ", ".join(f"{k} {v:.1f}" for k, v in times.items()))
    assert max(times.values()) < 60


if __name__ == "__main__":
    words = [w for w in sys.argv[1:] if w not in ("alex", "sam")]
    people = [w for w in sys.argv[1:] if w not in words] or ("alex", "sam")
    for name, run in list(globals().items()):
        if name.startswith("test_") and all(w in name for w in words):
            for who in people if "who" in inspect.signature(run).parameters else ("",):
                t = time.time()
                run(*filter(None, [who]))
                print(f"ok    {name} {who} ({time.time() - t:.1f} s)", flush=True)
