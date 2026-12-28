# The engine

```python
import nce
from nce import Engine

engine = Engine(nce.load(nce.example("alex")))
engine.play("wave")
engine.push("chest", force=[0, 0, 300])
while True:
    turns, places = engine.step(1 / 60)
```

Metres, seconds, radians, newtons. **y** is up, the character begins at 0, 0 and faces **+z**. Bones are named by their role (`"forearm_l"`), by the name they have in the file, or by their number.

## What it gives

| | |
| --- | --- |
| `turns` | bones × 3 × 3: how each bone is turned in the room, counted from the common pose ([formats.md](formats.md)) |
| `places` | bones × 3: where each bone begins |
| `matrices` | bones × 3 × 4 for a graphics card: they move the points of the file |
| `state` | `standing`, `playing`, `walking`, `led`, `balancing`, `stepping`, `falling`, `lying`, `getting up` |
| `effort` | `{"shin_l": 0.12, ...}`: how hard each joint works, 0 to 1 of what it can. A joint has the name of the bone it moves, so `shin_l` is the left knee. On a slow device `Engine(character, effort_every=4)` works it out in every fourth step only |
| `torque` | the same in newton metres |
| `breath` | how far it has breathed in: 0 to about 1 at rest, more after hard work |
| `events` | what happened in the last step, as `(name, details)`: `pushed`, `held`, `let go`, `led`, `touched`, `step`, `balanced`, `falling`, `getting up`, `standing`, `arrived`, `interrupted`, `done` |
| `place_and_heading` | x, z and the angle it faces; 0 is +z, a quarter turn to its left is +π/2 |
| `weight`, `closed` | kilograms, from the volume of the skin at 985 kg/m³. Tiny holes and loose sheets such as lashes do no harm. With larger holes `closed` is false, and the weight is a guess |

## What one can ask for

| | |
| --- | --- |
| `play(motion, fade=0.8, speed=1, again=False)` | a `Motion`, a `.motion.json` file, one of `nce.moves.ALL`, or `None` to just stand. A movement with the parts `in`, `loop` and `out` stays in its loop until the next one is asked for. `speed`: 0.25 to 3 times its own. `again`: when it is over it begins anew |
| `push(bone, point, force, seconds=0.15)` | a shove. Without a point it hits the middle of that part of the body |
| `hold(bone, point)`, `pull(to)`, `let_go()` | a hand takes hold, draws towards a place, lets go. The further the hand is away, the harder it pulls |
| `lead(hand, to)` | by the hand, `"l"` or `"r"`: the arm follows, and when that is not enough the character walks along. `to=None` or `let_go()` ends it |
| `take(bone, point, lead=True)`, `draw(to)` | for a page where people take hold with a mouse or a finger: by a hand or a forearm it is led, whoever walks comes along by the nearer hand, everything else is held and pulled. `draw` says where that hand is now, `let_go()` ends it |
| `walk(to, facing=None)` | to a point (x, z) on the floor, or along several |
| `look(at)` | a place in the room, or `None`. Eyes and head turn there. While a hand is at the face, as in drinking, eating or brushing the hair, only the eyes do |
| `touch(bone, point)` | a light touch: it looks there, and what is touched gives way a little |
| `boxes(rows)` | what stands around: x, y, z of the middle, width, height, depth, angle. It falls against them, slides down from what it falls onto, does not walk into them, and gets up beside them. It looks for no way round them: give `walk` the corners of the way |
| `place(x, z, facing)` | stands there at once |

While it is off balance, on the floor or getting up, `play` and `walk` wait until it stands. A walk that is disturbed ends with `interrupted`; ask again if it still matters. `arrived` has the detail `short`: how many metres are missing, if a box was in the way.

## Ready beforehand

Before a character can move, the engine finds out from its skin how heavy each part is, where it feels the floor and how it stands. That takes about a second here and several in a browser. It can be done once:

```sh
python -m nce prepare alex.glb
```

This writes `alex.prepared.json` beside it (in a program: `nce.prepare("alex.glb")`). `nce.load("alex.glb")` finds it there. If both come over a network, it is `nce.load(bytes_of_the_glb, prepared=bytes_of_the_json)`. The character moves exactly the same with and without it.

The file is plain JSON. A page can use these parts of it to show the character before the engine runs:

| Field | Meaning |
| --- | --- |
| `format` | 1; another number means another shape of this file |
| `character`, `code` | SHA-256 of the `.glb` and of the six modules the numbers come from. If one of them does not fit, the engine leaves the file aside and works everything out anew |
| `bones` | their names in the order of the engine, which is not always that of the file |
| `roles` | `{"hips": 0, ...}`: which of them is what |
| `pose` | bones × 12 numbers, row by row, like `matrices`: how it stands at 0, 0 when it faces +z |

`stand`, `base`, `weight`, `doubt`, `parts` and `touch` are for the engine alone. The sum of the code is taken from the `.py` files; where only compiled ones lie, a prepared file is not used. Alex and Sam have theirs beside them in `examples/`.

## How it works

Four things take turns, and each begins with the pose and the speed that the one before it left.

1. **Movements** ([engine.py](../nce/engine.py), [limbs.py](../nce/limbs.py)). Each frame the lowest point of the skin is looked for, so that feet stand on the floor whatever the length of the legs. Between two movements the trunk and the arms turn over; a foot that has to stand elsewhere is lifted and put there, first one, then the other.
2. **Its own strength** ([body.py](../nce/body.py), [living.py](../nce/living.py)). From the first push on, a body of 17 parts moves in MuJoCo. The weight of each part comes from the skin around its bone. 160 times a second a small sum is solved: which forces under the feet and in the joints bring the weight over the feet and keep the pose, with no joint stronger than a person's. Knees, elbows and hips hang on cords that do not let them bend further than a person's. Where the body would come to rest decides about steps (the "capture point"): if it lies outside the feet, a foot is put there. Whoever stumbles against furniture is held up by it and pushes off it with the hands, for a moment and only away from it, and no foot is put where something stands. If steps no longer help, it lets go, turns, holds out its arms and rolls.
3. **Getting up** ([rise.py](../nce/rise.py), [reach.py](../nce/reach.py)). Made of a few moments: from the back it sits up, draws its feet in and rises from a squat; from the belly over hands and knees with one foot ahead. Before it begins, several ways from where it lies to the first of these moments are looked at roughly, to different places if furniture is near: rolling over the left or the right side, knees drawn in sooner or later, legs kept apart. At first the joints turn, and the trunk always rests on the floor, or on the bench or the bed that it lies on until it is past the edge, tilted so that the pressure under it is below its weight: it rolls over hip and shoulder. Then both arms look for their way through some hundred poses, moment by moment: out from under the trunk, round the head and the knees, away from the floor and the walls. The way that looks best is made clean: what goes through the floor is lifted, and a leg or an arm that goes through another part swings aside. If that does not go well, the next one is tried, and after two of them the better one again, its arms through poses that lie closer together. A whole way is looked at in one go ([many.py](../nce/many.py)), and this thinking is cut into pieces of a few milliseconds. Each counts as what it usually takes, and together they get a tenth of every second, or half as much again once a way has gone wrong, whatever the pictures a second and however quick the computer. It begins when the body has come to rest, so it never adds to the work of the physics. Somebody lies there for about three seconds as a rule, longer among furniture. If no good way is found, the best one so far is taken, 4.3 seconds after coming down at the latest, or half a second later if even that one goes through something. If there is none at all by then, as happens between many things, it thinks four times as hard until there is one. Where a joint would still move too fast, that part of the way takes longer.
4. **Walking and being led** ([walk.py](../nce/walk.py)). Steps are planned by distance and speed; feet stay where they stand.

On top of all this come gaze, breathing, shifting weight and relaxed fingers ([soul.py](../nce/soul.py)).

**Any size.** Inside, everybody is 1.65 m tall and weighs 60 kg. Lengths, times and forces are converted on the way in and out as they are for bodies of the same shape: somebody twice as tall falls 1.4 times as slowly. So the same rules hold for somebody small and for a giant.

**Any skeleton.** Bones without a role go along with the bone they hang on. Collar bones, toes, fingers and eyes may be missing.
