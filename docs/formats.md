# The two formats of the Neural series

Every repo of the series reads these two, and no others. Both can be written by hand or from any tool.

## The common pose

All turns are counted from one pose: upright, facing **+z**, the character's left at **+x**, **y** up, arms level to the sides with palms down, legs straight down, feet pointing ahead. Metres, seconds, radians.

A turn says how a bone is turned **in the room**, not relative to the bone it hangs on. If every turn is "nothing", the character stands in the common pose, whatever pose its file was made in. That is why a movement made for one character fits another: no retargeting by hand.

## Roles

| Role | Bones |
| --- | --- |
| Trunk | `hips`, `spine`, `chest`, `neck`, `head` |
| Arms | `collar_l`, `upper_arm_l`, `forearm_l`, `hand_l`, and the same with `_r` |
| Legs | `thigh_l`, `shin_l`, `foot_l`, `toes_l`, and the same with `_r` |
| Fingers | `thumb_1_l` to `thumb_3_l`, then `index`, `middle`, `ring`, `little` |
| Eyes | `eye_l`, `eye_r` |

Needed are the trunk and, on both sides, upper arm, forearm, hand, thigh, shin and foot. Everything else is optional. Other bones may lie between them; they go along with the bone they hang on.

## Characters: `.glb`

An ordinary glTF 2.0 file with a skinned mesh. Nothing special is required: the engine finds the roles by the names of the bones (Mixamo, Unreal, Rigify and VRM names are known). If it cannot, name them when loading, or write them into the file, at its top level:

```json
"extras": { "neural_character": { "version": 1, "roles": { "hips": "name of the node", "spine": "..." } } }
```

The skin should be closed, because the weight of each part of the body is taken from it.

`examples/alex.glb` is the free example character of the series: an average adult in a short suit, made by `examples/make_alex.py` from the CC0 body data of [MakeHuman](https://github.com/makehumancommunity/makehuman). It is CC0 as well.

## Movements: `.motion.json`

| Field | Meaning |
| --- | --- |
| `neural_motion` | 1, the version |
| `name`, `fps`, `frames` | what it is, pictures a second, how many |
| `loop` | true if the last picture flows into the first |
| `bones` | the roles that are moved, in this order |
| `turns` | base64 of 16-bit integers, little endian: frames × bones × 4 (x, y, z, w), each 32767 times its value |
| `hips` | base64 of 32-bit floats: frames × 3, where the hips are; **1 is as high as this character's hips in the common pose** |
| `parts` | optional: `{"in": [0, 40], "loop": [40, 100], "out": [100, 140]}`, for movements such as sitting down, staying and getting up |
| `about` | optional notes: author, licence, which hand touches what |

Bones that a movement does not name go along with the bone they hang on.

In Python: `nce.Motion.load(path)`, `motion.at(seconds)`, `motion.on(character, seconds)`.
