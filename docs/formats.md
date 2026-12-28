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

Parts of the mesh that use the same accessors share their points. They are read once, in the order of the file, so `nce.load(path).file_points` has as many as the file, and point 100 is the same one for the engine and for whoever draws the file.

### Hair

Optional, beside `roles` in `extras.neural_character`. A file without it has no hair.

```json
"hair": { "strands": 29, "count": 14000, "points": 24, "size": 2.0,
          "guides": 30, "guide_points": 16, "led_by": 31, "share": 32,
          "colour": [0.0165, 0.0126, 0.0108], "stiffness": 0.3, "role": "head" }
```

`strands`, `guides`, `led_by` and `share` are numbers of accessors of the file.

| Field | Meaning |
| --- | --- |
| `strands` | every hair: `count` × `points` × 3, root first, as normalised 16-bit integers. Times `size` they are metres |
| `guides` | the few hairs that are moved: guides × `guide_points` × 3 floats, metres, root first |
| `led_by` | for every strand the numbers of the 3 guides it follows |
| `share` | how much each of these 3 counts, normalised 16-bit integers; together 1 |
| `colour` | red, green, blue as light (linear, not as in a picture) |
| `stiffness` | 0 hangs like silk, 1 keeps its shape |
| `role` | the bone it grows on |

Strands and guides are in the pose of the file, like the points of the skin. First they go along with the bone they grow on. What the guides do beyond that, the strands follow, each point at the same part of its length:

    strand point = its rest place + sum over the 3 guides of share × (guide now - guide at rest)

`nce.load(path).hair` is a dictionary with the same names, `strands` in metres, everything facing +z; or `None`. The engine itself does not move hair.

### Marks on the skin

Optional: the vertex attribute `_MARKS`, 4 unsigned bytes, normalised to 0 to 1. They tell a shader what lies at a point of the skin: **lip**, **nail**, **moist** (the inside of the mouth), and on the part `suit` **cover**: how far a point lies from what the suit always covers, for a shader that draws skin in place of the rest while somebody wears clothes over it. If one part of the mesh has it, all have it; on every other part the fourth byte is 0 and means nothing.

**Cover** is a distance in cm, in a straight line from the edge of the nearer of two zones: the bust, and hips, seat and lap.

| byte | 0 to 1 | cm from the edge |
|---|---|---|
| 0 | 0 | 5.5 or more inside a zone: always covered |
| 55 | 0.216 | 0, the edge |
| 155 | 0.608 | 10 outside |
| 255 | 1 | 20 or more outside |

So `cm = (255 * cover - 55) / 10`. Draw skin only where cm is above 0, whatever anybody sets: the zones are the least that stays covered. Who wants to cover more draws the line at a larger number, with the same file. The value runs evenly across the edge, so the line is smooth although the mesh is coarse: it lies within 2 mm of the true one. It says nothing about the look of what is covered. There is no skin under the suit, so all this changes nothing but the look of the suit itself.

Where the zones end, for both examples by the same rule (`examples/suit_marks.py`):

- **Bust**: 12.5 cm below its foremost point, at the sides 2 cm in front of the shoulder joints, and above along the line of an ordinary neckline. That line lies 1.5 cm below all that one can see of the body past the necklines and armholes of the dresses of [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth), from all round the front, level and from 15 degrees above; so under a dress there is skin, and no suit. It never comes nearer than 3 cm to the foremost point. There is no zone on the back.
- **Hips, seat and lap**: from 10 cm above the hip joints, higher behind and lower in front, to 4.5 cm below the crotch.

A dress with a lower neckline shows the suit there. Put it into the table in `suit_marks.py` and run that again; the 3 cm stay.

A test finds bust, hips, seat and lap by their shape and checks that they lie inside, and that what is seen past the dresses lies outside.

### The example characters

`examples/alex.glb` is the main character of the series: an adult in a short suit, with hair and marks, by DragonLord1998, CC BY 4.0. `examples/sam.glb` is the second one: an average adult in a short suit, with marks and without hair, made by `examples/make_sam.py` from the body data of [MakeHuman](https://github.com/makehumancommunity/makehuman), CC0. Who made what is in [examples/CREDITS.md](../examples/CREDITS.md).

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

In Python: `nce.Motion.load(path)`, or the bytes of the file, `motion.at(seconds)`, `motion.on(character, seconds)`.
