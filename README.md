# NeuralCharacterEngine

Brings any rigged character to life: balance, pushes, falls, getting up, blending, gaze and touch.

**Status: works, and is young.** A character with a skeleton, two arms and two legs stands, moves, walks, is pushed and pulled, catches itself with steps, falls when it is too much, and gets up again. There is no recorded movement and no trained network in it: everything is worked out from the shape of the character, on an ordinary processor.

## Try it

```sh
git clone https://github.com/DragonLord1998/NeuralCharacterEngine
cd NeuralCharacterEngine
pip install .
python -m nce.demo examples/alex.glb
```

A page opens. Tap the body to push it, drag it to pull, take a hand to lead it, tap the floor to walk there. The arrow keys push as well, once the picture has been clicked. Your own `.glb` works in the same way, and `.motion.json` files named after it appear among the movements.

In a program of your own:

```python
import nce
from nce import Engine

engine = Engine(nce.load("examples/alex.glb"))   # or your own: Mixamo, Unreal, Rigify and VRM names are known
engine.play("squat")
engine.push("chest", force=[0, 0, 300])          # newtons
engine.step(1 / 60)
engine.turns, engine.places, engine.state, engine.effort
```

Everything it can do, and how it works, is in [docs/engine.md](docs/engine.md). The two formats that the series shares are in [docs/formats.md](docs/formats.md).

## What works

- [x] Load a rigged character (glTF) and find its hips, spine, head, arms and legs by itself
- [x] Give it a physical body: weight from its own shape, joints as strong as a person's, feet on a floor
- [x] Keep balance when pushed or pulled, step to catch itself, fall softly and get up again
- [x] Blend between movements without jumps, look at things, react to touch
- [x] Walk to a place, come along when led by the hand, stop in front of boxes
- [x] Say how hard each joint works
- [ ] Later: a small network that learns to balance

## Measured

By `python tests/test_engine.py`, on a laptop with an Intel Core i3-8130U (2 cores, 2018) that had other work to do at the same time. Alex is 1.66 m tall.

| | |
| --- | --- |
| Weight of Alex | 52.4 kg, from the volume of a closed skin at 985 kg/m³. With holes cut into the skin: 49.7 kg, and `engine.closed` is false |
| Stands for 20 s | feet move 0.0 mm. By its own strength in the physics, held by a hand that does not pull: feet 1.3 mm, head 8 mm |
| Pushed at the chest for 0.15 s, 8 directions each | 150 N: 8 of 8 held. 300 N: 7 of 8. 450 N: 2 of 8. (For somebody of 60 kg; Alex gets less by the weight.) The others fell |
| Thrown over to 4 sides (700 N) | stands again after 7 to 8 s, every time |
| Lowest point of the skin | 1.5 cm under the floor when pushed, 2.8 cm when it lands, 2.3 cm while it gets up; 3.6 cm in 40 s of random rough treatment |
| Arms and legs in each other or in the trunk | at most 0.4 cm in these falls, 2.2 cm while getting up. Thighs against the trunk are not counted, see below |
| Movements into each other | soles 0.1 mm under to 2.8 mm above the floor; a landing foot slides at up to 10 cm/s |
| Five other bodies and skeletons | all held a push of 200 N with one step, were thrown over by 700 N and got up; lowest point 3.2 cm under the floor |
| Boxes | with the corners given it walks round one without touching it. Walking close by, the hanging hand went 9 cm into its edge |
| Time for one step of 1/60 s (16.7 ms) | 3 ms standing, 7 to 9 ms blending, 7 to 11 ms while the physics is at work, on one processor |

`python tests/test_engine.py` takes 2 to 4 minutes; with a word behind it, such as `falls`, only that part runs.

The other characters of the tests are made out of Alex: 1.45 m, 1.95 m, 1.70 m and heavy, one with the names of another program and seven more bones in between, and one without collar bones, toes, fingers and eyes. No character of another maker has been tried yet.

## Still open

- Harder pushes throw it over more often than they would a sporty person, and it never takes a run or holds on to anything.
- Pushed while a movement has it sitting or lying, it tries to stand, and usually falls.
- The step in which it decides how to get up takes about 0.13 s, which can be seen as a short stop.
- Getting up close to a wall, the head or an arm can reach about 12 cm into it.
- In a deep squat the thighs press up to 10 cm into the belly; the skin does not give way there. That is the work of [NeuralBody](https://github.com/DragonLord1998/NeuralBody).
- It stops in front of a box and looks for no way round. Give `walk` the corners; [NeuralHome](https://github.com/DragonLord1998/NeuralHome) finds them for its flat.
- The floor is flat. No stairs, no slopes.

## The Neural series

Seven repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does |
| --- | --- |
| **NeuralCharacterEngine** (you are here) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch |
| [NeuralBody](https://github.com/DragonLord1998/NeuralBody) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness |
| [NeuralMotion](https://github.com/DragonLord1998/NeuralMotion) | Turns text into animations that are cleaned, looped and ready to blend |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything |
| [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) | Puts all parts together in one app |

## Characters

`examples/alex.glb` is an average adult in a short suit, free for any use (CC0). `examples/make_alex.py` makes it from the body data of [MakeHuman](https://github.com/makehumancommunity/makehuman), which is CC0 too. No other character data belongs in this repo.

The six movements in `examples/moves` are made of rules by `nce/moves.py` and are free for any use as well (CC0).

## Built on

[MuJoCo](https://github.com/google-deepmind/mujoco) by Google DeepMind does the physics (Apache License 2.0), with [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD licences). They are installed by `pip`; nothing of theirs is copied into this repo. The page uses no library.

## Licence

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
