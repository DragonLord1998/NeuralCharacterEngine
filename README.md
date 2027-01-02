# NeuralCharacterEngine

Brings any rigged character to life: balance, pushes, falls, getting up, blending, gaze and touch.

**[Open the demo](https://dragonlord1998.github.io/NeuralCharacterEngine/)**. The character creator: 46 sliders for body and face of Alex, sizes in cm, poses, softness, skin, eyes and hair. The engine itself, with balance, pushes, falls and getting up, can be tried in the [flat of NeuralStudio](https://dragonlord1998.github.io/NeuralStudio/#flat). It runs in the browser and needs WebGPU: a current Chrome, Edge, Safari or Firefox; on an iPad or iPhone, system version 26 or later. Nothing is installed.

[![The character creator: sliders change the legs, shoulders, muscles, skin, smile and eyes of Alex](docs/demo.gif)](https://dragonlord1998.github.io/NeuralCharacterEngine/)

**Status: works, and is young.** A character with a skeleton, two arms and two legs stands, moves, walks, is pushed and pulled, catches itself with steps, falls when it is too much, and gets up again. There is no recorded movement and no trained network in it: everything is worked out from the shape of the character, on an ordinary processor.

**Where it stands (29 December 2026):** works, online: balance, steps, falls and getting up for any character with arms and legs, on a computer and in a page, and a character creator for Alex with its own layouts for iPhone and iPad. The ankles are being worked on. What is done, in progress and next: [Roadmap.md](Roadmap.md).

![Alex is pushed, catches it with a step, falls at the second push, gets up again and stands](docs/balance.gif)

## Try it

```sh
git clone https://github.com/DragonLord1998/NeuralCharacterEngine
cd NeuralCharacterEngine
pip install .
python -m nce.demo alex
```

A page opens. Tap the body to push it, drag it to pull, take a hand to lead it, tap the floor to walk there. The arrow keys push as well, once the picture has been clicked. Your own `.glb` works in the same way, and `.motion.json` files named after it appear among the movements.

In a program of your own:

```python
import nce
from nce import Engine

engine = Engine(nce.load(nce.example("alex")))   # or the file of your own: Mixamo, Unreal, Rigify and VRM names are known
engine.play("squat")
engine.push("chest", force=[0, 0, 300])          # newtons
engine.step(1 / 60)
engine.turns, engine.places, engine.state, engine.effort
```

Everything it can do, and how it works, is in [docs/engine.md](docs/engine.md). The two formats that the series shares are in [docs/formats.md](docs/formats.md).

## Character creator

<https://dragonlord1998.github.io/NeuralCharacterEngine/creator/> shapes Alex in the browser: 46 sliders for body and face, sizes in cm to type in, poses by pulling a hand or a foot, softness to paint, skin, eyes and hair. Figures are saved as files, and the surface goes to other programs as OBJ. Alex always wears the suit there. Skin, eyes and hair are drawn by [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders), so Alex looks the same there as in the flat and in the cloth designer. It needs WebGPU. What is in the folder: [creator/README.md](creator/README.md). On an iPhone there is a tape measure under the thumb, on an iPad a panel with all sliders of a region: [how it works](creator/README.md#on-an-iphone-and-an-ipad).

## Completed

- [x] Load a rigged character (glTF) and find its hips, spine, head, arms and legs by itself
- [x] Give it a physical body: weight from its own shape, joints as strong as a person's, feet on a floor
- [x] Keep balance when pushed or pulled, step to catch itself or push off furniture, fall softly and get up again
- [x] Blend between movements without jumps, look at things, react to touch
- [x] Walk to a place, come along when led by the hand, stop in front of boxes
- [x] Arms that hang loosely and swing against the legs while walking, past the chest and hips of this body and not through them
- [x] Say how hard each joint works

## Planned

In progress:

- [ ] Ankles that bend no farther than real ones
- [ ] `startEngine` from the page of this repository, without a copy of it

Next:

- [ ] Creator: muscles that rise under the skin
- [ ] Creator: figures that NeuralStudio and the cloth designer can open
- [ ] Creator: tried on a real iPad
- [ ] Pushed while walking, more steps and fewer falls
- [ ] Better ways up from the floor in narrow places
- [ ] A small network that learns to balance

The full list, brought up to date with every change: [Roadmap.md](Roadmap.md).

## From a web page, while it runs

Everything here is also at `https://dragonlord1998.github.io/NeuralCharacterEngine/`, as it lies in this folder, a minute after every change. A page can load it from there without a copy or a build: the characters (`examples/alex.glb`) with what the engine has to know about them ([prepared beforehand](docs/engine.md#ready-beforehand)), and the modules of Python for [Pyodide](https://pyodide.org) with what they need in a browser. `browser.json` says what there is to load, and [docs/browser.md](docs/browser.md) how it goes together. It is the same engine: a fall and getting up again end within 0.3 mm of where they end natively. [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) takes its parts that way.

A copy of this folder on a server of your own can do it in one call. It starts Python, MuJoCo and somebody in a worker, and gives the bones 30 times a second:

```js
import { startEngine } from './NeuralCharacterEngine/js/engine.js';

const engine = await startEngine({ character: 'alex.glb', onmoment: ({ time, state, bones }) => {} });
engine.say({ walk: [0, 2] });
```

Before that, `node tools/freeze.mjs` has to run once in the folder. It makes `js/start`, 26 MB with Python, NumPy, MuJoCo and the engine, all compiled. That is not in this repository, and the page above does not have it yet. More Python can live beside the engine, a home for example: [docs/browser.md](docs/browser.md).

The call was tested in Chromium and in WebKit, the engine of Safari, both without a window on Linux. That WebKit has no WebGPU, so the test covers JavaScript, workers and WebAssembly, and says nothing about pictures drawn with WebGPU in Safari.

## Measured

By `python tests/test_engine.py`, on a laptop with an Intel Core i3-8130U (2 cores, 2018) that had other work to do at the same time. The two characters are of different makers and have different skeletons; both are 1.66 m tall. Alex's weight is that of the body since 1 January 2027, whose legs are fuller; it was 44.7 kg before. The other figures for Alex were measured before that change.

| | Alex | Sam |
| --- | --- | --- |
| Weight, from the volume of the closed skin at 985 kg/m³ | 50.3 kg | 52.4 kg |
| Stands for 20 s: feet move | 0.0 mm | 0.0 mm |
| The same by its own strength in the physics, held by a hand that does not pull: feet, head | 0.9 mm, 3 mm | 1.3 mm, 8 mm |
| Pushed at the chest for 0.15 s from 8 directions, held: 150 N, 300 N, 450 N. The others fell | 8, 5, 0 of 8 | 8, 8, 2 of 8 |
| Pushed 320 times (100 to 330 N) beside ten things in a flat, mostly towards them: falls, before the furniture counted → now | 48 → 20 | 29 → 16 |
| 40 pushes (100 to 350 N) towards a box, up to 45 cm away: falls; the others stand after at most | 4; 3.1 s | 2; 2.8 s |
| 160 pushes among the furniture of a flat (100 to 330 N), by the engine alone: falls; the others stand after at most | 8; 6.7 s | 8; 6.2 s |
| Thrown over to 4 sides (700 N), stands again after | 8.3 to 8.9 s | 8.0 to 10.4 s |
| Lies there before it gets up, at 12, 30 and 60 steps a second, alone or among 24 boxes | 2.1 to 4.5 s | 3.3 to 4.1 s |
| Thrown over by 800 N on free floor, against a sideboard, over a sofa, over a table: lies there for at most | 3.6, 3.8, 3.7, 3.1 s | 3.4, 3.6, 3.8, 3.2 s |
| Pushed along a wall, into a corner, and from 3 m away towards a wall 10 cm thick (300 to 1500 N): the skin gets behind its face at most, until it gets up | 3.9, 3.2, 1.5 cm | 2.7, 2.5, 1.6 cm |
| and while it gets up beside that wall | 0.0, 2.4, 0.0 cm | 1.0, 6.9, 3.8 cm |
| Thrown over a bench and lying on it: in the first quarter of a second of getting up, deeper in the bench than it lay | 0.1 cm | 0.9 cm |
| Thrown over a sofa or a table: hips above the floor when it begins to get up | 14, 13 cm | 12, 11 cm |
| Lowest point of the skin under the floor: pushed, landing, getting up | 1.6, 3.8, 3.6 cm | 1.8, 3.0, 2.1 cm |
| Thrown over 8 times by chance, while it gets up: legs in each other, arms in the trunk or a leg, skin under the floor, at most | 1.4, 3.8, 3.4 cm | 0.5, 2.9, 2.9 cm |
| and the lowest point of its skin above the floor, in any moment, at most | 0.2 cm | 0.4 cm |
| Movements into each other: soles from the floor | 0.3 mm under to 2.7 mm above | 0.9 mm under to 1.9 mm above |
| and a landing foot slides at up to | 18 cm/s | 10 cm/s |
| Any of 21 pairs of them, looking into 12 directions: no joint gets more than | 3.6 g | 3.7 g |
| Somebody to look at, straight to the side, while a hand is at the mouth: the mouth moves by; before and after, the head turns by | 0.0 mm; 60, 60° | 0.0 mm; 60, 60° |
| Somebody to look at appears on the other side: the head turns by 105° at up to (244° a second before); nearly there after | 131° a second; 1.1 s | 131° a second; 1.1 s |
| Walks close by a box: the hanging hand goes into its edge | 4 cm | 9 cm |
| One step of 1/60 s (16.7 ms) on one processor: standing, blending, physics at work | 1.4, 3.1, 5.6 ms | 1.5, 3.1, 5.8 ms |
| A moment of 1/30 s while walking (5.8 ms before the walk was worked out in plain numbers) | 2.7 ms | 2.7 ms |

**The longest steps of a fall**, in ms on the same laptop, not too hot (3400 MHz): the version before (`54eaff3`) → this one, in turns, the quicker of two runs. A picture has 83 ms at 12 steps a second and 33 ms at 30.

| before → now | Alex, 12 a second | Sam, 12 | Alex, 30 | Sam, 30 |
| --- | --- | --- | --- | --- |
| From the push until it is down | 34 → 33 | 48 → 35 | 17 → 16 | 18 → 16 |
| Down, while the body comes to rest | 14 → 12 | 19 → 14 | 6 → 6 | 7 → 7 |
| Down, while it thinks about the way up | 26 → 18 | 22 → 18 | 18 → 12 | 15 → 11 |

**Ways up that go wrong.** The same pushes and poses for both versions, `54eaff3` with the suits it had → this one: 300 falls on free floor (one of Alex's was held this time), 60 pushes of 800 N against the furniture of a flat, of which 55 and 53 ended on the floor, and 13 and 12 ways from poses close to furniture that were kept for such comparisons. How deep, in cm, an arm gets into trunk or legs, a leg into the other one or the trunk, and anything into furniture or floor; what was in there already as it lay counts less and less during the first 1.5 s.

| | Alex | Sam |
| --- | --- | --- |
| Ways with something deeper than 10 cm: free floor | 7 → 1 of 300 | 2 → 6 of 300 |
| pushed against furniture | 7 → 7 of 55 | 10 → 9 of 53 |
| kept poses close to furniture | 3 → 2 of 13 | 1 → 0 of 12 |
| Deeper than 5 cm: free floor, pushed, kept poses | 11 → 2, 21 → 16, 3 → 2 | 6 → 15, 27 → 23, 4 → 2 |
| An arm in the body, as a rule: free, pushed, kept poses | 1.8 → 2.9, 3.2 → 1.6, 2.3 → 2.6 cm | 2.5 → 2.5, 2.6 → 2.6, 1.0 → 1.4 cm |
| Anything in furniture, as a rule: pushed, kept poses | 2.9 → 2.3, 1.7 → 1.0 cm | 4.5 → 3.5, 1.5 → 1.9 cm |
| The deepest on free floor: an arm in the body, a leg, anything in the floor | 24 → 17, 16 → 5, 3.2 → 3.8 cm | 21 → 33, 5 → 25, 6.1 → 8.8 cm |
| The deepest among furniture: an arm in the body, anything in furniture | 23 → 15, 16 → 22 cm | 20 → 25, 23 → 23 cm |
| The fastest that any joint moves: free floor, among furniture | 8.1 → 3.5, 10.8 → 5.5 m/s | 3.2 → 9.3, 5.7 → 9.7 m/s |
| Lies there for at most: free floor | 4.4 → 4.9 s | 4.4 → 4.9 s |

Among furniture 60 are too few to tell how long somebody lies there at most. Of 300 such pushes for each, 269 and 262 ended on the floor. Nobody stayed there for longer than 4.7 s; before, about one in a hundred did, for up to 6 s. Something was deeper than 10 cm in 13 % of the ways up, as before. That was before the furniture counted for the balance; with it, the first 100 of these pushes for each gave 27 such ways of 177, against 23 of 182, and 4.6 s on the floor at most.

The newtons are for somebody of 60 kg; these two get less, by their weight. With holes cut into Sam's skin the weight comes out as 49.7 kg, and `engine.closed` is false.

`python tests/test_engine.py` takes about ten minutes on that laptop, and half an hour if it is busy; with a word behind it, such as `falls`, only that part runs.

Five more bodies are made out of Sam: 1.45 m, 1.95 m, 1.70 m and heavy, one with the names of another program and seven more bones in between, and one without collar bones, toes, fingers and eyes. All of them held a push of 200 N with one step, were thrown over by 700 N and got up again; lowest point 2.9 cm under the floor.

## Still open

- Harder pushes throw it over more often than they would a sporty person, and it never takes a run. Against furniture it only pushes itself off, without a hand that is seen to reach for it, and it never holds on to anything.
- Pushed while a movement has it sitting or lying, it tries to stand, and usually falls.
- The physics lets an upper arm go through the upper chest. If it comes to rest like that, or with an arm across the throat, it begins to get up from there.
- In a narrow place between furniture there is not always room for hands and knees. Then a hand or a foot can still reach up to 23 cm into it on the way up, and arms or legs go up to 25 cm into the body (the table above). Beside a bare wall and in its corners it was 2 to 3 cm as a rule in 49 falls, and 13 cm in one of them.
- On free floor six ways up of 300 still go wrong for Sam and one for Alex: mostly an arm that finds no way out from where it lies, round the neck or under the chest, and goes through, up to 33 cm deep; once it is a leg, 25 cm deep in the other one. In some of them an arm jerks free at up to 9 m/s.
- In a bow, and in some moments of getting up, the suit is folded over in Alex's armpits, and one sees the back of the fabric there, a few millimetres wide. The hems of Sam's suit at the neck and the sleeves follow the squares of the model and have small steps in them.
- Whoever lies on a bed or a bench gets up from it straight to the floor, over the edge; nobody sits up on it first.
- In a deep squat the thighs press up to 10 cm into the belly; the skin does not give way there. That is the work of [NeuralBody](https://github.com/DragonLord1998/NeuralBody).
- It stops in front of a box and looks for no way round. Give `walk` the corners; [NeuralHome](https://github.com/DragonLord1998/NeuralHome) finds them for its flat.
- The floor is flat. No stairs, no slopes.
- On the page the hair goes along with the head as if it were stiff, throws no shadow and passes through the shoulders.

## The Neural series

Seven repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does | Demo |
| --- | --- | --- |
| **NeuralCharacterEngine** (you are here) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch | [open](https://dragonlord1998.github.io/NeuralCharacterEngine/) |
| [NeuralBody](https://github.com/DragonLord1998/NeuralBody) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin | [open](https://dragonlord1998.github.io/NeuralBody/) |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness | [open](https://dragonlord1998.github.io/NeuralShaders/) |
| [NeuralMotion](https://github.com/DragonLord1998/NeuralMotion) | Turns text into animations that are cleaned, looped and ready to blend | [open](https://dragonlord1998.github.io/NeuralMotion/) |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic | [open](https://dragonlord1998.github.io/NeuralCloth/) |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything | [open](https://dragonlord1998.github.io/NeuralHome/) |
| [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) | Puts all parts together in one app | [open](https://dragonlord1998.github.io/NeuralStudio/) |

## Characters

**Alex**, `examples/alex.glb`, is by [DragonLord1998](https://github.com/DragonLord1998), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): use it for anything, but name the author. The head is a changed version of the head of [GNM](https://github.com/google/GNM) by Google (Apache License 2.0), and the skin picture was made with the help of an image generator. Since 1 January 2027 Alex has fuller legs, after tailored pictures of this figure: 50 cm around the thigh and 37 cm around the calf; before it was 42 and 30. NeuralBody's `train/legs.py` shapes both files, `examples/alex.glb` and `creator/data/`.

**Sam**, `examples/sam.glb`, is an average adult, free for any use (CC0). `examples/make_sam.py` makes it from the body data of [MakeHuman](https://github.com/makehumancommunity/makehuman), which is CC0 too.

Both are adults in a short suit that is part of the model. The details are in [examples/CREDITS.md](examples/CREDITS.md). No other character data belongs in this repo.

**There is no skin under the suit in either file.** Where somebody wears clothes over it, a shader may draw skin in place of the suit. Two zones always stay covered: the bust up to the line of an ordinary neckline, and hips, seat and lap. The files say how far every point lies from them ([docs/formats.md](docs/formats.md)). A hole in the suit would show the inside of the model, and that is what [tests/openings.py](tests/openings.py) looks for. It takes pictures from all round with pixels of 1.2 mm and counts every place where 3 x 3 of them show nothing but the back of the suit, or of the skin of trunk, upper arms and thighs. The hems at neck, sleeves and legs count as well: they are open on purpose, and there the limb has to fill them. In eleven poses that pull at the suit, among them a deep squat, a long step and legs 50 degrees apart, 48 pictures of each show no such place, for Alex and for Sam. As a cross-check a hole of 10 cm was cut into Alex's belly: 22 of 48 pictures show it. The tests do the same with 12 pictures of each pose, with a stretch, a bow and a way up from the floor, and every new suit has to go through them.

The six movements in `examples/moves` are made of rules by `nce/moves.py` and are free for any use as well (CC0).

## Built on

[MuJoCo](https://github.com/google-deepmind/mujoco) by Google DeepMind does the physics (Apache License 2.0), with [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD licences). They are installed by `pip`; nothing of theirs is copied into this repo. In a browser, `node tools/freeze.mjs` fetches the MuJoCo that DeepMind builds for it, [Pyodide](https://pyodide.org) (Mozilla Public License 2.0), which is CPython for the browser, and the NumPy built for that; [js/start/README.md](js/start/README.md) names the versions, the sources and all licences.

## Licence

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
