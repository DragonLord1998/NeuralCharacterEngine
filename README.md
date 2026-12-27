# NeuralCharacterEngine

Brings any rigged character to life: balance, pushes, falls, getting up, blending, gaze and touch.

**Status: just started.** There is no code to run here yet. The list below is what is being built.

## What it will do

- [ ] Load a rigged character (glTF) and find its hips, spine, head, arms and legs by itself
- [ ] Give it a physical body: weight from its own shape, joints as strong as a person's, feet on a floor
- [ ] Keep balance when pushed or pulled, step to catch itself, fall softly and get up again
- [ ] Blend between movements without jumps, look at things, react to touch
- [ ] Later: a small network that learns to balance

## The Neural series

Six repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does |
| --- | --- |
| **NeuralCharacterEngine** (you are here) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch |
| [NeuralBody](https://github.com/DragonLord1998/NeuralBody) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness |
| [NeuralMotion](https://github.com/DragonLord1998/NeuralMotion) | Turns text into animations that are cleaned, looped and ready to blend |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything |

## Characters

The examples will use a free character that anyone may use and change. No other character data belongs in this repo.

## Will build on

[MuJoCo](https://github.com/google-deepmind/mujoco) for the physics.

## Licence

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
