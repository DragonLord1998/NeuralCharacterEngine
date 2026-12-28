# Character creator

A page that shapes, poses and softens Alex: <https://dragonlord1998.github.io/NeuralCharacterEngine/creator/>. It needs a browser with WebGPU and nothing else. From a copy of this folder: `python -m http.server` in it, then open the address it names.

- **Shape:** 46 sliders for body and face, and sizes in cm to type in: height, bust, waist, hips, thigh. The tape lies round the suit. Beside the suit any point can be pulled by hand.
- **Pose:** pull a hand, a foot, the head or the hips; the rest follows, and the feet stay planted.
- **Softness:** paint where the body is soft, set how soft and how heavy, and let Alex hop.
- Skin, eyes and hair have sliders of their own. Undo, Save and Open keep a figure as a file, Export OBJ takes the surface to other programs.

## On an iPhone and an iPad

Both have a layout of their own, in `touch.js` and `touch.css`; it takes iOS or iPadOS 26.

- **iPhone:** a tape measure under the thumb, for one part at a time. Pull it to the side, or tap the number to type one. The panel folds away at its handle.
- **iPad:** all sliders of a region at once, beside the figure, or below it when the iPad stands upright.
- One finger turns the figure, two zoom and move the picture. In Shape a finger that rests on the skin for a moment takes hold of it; a swipe only turns.
- Save and Export open the share sheet, where the device offers it for these files.

`?ui=touch` and `?ui=desk` show a layout on another device. Tested with touches in Chromium at the sizes of both, turned both ways; the controls also in WebKit, but without the figure, because that WebKit has no WebGPU. It runs on a real iPhone; a real iPad has not been tried yet.

## What it holds

Alex always wears the suit. It is part of the model: there is no skin under it in `data/alex.bin`, and the skin pictures are one plain colour wherever the suit covers them. The pointer moves nothing under the suit; its sliders do.

The sliders end where the suit still lies without a fold, and where the body stays that of a grown-up.

What is not here yet: a figure from this page cannot be taken into NeuralStudio, and muscles do not rise under the skin.

`data/` was made from `examples/alex.glb`, under the same licence: Alex is by DragonLord1998, CC BY 4.0; the head is a changed version of the head of [GNM](https://github.com/google/GNM) by Google, Apache License 2.0. The font is Hanken Grotesk, SIL Open Font License, see `fonts/OFL.txt`.
