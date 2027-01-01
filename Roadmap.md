# Roadmap of NeuralCharacterEngine

**Status on 29 December 2026:** works, online: balance, steps, falls and getting up for any character with arms and legs, on a computer and in a page, and a character creator for Alex with its own layouts for iPhone and iPad. The ankles are being worked on.

This list is brought up to date whenever something of it goes online. "Done" means: tested, and online with the change that moved it there.

## Done

- [x] Loads any rigged character with two arms and two legs and finds its bones by name and place
- [x] Balance, pushes, steps, falls and getting up, without a recorded movement or a trained network
- [x] Movements that flow into each other, walking, being led by the hand, gaze
- [x] Arms swing loosely in the walk: 23 degrees back and 14 ahead on Alex, the elbow bends from 17 to 45 degrees on the way ahead, and beside a full chest the arm goes out as far as this body needs. It touches the body by 5 mm at most
- [x] Walls and furniture count: nobody goes through them, and nobody lies between them for longer than five seconds
- [x] The same engine in a web page, in WebAssembly, with a test that compares both
- [x] Two example characters, Alex and Sam, in smooth suits
- [x] Alex has fuller legs: thigh 50 cm around instead of 42, calf 37 instead of 30. In the creator they belong to the body itself, and every slider stands where it stood
- [x] Alex's breasts hang 6 cm lower, in the shape that the slow simulation of NeuralBody left them in; in the creator the slider for their size carries it, so small ones hang less
- [x] Alex with a fuller shape; both characters say how far the suit lies from what always stays covered, so that skin can be drawn under a dress
- [x] Movements at another speed or again and again, and hold taken of somebody with a mouse or a finger
- [x] One call that starts the engine in a page, in a worker of its own, from a copy of this folder on a server of your own
- [x] Nobody keeps on stepping between furniture
- [x] Whoever gets up beside a wall moves away from it on the way, instead of reaching into it
- [x] A character creator in the browser, in `creator/`: shape, pose, softness, skin, eyes and hair of Alex in the suit
- [x] The creator has a layout of its own for iPhone and one for iPad: a tape measure or a panel, two fingers to zoom, hold and pull
- [x] The address of this repo opens the character creator
- [x] In the creator Alex is drawn by NeuralShaders, as everywhere else: 4K skin, hair strand by strand, brows, eyes. A change to Alex there comes here by itself
- [x] A picture that stands for the character creator on other pages (`creator/cover.webp`)

## In progress

- [ ] Ankles that bend no farther than real ones
- [ ] The same call from the page of this repository, without a copy: what it loads is made and checked, but not online yet

## Next

- [ ] Creator: tried on a real iPad (it runs on a real iPhone)
- [ ] Creator: muscles that rise under the skin, and figures that NeuralStudio can open
- [ ] A push while walking ends in steps more often, and less often on the floor
- [ ] Fewer ways up that go wrong in narrow places

What is known not to work well yet stands in the [README](README.md).
