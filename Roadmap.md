# Roadmap of NeuralCharacterEngine

**Status on 28 December 2026:** works, online. A fuller Alex is tested and comes next.

This list is brought up to date whenever something of it goes online. "Done" means: tested and online.

## Done

- [x] Loads any rigged character with two arms and two legs and finds its bones by name and place
- [x] Balance, pushes, steps, falls and getting up, without a recorded movement or a trained network
- [x] Movements that flow into each other, walking, being led by the hand, gaze
- [x] Walls and furniture count: nobody goes through them, and nobody lies between them for longer than five seconds
- [x] The same engine in a web page, in WebAssembly, with a test that compares both
- [x] Two example characters, Alex and Sam, in smooth suits

## In progress

- [ ] Alex with a fuller shape; both characters say how far the suit lies from what always stays covered, so that skin can be drawn under a dress (built and tested, waits for the other parts)
- [ ] One call that starts the engine in a page, in a worker of its own (built)
- [ ] Movements at another speed or again and again (built)
- [ ] Nobody keeps on stepping between furniture (built)
- [ ] Sliding away from a wall, and ankles that give way more naturally

## Next

- [ ] Fewer ways up that go wrong in narrow places

What is known not to work well yet stands in the [README](README.md).
