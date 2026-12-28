# The engine in a web page

The engine runs in a browser as it is: Python by [Pyodide](https://pyodide.org), and MuJoCo by the WebAssembly build of Google DeepMind. Nothing is translated, so there is one engine and not two. It has a worker of its own, so the picture never waits for it.

```js
import { startEngine } from './NeuralCharacterEngine/js/engine.js';

const engine = await startEngine({
  character: 'alex.glb',
  onmoment: ({ time, state, events, bones }) => {
    // 30 times a second. bones: a Float32Array of bones x 12 numbers, row by row; they move the points of the file
  },
});
engine.say({ walk: [0, 2] });
engine.say({ push: { bone: 'chest', force: [0, 0, 300] } });
```

This is a copy of this folder on a server of your own, also a local one without a connection. Run `node tools/freeze.mjs` in it once (Node.js 20 or later), which makes `js/start`; without it `startEngine` says so. The page and the copy may have different addresses, if the server of the copy lets other pages read its files (CORS).

## In two steps

A page often has something to show before anybody moves. `createEngine` fetches the files with low priority and computes nothing; `begin` does the rest.

```js
const engine = createEngine({ onmoment, onprogress: ({ stage, share }) => {} });
// ... the page puts its picture together ...
await engine.begin({ character: 'alex.glb' }); // there when the first moment with all bones is there
```

| | |
| --- | --- |
| `begin({ character, prepared, files, options })` | somebody is there. Also for the next one, in the same Python: a second or two instead of the whole start |
| `say(orders)` | the orders of [engine.md](engine.md#what-one-can-ask-for). An object holds the arguments by their names, `true` stands for none: `{ let_go: true }` |
| `give(name, file)` | a movement that comes later: after `give('dance', 'dance.motion.json')` it is `say({ play: 'dance' })`. Those that are known at the beginning go into `files` of `begin` |
| `pose(dt)` | for a picture: `{ time, bones }`, blended between two moments and 1.3 moments behind the newest, so that 30 of them a second look smooth. `dt`: seconds since the last picture |
| `rest(on)` | while nobody looks. Afterwards nothing is caught up |
| `still()`, `end()` | this world is over, and nothing of it arrives any more; for good |
| `timing`, `files` | milliseconds that `files`, `python`, `physics` and `character` took, and `cost`, of a moment in the middle of the last 60; the addresses of everything that was loaded |

A file is an address, a `Blob` or its bytes. What `python -m nce prepare` has made of a character ([engine.md](engine.md#ready-beforehand)) is looked for beside it, `alex.prepared.json` beside `alex.glb`; `prepared` says where else it is.

What the page is told, each as a function given to `createEngine` or set later:

| | |
| --- | --- |
| `onmoment` | `time`, `state`, `events`, `breath`, `place`, `effort` as in [engine.md](engine.md#what-it-gives), and `bones` |
| `onprogress` | `{ stage, share }`. Stages: `files`, `python`, `physics`, `character`. `share`, 0 to 1, comes with `files` |
| `onstopped` | the world broke and stands still. `begin` starts another one |
| `onwrong` | an order that nobody could follow. All goes on |

A failed `begin` throws. The error has one plain sentence as its `message`, everything Python said in `whole`, and a `kind`: `refused`, if this character or file cannot be used or could not be loaded; the next `begin` works without loading the page again, and fetches again what was missing.

If a device cannot keep up with 30 moments a second, the world goes slower and does not jump.

[`js/bones.js`](../js/bones.js) also has `standing(bones, [x, z, angle])`: somebody in the middle of a room, moved to a place in it.

## A world of your own

A character is seldom alone. Whatever else shall live in the same Python comes as more files, and one module of them takes the place of [`nce/live.py`](../nce/live.py):

```js
const engine = createEngine({
  packages: ['../NeuralHome/browser.json'], // the "python" part of each says which files belong to it
  python: [['my/world.py', bytes]], // and single ones, or a promise of them
  world: 'my.world',
  onnews: (head, numbers) => {},
});
await engine.begin({ character: 'alex.glb', files: { plan: 'flat.json' }, options: { evening: true } });
```

The module has five functions: `begin(files, options)` with the bytes of all files by their names, `give(name, data)`, `say(orders)`, `step(seconds)`, and `news()`, which returns a list of `(head, bytes or None)`. A head with `"t": "moment"` goes to `onmoment`, all others go to `onnews` in their order, with the bytes as a `Float32Array`. `browser.json` has the form of [the one here](../browser.json): `{"python": {"my": {"at": "folder", "files": ["__init__.py", "world.py"]}}}`. NumPy, MuJoCo and a small part of SciPy are there.

## What lies in js/start

Python out of the box takes about ten seconds to start here, as it compiles hundreds of files. So `js/start` holds the memory of a Python that has just started, with NumPy, MuJoCo and the engine, all compiled: 26 MB, which a browser keeps. On the laptop of the README Alex is there 4 s after the call, and Sam in the same Python 0.7 s after `begin` (WebKit, files from a local server). Its [README](../js/start/README.md) names the makers and licences, and `sums.json` the SHA-256 of each file.

These files are not in the repository. `node tools/freeze.mjs` makes them. On one computer they come out the same every time; on another one the frozen memory has the same content in another order. [The workflow](../.github/workflows/page.yml) does it as well and checks them; it will put them online with the page of this repository, which still comes straight from the folder and does not have them yet. `node tests/start.mjs` then checks the sums, looks through the unpacked memory and code for anything of the computer they were made on, and lets Alex walk, fall and get up in it.

They come from the same place as the engine, so nobody else hears of a visit. Another place is `runtime: 'https://...'`; the files there have to have the sums that the `sums.json` beside them names.

On a local address the engine's Python is taken as it lies in the folder, so that a change is there at once; that costs two seconds of compiling. `sources: false` takes the compiled one there too, and `sources: true` the other way round.

## How it is put together

| Part | What it is |
| --- | --- |
| `js/engine.js`, `js/worker.js`, `js/start.js` | `createEngine`; the worker; Python, MuJoCo and the engine started together |
| `js/bones.js` | bones between two moments |
| `js/physics.js` | `bridge(mujoco, memory)`: carries numbers between the memory of Python and that of MuJoCo |
| `js/python/mujoco` | what the engine needs of MuJoCo's Python package, on top of that bridge |
| `js/python/scipy` | the few functions of SciPy that the engine needs. The real one would be 14 MB more. Whatever else a module asks for can be imported, but not used |
| `js/limbs.js`, `js/sums.js` | the two pieces that take most of the time in Python, by the same steps in JavaScript: from one movement into another, and how the joints pull |
| `nce/browser.py`, `nce/live.py` | puts them in the place of the Python they stand for; what a page can ask one character for |

## Is it the same?

`node tests/browser.mjs` lets Sam stand, wave, squat, walk, be pushed, fall and get up, once natively and once in WebAssembly, and compares hips, head and left hand. On the laptop of the README:

| | |
| --- | --- |
| standing, two movements, walking, standing again | at most 0.09 mm apart |
| pushed, thrown over, on the floor and up again, pushed against a box | at most 0.38 mm apart, and the same states |
| from one movement into another: JavaScript instead of Python in WebAssembly | 9.0 times as quick, at most 6·10⁻¹⁵ apart |
| how the joints pull | 2.0 times as quick, at most 5·10⁻¹⁰ Nm apart |
| 26.5 s of life at 60 steps a second | 10.8 s of processor time |
