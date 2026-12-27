# The engine in a web page

The engine runs in a browser as it is: Python by [Pyodide](https://pyodide.org), and MuJoCo by the WebAssembly build of Google DeepMind ([`@mujoco/mujoco`](https://www.npmjs.com/package/@mujoco/mujoco)). Nothing is translated, so there is one engine and not two.

| Part | What it is |
| --- | --- |
| `js/physics.js` | `bridge(mujoco, memory)`: carries numbers between the memory of Python and that of MuJoCo |
| `js/python/mujoco` | what the engine needs of MuJoCo's Python package, on top of that bridge |
| `js/python/scipy` | the few functions of SciPy that the engine needs. The real one would be 14 MB more. Whatever else a module asks for can be imported, but not used |
| `js/limbs.js`, `js/sums.js` | the two pieces that take most of the time in Python, by the same steps in JavaScript: from one movement into another, and how the joints pull |
| `nce/browser.py` | `install()` puts them in the place of the Python they stand for |

[`browser.json`](../browser.json) names every file that Python needs, so that a page finds them without a build.

```js
import { bridge } from './js/physics.js';
// pyodide: from loadPyodide(), with numpy, and the files of browser.json in a folder of sys.path
pyodide.globals.set('BRIDGE', bridge(await loadMujoco(), () => pyodide._module.HEAPU8.buffer));
pyodide.runPython(`
import mujoco
mujoco.BRIDGE = BRIDGE
from nce import browser
browser.install()`);
```

After that it is the engine of [engine.md](engine.md), with two things to think of: `Engine(character, effort_every=4)` saves time on a slow device, and a character should bring its [prepared file](engine.md#ready-beforehand) along.

## Is it the same?

`node tests/browser.mjs` lets Sam stand, wave, squat, walk, be pushed, fall and get up, once natively and once in WebAssembly, and compares hips, head and left hand. On the laptop of the README:

| | |
| --- | --- |
| standing, two movements, walking | at most 0.03 mm apart |
| pushed, thrown over, on the floor and up again | at most 0.23 mm apart, 1.0 mm on the way up, and the same states |
| from one movement into another: JavaScript instead of Python in WebAssembly | 9.7 times as quick, at most 6·10⁻¹⁵ apart |
| how the joints pull | 2.0 times as quick, at most 7·10⁻¹⁰ Nm apart |
| 21.5 s of life at 60 steps a second | 14.7 s of processor time |
