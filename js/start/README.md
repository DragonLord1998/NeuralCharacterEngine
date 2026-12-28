# What the engine needs to start in a page

`node tools/freeze.mjs` puts eight files here, so that a page has Python in seconds ([docs/browser.md](../../docs/browser.md)). They are the work of others, only prepared, and not part of this repository. `engine.zip` is this repository's own Python, compiled. `sums.json` holds the SHA-256 of each file and what it was made from.

| File | What it is | Licence |
| --- | --- | --- |
| `pyodide.mjs`, `pyodide.asm.mjs`, `pyodide.asm.wasm` | Pyodide 314.0.8, unchanged: CPython 3.14.2 for the browser. Sources of exactly this version: https://github.com/pyodide/pyodide/tree/314.0.8 | Mozilla Public License 2.0 ([pyodide](licences/pyodide.txt), [its parts](licences/pyodide-parts.txt), [musl](licences/musl.txt)), Python Software Foundation License ([cpython](licences/cpython.txt), [its parts](licences/cpython-parts.rst)) |
| `python_stdlib.zip` | the library of that Python, compiled, without what is in `start.bin.gz` and what no page needs, such as mail, windows and consoles | as CPython |
| `start.bin.gz` | the memory of that Python just after its start | as Pyodide and CPython |
| `numpy.zip` | NumPy 2.4.6 as built for Pyodide, its Python files compiled, without tests and headers | BSD 3-Clause, and those of its parts ([numpy](licences/numpy.txt)) |
| `mujoco.js`, `mujoco.wasm` | MuJoCo 4.2.0 for the browser by Google DeepMind, unchanged ([`@mujoco/mujoco`](https://www.npmjs.com/package/@mujoco/mujoco)) | Apache License 2.0 ([mujoco](licences/mujoco.txt), [its parts](licences/mujoco-parts.txt)) |

The licences of the parts of CPython, of musl and of NumPy are put here by the same command, from the files of exactly these versions.
