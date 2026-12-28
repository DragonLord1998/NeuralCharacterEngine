// Does the engine move a character in the WebAssembly of a browser as it does natively? What stands in for the Python packages of MuJoCo and
// SciPy there (js/python), and what is worked out in JavaScript (js), is compared with the originals.
//
//   npm install --no-save pyodide@314.0.8 @mujoco/mujoco@4.2.0
//   node tests/browser.mjs [the folder they are in]
//
//   PYTHON  how the Python with numpy, scipy and mujoco is called (default: python3)
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { bridge } from '../js/physics.js';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..'),
  modules = path.resolve(process.argv[2] || path.join(root, 'node_modules')),
  character = path.join(root, 'examples/sam.glb'),
  trial = path.join(root, 'tests/trial.py'),
  load = (f) => import(pathToFileURL(path.join(modules, f)).href);
let bad = 0;
const say = (ok, text) => {
  if (!ok) bad++;
  console.log(`${ok ? 'ok ' : 'NOT'} ${text}`);
};

// ---- the same as in a page: everything that browser.json names, and the bridge between the two memories ----
const { loadPyodide } = await load('pyodide/pyodide.mjs'),
  mujoco = await (await load('@mujoco/mujoco/mujoco.js')).default({ wasmBinary: readFileSync(path.join(modules, '@mujoco/mujoco/mujoco.wasm')) }),
  p = await loadPyodide({ indexURL: path.join(modules, 'pyodide/') });
await p.loadPackage('numpy', { messageCallback() {} });
const put = (to, from) => {
  p.FS.mkdirTree(path.posix.dirname(to));
  p.FS.writeFile(to, readFileSync(path.join(root, from)));
};
for (const [name, { at, files }] of Object.entries(JSON.parse(readFileSync(path.join(root, 'browser.json'))).python))
  for (const f of files) put(`/engine/${name}/${f}`, `${at}/${f}`);
put('/engine/trial.py', 'tests/trial.py');
put('/c.glb', 'examples/sam.glb');
put('/c.prepared.json', 'examples/sam.prepared.json');
p.globals.set(
  'BRIDGE',
  bridge(mujoco, () => p._module.HEAPU8.buffer),
);
p.runPython(`
import sys, json
sys.path.insert(0, "/engine")
import mujoco
mujoco.BRIDGE = BRIDGE
from nce import browser
browser.install()
import nce, trial`);
say(p.runPython(`nce.load("/c.glb").known is not None`), 'what was prepared for the character fits here too');

for (const [name, [far, most, python, js]] of Object.entries(JSON.parse(p.runPython(`json.dumps(trial.twins("/c.glb"))`)))) {
  const times = js ? `, ${(python / js).toFixed(1)} times as quick` : '';
  say(far <= most, `${name.padEnd(30)} at most ${far.toExponential(1)} beside the same in Python${times}`);
}

const began = process.cpuUsage().user,
  page = JSON.parse(p.runPython(`json.dumps(trial.trial("/c.glb"))`)),
  spent = (process.cpuUsage().user - began) / 1e6,
  native = JSON.parse(execFileSync(process.env.PYTHON || 'python3', [trial, character], { maxBuffer: 1e8 }));
// Off balance the smallest rounding grows, as in the real world: there the way has to be alike, and the end the same.
const most = { 'a push': 0.005, 'after it': 0.03, 'a fall': 0.1, 'on the floor and up': Infinity, 'against a box': 0.03, 'and away from it': 0.15 };
for (const [name, [rows, state]] of Object.entries(native)) {
  const far = Math.max(...rows.flatMap((r, i) => r.map((v, k) => Math.abs(v - page[name][0][i][k])))),
    there = page[name][1];
  say(
    far <= (most[name] ?? 1e-4) && there === state,
    `${name.padEnd(30)} at most ${(far * 1000).toFixed(3)} mm beside the native engine, ${state}${there === state ? '' : `, but ${there} here`}`,
  );
}
console.log(`    26.5 s of this life took ${spent.toFixed(1)} s in WebAssembly`);
process.exit(bad ? 1 : 0);
