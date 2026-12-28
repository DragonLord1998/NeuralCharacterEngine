// Python, MuJoCo and the engine, started together: in a worker of a page (worker.js) or in Node (tests/start.mjs, tools/freeze.mjs).
//
// Two steps: `gather` fetches the files, which costs a device little; `startPython` computes with them.
import { load } from './load.js';

const HERE = new URL('./start/', import.meta.url).href,
  OWN = new URL('../browser.json', import.meta.url).href;
export const MAKE = 'node tools/freeze.mjs'; // makes js/start
const RUNS = ['pyodide.mjs', 'pyodide.asm.mjs', 'mujoco.js', 'pyodide.asm.wasm', 'mujoco.wasm']; // these are used by their address

const json = (bytes) => JSON.parse(new TextDecoder().decode(bytes));
// what a person wants to read: the repository and the file
const short = (url) => {
  const { pathname } = new URL(url),
    [, repo] = pathname.match(/\/(Neural[A-Za-z]+)\//) || [];
  return decodeURIComponent(repo ? pathname.slice(pathname.indexOf(`/${repo}/`) + 1) : pathname.replace(/^\//, ''));
};
// A browser may keep a file for some minutes without asking, and files of yesterday and of today do not fit together. So it asks for each one
// whether it is still the same, and gets it only if not. What is used by its address afterwards comes from what it has kept then.
const FRESH = { cache: 'no-cache', priority: 'low' };
export class Missing extends Error {}

// part(n): n more bytes are there
async function fetched(url, how) {
  try {
    return await load(url, how);
  } catch ({ status }) {
    if (!status) throw new Missing(`${short(url)} could not be loaded: there is no connection`);
    throw Object.assign(new Missing(`${short(url)} ${status === 404 ? 'is not there' : `could not be loaded (${status})`}`), { status });
  }
}
async function unpacked(bytes) {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes; // a server that knows better has unpacked it for the way
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}
async function sum(bytes) {
  const hash = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, '0')).join('');
}

// Everything that is needed, fetched with low priority. What could not be had is asked for once more when somebody waits for it again.
//
// packages: addresses of browser.json files of other repositories, whose Python belongs to the world
// python: more files of it, [[path, bytes], ...], or a promise of them
// runtime: where Python, NumPy and MuJoCo lie, if not beside this file; then every file has to have the sum that the list there says
// sources: true takes the engine's Python as it lies in the repository, not the compiled one of js/start
// told(share): how much of it is there, 0 to 1
export function gather({ packages = [], python = [], runtime = HERE, sources = false, get = fetched, told = () => {} } = {}) {
  const base = new URL('.', new URL(runtime, HERE)).href,
    own = base === HERE,
    kept = {},
    sizes = {},
    had = {};
  const share = () => {
    const all = Object.values(sizes).reduce((a, b) => a + b, 0);
    if (all) told(Math.min(1, Object.values(had).reduce((a, b) => a + b, 0) / all));
  };
  const once = (name, make) =>
    (kept[name] ||= make().catch((e) => {
      delete kept[name];
      had[name] = 0;
      throw e;
    }));
  const list = () =>
    once('sums.json', async () => {
      try {
        const got = json(await get(`${base}sums.json`, FRESH));
        for (const [name, { bytes }] of Object.entries(got.files)) if (sources ? name !== 'engine.zip' : true) sizes[name] = bytes;
        return got;
      } catch (e) {
        if (own && e.status === 404) throw new Missing(`${short(base)} has not been made yet: run "${MAKE}" once in NeuralCharacterEngine`);
        throw e;
      }
    });
  const file = (name) =>
    once(name, async () => {
      const { files } = await list();
      had[name] = 0;
      const bytes = await get(base + name, { ...FRESH, part: (n) => ((had[name] += n), share()) });
      had[name] = files[name].bytes;
      share();
      if (!own && (await sum(bytes)) !== files[name].sha256) throw new Missing(`${short(base + name)} is not the file that the list beside it names`);
      return bytes;
    });
  const code = async () => {
    const lists = [...(sources ? [OWN] : []), ...packages];
    const theirs = await Promise.all(
      lists.map((url) =>
        once(url, async () => {
          const { python = {} } = json(await get(url, FRESH));
          return Promise.all(
            Object.entries(python).flatMap(([name, { at, files }]) =>
              files.map((f) => {
                const from = new URL(`${at}/${f}`, url).href;
                return once(from, async () => [`${name}/${f}`, await get(from, FRESH)]);
              }),
            ),
          );
        }),
      ),
    );
    return [...theirs.flat(), ...(await python)];
  };
  // code of another address that has been looked at is run as it was then, not asked for once more
  const module = (name) =>
    once(`run ${name}`, async () => {
      const bytes = await file(name);
      if (own) return import(base + name);
      const url = URL.createObjectURL(new Blob([bytes], { type: 'text/javascript' }));
      return import(url).finally(() => URL.revokeObjectURL(url));
    });
  const all = { base, own, sources, list, file, code, module };
  list()
    .then(({ files }) =>
      Promise.allSettled([
        ...Object.keys(files)
          .filter((n) => !(sources && n === 'engine.zip'))
          .map(file),
        code(),
      ]),
    )
    .catch(() => {}); // told when somebody waits for it
  return all;
}

// world: the name of the Python module with begin, give, say, step and news, see docs/browser.md
// told(stage): 'files', 'python', 'physics'. laps: gets the milliseconds of each
// -> { begin(files, options), give(name, bytes or null), say(orders), step(seconds), news() -> [[head, Float32Array or null], ...] }
export async function startPython(files, { world = 'nce.live', told = () => {}, laps = {} } = {}) {
  let since = performance.now();
  const lap = (name) => {
    laps[name] = Math.round(performance.now() - since);
    since = performance.now();
  };
  told('files');
  const { base, own, sources, file, module } = files,
    { lock } = await files.list();
  const [memory, library, numpy, engine, code, ...started] = await Promise.all([
    file('start.bin.gz'),
    file('python_stdlib.zip'),
    file('numpy.zip'),
    sources ? null : file('engine.zip'),
    files.code(),
    ...RUNS.map((n) => (n.endsWith('.wasm') ? file(n) : module(n))),
  ]);
  const [{ loadPyodide }, { default: createPyodideModule }, { default: loadMujoco }, wasm, wasmOfMujoco] = started;
  lap('files');

  told('python');
  // from the own address a browser compiles while it reads, and remembers what it has compiled
  const physics = loadMujoco(own ? {} : { wasmBinary: wasmOfMujoco, locateFile: (name) => name });
  physics.catch(() => {}); // told when it is waited for
  const here = base.startsWith('file:') ? decodeURIComponent(new URL(base).pathname) : base; // in Node Pyodide wants paths
  // Pyodide fetches its .wasm by address. What has been looked at gets one of its own, and the file name behind it is only a note
  const looked = own ? '' : URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' }));
  const p = await loadPyodide({
    indexURL: own ? here : `${looked}#`,
    lockFileContents: JSON.stringify({ info: lock, packages: {} }), // nothing else is ever loaded
    stdLibURL: here === base ? URL.createObjectURL(new Blob([library])) : `${here}python_stdlib.zip`,
    _loadSnapshot: await unpacked(memory),
    createPyodideModule,
  });
  URL.revokeObjectURL(looked);
  for (const zip of [numpy, engine]) if (zip) p.unpackArchive(zip, 'zip', { extractDir: p.runPython('import site; site.getsitepackages()[0]') });
  for (const [path, bytes] of code) {
    const to = `/packages/${path}`;
    p.FS.mkdirTree(to.slice(0, to.lastIndexOf('/')));
    p.FS.writeFile(to, bytes);
  }
  lap('python');

  told('physics');
  const { bridge } = await import('./physics.js'),
    mujoco = await physics;
  p.globals.set(
    'BRIDGE',
    bridge(mujoco, () => p._module.HEAPU8.buffer),
  );
  p.globals.set('WORLD', world);
  const python = p.runPython(`
import importlib, random, sys
random.seed()  # what was frozen is the same for everybody
sys.path.insert(0, "/packages")
import mujoco
mujoco.BRIDGE = BRIDGE
from nce import browser
browser.install()
browser.Door(importlib.import_module(WORLD))`);
  lap('physics');
  return {
    python: p,
    begin: (files, options = {}) => python.begin(files, JSON.stringify(options)),
    give: (name, bytes) => python.give(name, bytes),
    say: (orders) => python.say(JSON.stringify(orders)),
    step: (seconds) => python.step(seconds),
    news() {
      const got = python.news(),
        [heads, data] = got.toJs();
      got.destroy();
      let at = 0;
      return JSON.parse(heads).map(({ size, ...head }) => [head, size === undefined ? null : new Float32Array(data.slice(at, (at += size)).buffer)]);
    },
  };
}
