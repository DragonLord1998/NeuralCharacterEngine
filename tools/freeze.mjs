// Makes js/start: Python, NumPy and MuJoCo as a page needs them, so that the engine is there in seconds. A Python out of the box compiles two
// hundred files before it says a word, and then those of NumPy. Here all of that is done once:
//
//   start.bin.gz       the memory of a Python that has just started, with the parts of its library that the engine needs
//   python_stdlib.zip  the rest of the library, compiled, without what no page needs
//   numpy.zip          NumPy, compiled, without its tests and headers
//   engine.zip         the engine, compiled
//   the others         as their makers give them out: pyodide.mjs, pyodide.asm.mjs, pyodide.asm.wasm, mujoco.js, mujoco.wasm
//   sums.json          what every file is: its SHA-256, and what it was made from
//
//   node tools/freeze.mjs
//
// The first time it fetches 30 MB and compares them with the sums below; they stay in build/fetched. After that it needs no connection, and only
// engine.zip is made again, in some seconds, whenever the engine has changed. tests/start.mjs then says whether somebody can live in it, and that
// nothing of the computer it was made on is in it.
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { gunzipSync, gzipSync } from 'node:zlib';
import { load } from '../js/load.js';

const VERSIONS = { pyodide: '314.0.8', mujoco: '4.2.0', numpy: '2.4.6' },
  WHEEL = `numpy-${VERSIONS.numpy}-cp314-cp314-pyemscripten_2026_0_wasm32.whl`,
  // name: address, and the sum as npm or Pyodide's own list gives it
  FETCHED = {
    'pyodide.tgz': [
      `https://registry.npmjs.org/pyodide/-/pyodide-${VERSIONS.pyodide}.tgz`,
      'sha512-74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ==',
    ],
    'mujoco.tgz': [
      `https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-${VERSIONS.mujoco}.tgz`,
      'sha512-qNtsCHBSppTgkiOwdowduAUfDvF5witRrKwTle3HAT2NI1+tpjFdRc/VuWaZzplfSUDvZ1mmiPfj28xZk/Jy3A==',
    ],
    [WHEEL]: [`https://cdn.jsdelivr.net/pyodide/v${VERSIONS.pyodide}/full/${WHEEL}`, 'sha256-opLB9dfYoiCM1elPxGdgTBMcq80vwU/tbu/eEh5/q98='],
    // two licences; the others lie in js/start/licences already, and those of NumPy are in its own box
    'cpython-parts.rst': [
      'https://raw.githubusercontent.com/python/cpython/v3.14.2/Doc/license.rst',
      'sha256-xpXVULE15T44gH52SW0dsX0ixA5GHR8/NUyGGI0zBd0=',
    ],
    'musl.txt': [
      'https://raw.githubusercontent.com/emscripten-core/emscripten/5.0.3/system/lib/libc/musl/COPYRIGHT',
      'sha256-+bxEI3MjUOsLP37X6R1TAphHb4/sDGxCehwEreImVa8=',
    ],
  },
  root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..'),
  store = path.join(root, 'build/fetched'),
  to = path.join(root, 'js/start'),
  bytes = (...p) => new Uint8Array(readFileSync(path.join(...p))),
  hash = (data) => createHash('sha256').update(data).digest('hex'),
  // what no world in a page will ask for: windows, consoles, mail, tests, other processes, letters of old computers
  SPARE = [
    '_pyrepl unittest xmlrpc wsgiref multiprocessing xml html ensurepip venv sqlite3 curses pdb doctest pydoc imaplib mailbox ftplib smtplib poplib',
    'pickletools optparse profile cProfile pstats turtle webbrowser nturl2path idlelib lib2to3 tkinter turtledemo pydoc_data',
  ].join(' '),
  LETTERS = '__init__ aliases ascii latin_1 idna punycode charmap cp437 cp1252 raw_unicode_escape unicode_escape utf_8 utf_8_sig utf_16 utf_32',
  LICENCES = ['cpython-parts.rst', 'musl.txt', 'numpy.txt'].map((f) => `licences/${f}`),
  FROZEN = ['pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'mujoco.js', 'mujoco.wasm', 'start.bin.gz', 'python_stdlib.zip', 'numpy.zip'];
process.argv = ['node', 'engine']; // Python remembers how it was called, and what is frozen is for everybody to see
mkdirSync(store, { recursive: true });
mkdirSync(path.join(to, 'licences'), { recursive: true });

// ---- what others have made ----
for (const [name, [address, known]] of Object.entries(FETCHED)) {
  const [kind, wanted] = [known.slice(0, 6), known.slice(7)],
    lies = path.join(store, name);
  if (!existsSync(lies)) {
    console.log(`fetching ${address}`);
    writeFileSync(lies, await load(address));
  }
  if (createHash(kind).update(readFileSync(lies)).digest('base64') !== wanted) throw Error(`${lies} is not the file it should be; nothing was made`);
}
function untar(name, folder, files) {
  const tar = gunzipSync(readFileSync(path.join(store, name))),
    text = (at, n) => tar.toString('latin1', at, at + n).replace(/\0.*$/s, '');
  mkdirSync(path.join(store, folder), { recursive: true });
  for (let at = 0; tar[at];) {
    const size = parseInt(text(at + 124, 12), 8),
      file = text(at, 100).replace(/^package\//, '');
    if (files.includes(file)) writeFileSync(path.join(store, folder, file), tar.subarray(at + 512, at + 512 + size));
    at += 512 + 512 * Math.ceil(size / 512);
  }
  return path.join(store, folder);
}
const python = untar('pyodide.tgz', 'pyodide', ['pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json']),
  physics = untar('mujoco.tgz', 'mujoco', ['mujoco.js', 'mujoco.wasm']),
  { loadPyodide } = await import(pathToFileURL(path.join(python, 'pyodide.mjs')).href),
  indexURL = python + path.sep;

// Python files as compiled ones; where they lay is not in them, and neither are their texts, a third of it
const COMPILED = `
import importlib.util, io, zipfile
from importlib._bootstrap_external import _code_to_hash_pyc
def compiled(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in sorted(files):
            if name.endswith(".py"):
                code = compile(data, name, "exec", dont_inherit=True, optimize=2)
                name, data = name + "c", bytes(_code_to_hash_pyc(code, importlib.util.source_hash(data), False))
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    return out.getvalue()`;
// by this sum the engine knows whether what was prepared for a character fits; the compiled files have another one
const SUM = `
import ast, hashlib
def sum_of(files):
    tree = ast.parse(files["nce/prepared.py"])
    made_by = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "MADE_BY")
    return hashlib.sha256(b"".join(files["nce/" + n].replace(b"\\r\\n", b"\\n") for n in made_by)).hexdigest().encode()`;
const engine = Object.entries(JSON.parse(readFileSync(path.join(root, 'browser.json'))).python).flatMap(([name, { at, files }]) =>
  files.map((f) => [`${name}/${f}`, bytes(root, at, f)]),
);
const old = existsSync(path.join(to, 'sums.json')) ? JSON.parse(readFileSync(path.join(to, 'sums.json'))) : null,
  recipe = hash(readFileSync(fileURLToPath(import.meta.url))),
  still =
    old?.recipe === recipe &&
    LICENCES.every((f) => existsSync(path.join(to, f))) &&
    FROZEN.every((f) => existsSync(path.join(to, f)) && hash(readFileSync(path.join(to, f))) === old.files[f]?.sha256);

let p = await loadPyodide({ indexURL });
p.runPython(COMPILED + SUM);
p.globals.set('FILES', p.toPy(engine));
writeFileSync(
  path.join(to, 'engine.zip'),
  p
    .runPython(
      `
files = {n: bytes(d) for n, d in FILES}
compiled((files | {"nce/code.sum": sum_of(files)}).items())`,
    )
    .toJs(),
);
if (!still) await freeze();

async function freeze() {
  // ---- once from the sources: somebody walks, falls and gets up, and what of the library was used by then is known ----
  const PACKAGES = p.runPython('import site; site.getsitepackages()[0]');
  p.unpackArchive(bytes(store, WHEEL), 'zip', { extractDir: PACKAGES });
  p.unpackArchive(bytes(to, 'engine.zip'), 'zip', { extractDir: '/packages' });
  const { bridge } = await import('../js/physics.js'),
    mujoco = await (await import(pathToFileURL(path.join(physics, 'mujoco.js')).href)).default();
  p.globals.set(
    'BRIDGE',
    bridge(mujoco, () => p._module.HEAPU8.buffer),
  );
  p.globals.set('GLB', bytes(root, 'examples/alex.glb'));
  p.globals.set('PREPARED', bytes(root, 'examples/alex.prepared.json'));
  const used = p.runPython(`
import sys, tempfile
sys.path.insert(0, "/packages")
import mujoco
mujoco.BRIDGE = BRIDGE
from nce import browser, live
browser.install()
live.begin(dict(character=GLB.to_bytes(), prepared=PREPARED.to_bytes()), {})
live.say(dict(play="wave"))
for k in range(400):
    live.step(1 / 30)
    live.news()
    if k == 40:
        live.say(dict(push=dict(bone="chest", force=[0, 0, 600])))
"\\n".join(sorted(n for n, m in list(sys.modules.items()) if ".zip/" in str(getattr(m, "__file__", ""))))`);
  const numpy = p.runPython(`
from pathlib import Path
spare = "/tests/ /testing/ /typing/ /f2py/ /distutils/ /_pyinstaller/ /doc/ /include/ /core/ /ctypeslib/ __pycache__ /conftest. /matlib. /lapack_lite. /RECORD"
def needed(name):
    return not (any(s in name for s in spare.split()) or name.endswith((".pyi", ".h", ".a", ".pxd", ".ini", ".pc")))
top = Path("${PACKAGES}")
compiled((n, f.read_bytes()) for f in top.rglob("*") if f.is_file() and needed(n := f.relative_to(top).as_posix()))`);
  writeFileSync(path.join(to, 'numpy.zip'), numpy.toJs());
  const theirs = p.runPython(`
inside = [f for f in sorted(top.glob("numpy-*.dist-info/licenses/**/*")) if f.is_file()]
"\\n\\n".join(f"==== {f.relative_to(top)} ====\\n\\n{f.read_text(encoding='utf-8').strip()}\\n" for f in inside)`);
  writeFileSync(path.join(to, 'licences/numpy.txt'), theirs);
  for (const f of ['cpython-parts.rst', 'musl.txt']) copyFileSync(path.join(store, f), path.join(to, 'licences', f));
  const library = p.runPython(`
frozen = {n.replace(".", "/") + e for n in """${used}""".split() for e in (".py", "/__init__.py")}
spare, letters = set("${SPARE}".split()), set("${LETTERS}".split())
def needed(name):
    top, _, name = name.removesuffix(".py").partition("/")
    return top not in spare and (top != "encodings" or name in letters)
with zipfile.ZipFile("/lib/python314.zip") as a:
    rest = [(n, a.read(n)) for n in a.namelist() if n not in frozen and not n.endswith("/") and needed(n)]
compiled(rest)`);
  writeFileSync(path.join(to, 'python_stdlib.zip'), library.toJs());

  // ---- a Python that has just started ----
  // Nothing by chance and no time of day is in it, so that it comes out the same every time on one computer
  Date.now = () => Date.UTC(2026, 0, 1);
  performance.now = () => 0;
  p = await loadPyodide({ indexURL, _makeSnapshot: true, env: { PYTHONOPTIMIZE: '2', PYTHONHASHSEED: '0' } });
  p.runPython(`
import importlib, sys
for name in """${used}""".split():
    try:
        importlib.import_module(name)
    except ImportError:
        pass  # a part of numpy that looks like the library
import gc, random, zipimport
random.seed(0)  # js/start.js shuffles again
sys.path_importer_cache.clear()  # the box of the library is another one in js/start
zipimport._zip_directory_cache.clear()
gc.collect()`);
  // What has been given back is still full of old text; zeros pack better. The memory must not grow: a new Python starts with this much
  const words = new Int32Array(p._module.HEAPU8.buffer);
  let top = words.length;
  while (!words[top - 1]) top--;
  p.globals.set('ROOM', 4 * (words.length - top) - (1 << 20));
  p.runPython(`
for size in (1 << 20, 1 << 18, 1 << 16, 1 << 14, 1 << 12, 1 << 10):
    held = [bytes(size) for _ in range(max(0, ROOM) // (size + 64))]
    del held
del ROOM, size`);
  writeFileSync(path.join(to, 'start.bin.gz'), gzipSync(p.makeMemorySnapshot(), { level: 9 }));
  for (const f of ['pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm']) copyFileSync(path.join(python, f), path.join(to, f));
  for (const f of ['mujoco.js', 'mujoco.wasm']) copyFileSync(path.join(physics, f), path.join(to, f));
}

// ---- what all of them are ----
const from = { pyodide: `pyodide@${VERSIONS.pyodide} of npm`, mujoco: `@mujoco/mujoco@${VERSIONS.mujoco} of npm` },
  origin = {
    'engine.zip': 'this repository, compiled',
    'numpy.zip': `${WHEEL}, compiled`,
    'python_stdlib.zip': `${from.pyodide}, compiled`,
    'start.bin.gz': `${from.pyodide}, started`,
    'pyodide.mjs': from.pyodide,
    'pyodide.asm.mjs': from.pyodide,
    'pyodide.asm.wasm': from.pyodide,
    'mujoco.js': from.mujoco,
    'mujoco.wasm': from.mujoco,
  },
  files = {};
for (const [name, source] of Object.entries(origin)) {
  const data = readFileSync(path.join(to, name));
  files[name] = { bytes: data.length, sha256: hash(data), from: source };
}
const { info: lock } = JSON.parse(readFileSync(path.join(python, 'pyodide-lock.json'))),
  about = {
    made: 'node tools/freeze.mjs',
    recipe,
    versions: VERSIONS,
    sources: `https://github.com/pyodide/pyodide/tree/${VERSIONS.pyodide}`,
    lock,
    files,
  };
writeFileSync(path.join(to, 'sums.json'), JSON.stringify(about, null, 2) + '\n');
for (const [name, { bytes }] of Object.entries(files)) console.log(`${(bytes / 1e6).toFixed(2).padStart(6)} MB  ${name}`);
process.exit(0);
