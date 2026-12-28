// The engine in a page:
//
//   const engine = await startEngine({ character: 'alex.glb', onmoment: ({ time, bones, state, events }) => ... });
//   engine.say({ walk: [0, 2] });
//
// bones: bones x 12 numbers, row by row; they move the points of the file. A page that wants to show something else first makes the engine with
// `createEngine`: the files come while nothing is computed yet, until `begin` is called. docs/browser.md tells the rest.
import { Moments } from './bones.js';
import { load } from './load.js';

// what is given as an address, a Blob or bytes -> bytes that can be handed over
async function bytes(what, name) {
  if (what instanceof Uint8Array) return what.slice();
  if (what instanceof ArrayBuffer) return new Uint8Array(what.slice(0));
  if (what instanceof Blob) return new Uint8Array(await what.arrayBuffer());
  return load(what).catch(() => {
    throw new EngineError('refused', `${name || what} could not be loaded`);
  });
}
const prepared = (character) => (/\.glb$/i.test(String(character)) ? String(character).replace(/\.glb$/i, '.prepared.json') : null);

/** kind: 'refused', this character or file cannot be used, but another one can; 'stopped', the world broke and stands still;
 *  'wrong', an order nobody could follow, and all goes on. message: one plain sentence. whole: everything Python said */
export class EngineError extends Error {
  constructor(kind, message, whole = message) {
    super(message);
    Object.assign(this, { kind, whole });
  }
}

// A page may only start workers of its own address. One that comes from elsewhere is brought in by a line that belongs to the page.
function beside(file) {
  const url = new URL(file, import.meta.url);
  if (url.origin === globalThis.location?.origin) return new Worker(url, { type: 'module' });
  const line = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: 'text/javascript' }));
  return new Worker(line, { type: 'module' });
}
const here = (url) => new URL(url, document.baseURI).href;
const LOCAL = /^(localhost|127\.\d+\.\d+\.\d+|\[::1\]|)$/; // there the Python of the engine may just have been changed

class Engine {
  #worker = beside('./worker.js');
  #world = 0;
  #begun = null; // the promise of the world that begins
  #poses = new Moments();
  #sent; // when the worker knows what to fetch
  timing = {}; // milliseconds: files, python, physics, character; and cost, of a moment in the middle
  files = []; // addresses of everything the worker has loaded

  constructor({ python = [], packages = [], world, runtime, sources, ...on }) {
    Object.assign(this, { onmoment: null, onnews: null, onprogress: null, onstopped: null, onwrong: null }, on);
    this.#worker.onmessage = ({ data }) => this.#hear(data);
    this.#worker.onerror = (e) => {
      e.preventDefault?.();
      this.#fail(new EngineError('stopped', 'The browser could not start the part that moves the character.', e.message));
    };
    const local = LOCAL.test(new URL(import.meta.url).hostname);
    Promise.resolve(python).then(
      (python) =>
        this.#worker.postMessage({
          t: 'files',
          python,
          packages: packages.map(here),
          world,
          runtime: runtime && here(runtime),
          sources: sources ?? local,
        }),
      (e) => this.#fail(new EngineError('refused', String(e.message || e))),
    );
    this.#sent = Promise.resolve(python).catch(() => {});
  }

  /** Somebody is there, on an empty floor or in a world of the page's own. -> when the first moment with all bones has come.
   *  character: a .glb; prepared: what was found out about it beforehand, if that does not lie beside it; files: more of them for the world.
   *  All as an address, a Blob or bytes. options: whatever the world wants to know */
  async begin({ character, prepared: known, files = {}, options = {} }) {
    this.still();
    const id = ++this.#world,
      done = new Promise((yes, no) => (this.#begun = { yes, no }));
    done.catch(() => {}); // told by the promise that is given back
    try {
      const wanted = { ...(character && { character }), ...files },
        beside = known ?? prepared(character),
        all = Object.entries(wanted).map(async ([name, what]) => [name, await bytes(what)]);
      if (beside)
        all.push(
          bytes(beside)
            .then((b) => ['prepared', b])
            .catch((e) => {
              if (known) throw e;
              return null;
            }),
        );
      const given = Object.fromEntries((await Promise.all(all)).filter(Boolean));
      await this.#sent;
      if (id === this.#world)
        this.#worker.postMessage(
          { t: 'begin', id, given, options },
          Object.values(given).map((b) => b.buffer),
        );
    } catch (e) {
      if (id === this.#world) this.#fail(e);
    }
    return done;
  }

  /** the orders of docs/engine.md, { walk: [0, 2] }, or whatever a world of the page's own understands */
  say(orders) {
    this.#worker.postMessage({ t: 'say', id: this.#world, orders });
  }

  /** a file the world has asked for, or null if there is none */
  async give(name, what) {
    const id = this.#world,
      data = what === null ? null : await bytes(what, name);
    this.#worker.postMessage({ t: 'give', id, name, bytes: data }, data ? [data.buffer] : []);
  }

  /** while nobody looks. Afterwards nothing is caught up */
  rest(on = true) {
    this.#worker.postMessage({ t: 'rest', on });
  }

  /** this world is over; nothing of it arrives any more */
  still() {
    this.#world++;
    this.#poses.clear();
    this.#begun?.no(new EngineError('refused', 'Somebody else was asked for before this one was there.'));
    this.#begun = null;
    this.#worker.postMessage({ t: 'still' });
  }

  /** for good */
  end() {
    this.still();
    this.#worker.terminate();
  }

  /** the bones for a picture between two moments, so that thirty of them a second look smooth. dt: seconds since the last picture
   *  -> { time, bones }, or null as long as there is nothing */
  pose(dt) {
    return this.#poses.at(dt);
  }

  #fail(error) {
    const begun = this.#begun;
    this.#begun = null;
    if (begun) begun.no(error);
    else if (this.onstopped) this.onstopped(error);
    else console.error(error.whole);
  }

  #hear(m) {
    if (m.id && m.id !== this.#world) return;
    if (m.t === 'progress') this.onprogress?.(m);
    else if (m.t === 'cost') this.timing.cost = m.ms;
    else if (m.t === 'news')
      for (const [head, numbers] of m.news) {
        if (head.t !== 'moment') this.onnews?.(head, numbers);
        else {
          const moment = { ...head, bones: numbers };
          this.#poses.add(moment);
          this.onmoment?.(moment);
        }
      }
    else if (m.t === 'ready') {
      Object.assign(this.timing, m.laps);
      this.files = m.files;
      this.#begun?.yes(this);
      this.#begun = null;
    } else if (m.t === 'wrong') {
      const error = new EngineError(m.kind, m.text, m.whole);
      if (m.kind !== 'wrong') this.#fail(error);
      else if (this.onwrong) this.onwrong(error);
      else console.error(error.whole);
    }
  }
}

/** The files come from now on, with low priority; computing begins with `begin`.
 *  python: more files of it, [[path, bytes], ...] or a promise of them; packages: addresses of browser.json files whose Python belongs to the
 *  world; world: the module of them that is the world; runtime: another place for Python, NumPy and MuJoCo; sources: true takes the Python of
 *  this folder as it lies there and not as js/start has it, as on a local address; onmoment, onnews, onprogress, onstopped, onwrong */
export const createEngine = (options = {}) => new Engine(options);

/** both at once */
export async function startEngine({ character, prepared, files, options, ...rest }) {
  const engine = createEngine(rest);
  try {
    await engine.begin({ character, prepared, files, options });
  } catch (e) {
    engine.end();
    throw e;
  }
  return engine;
}
