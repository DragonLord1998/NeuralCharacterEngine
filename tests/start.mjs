// Is what lies in js/start what it says it is, does the engine live in it, and is nothing of the computer it was made on in it?
//
//   node tests/start.mjs
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { homedir, hostname, userInfo } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync, inflateRawSync } from 'node:zlib';
import { gather, Missing, startPython } from '../js/start.js';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..'),
  start = path.join(root, 'js/start'),
  about = JSON.parse(readFileSync(path.join(start, 'sums.json')));
let bad = 0;
const say = (ok, text) => {
  if (!ok) bad++;
  console.log(`${ok ? 'ok ' : 'NOT'} ${text}`);
};

// ---- the files ----
const all = Object.entries(about.files).map(([name, { sha256 }]) => ({ name, sha256, data: readFileSync(path.join(start, name)) }));
const other = all.filter(({ data, sha256 }) => createHash('sha256').update(data).digest('hex') !== sha256);
say(
  !other.length,
  `${all.length} files, ${(all.reduce((n, f) => n + f.data.length, 0) / 1e6).toFixed(1)} MB, have the sums of sums.json ${other.map((f) => f.name)}`,
);

// every file of a zip, unpacked
function* members(zip) {
  let at = zip.readUInt32LE(zip.lastIndexOf('PK\x05\x06', undefined, 'latin1') + 16);
  while (zip.readUInt32LE(at) === 0x02014b50) {
    const [how, size, name, more, note, own] = [
      zip.readUInt16LE(at + 10),
      zip.readUInt32LE(at + 20),
      ...[28, 30, 32].map((k) => zip.readUInt16LE(at + k)),
      zip.readUInt32LE(at + 42),
    ];
    const data = own + 30 + zip.readUInt16LE(own + 26) + zip.readUInt16LE(own + 28),
      packed = zip.subarray(data, data + size);
    yield [zip.toString('utf8', at + 46, at + 46 + name), how ? inflateRawSync(packed) : packed];
    at += 46 + name + more + note;
  }
}
// what is looked for: who and where this is, and what programs are told in the environment. Only names are ever printed, never what they stand for
const home = homedir(),
  who = userInfo().username,
  anyone = ['root', 'user', 'runner'].includes(who); // many computers have this account, and those of the makers of Pyodide too
const secret = {
  'the home folder': anyone ? '' : home,
  'the user': anyone ? '' : who,
  'the computer': hostname(),
  'this folder': path.resolve(root),
};
// GitHub's own runners name the address of GitHub, which NumPy and Python name as well: it says nothing about anybody
for (const [name, value] of Object.entries(process.env)) {
  if (value === 'https://github.com') continue;
  const place = value.includes('/') && !/^\/(usr|bin|sbin|lib|etc|tmp|dev)(\/[^:]*)?$/.test(value) && !(anyone && value === home);
  if (value.length > 5 && (place || /key|token|secret|pass|auth/i.test(name))) secret[`$${name}`] = value;
}
// the makers of Pyodide and NumPy left the names of their own machines in it: a user of GitHub's, folders for building, and an example in a text
const places = [
  /\/home\/(?!pyodid|web_user|runner)[^/\0]{1,40}/,
  /\/Users\/[^/\0]{1,40}/,
  /[A-Z]:\\Users/,
  /\/tmp\/(?!build-env-|myimport)[^/\0]{2,40}\//,
];
let looked = 0;
const found = new Set();
for (const { name, data } of all.filter((f) => /start\.bin|\.zip$/.test(f.name)))
  for (const [part, bytes] of name.endsWith('.gz') ? [[name, gunzipSync(data)]] : members(data)) {
    looked += bytes.length;
    const text = bytes.toString('latin1');
    for (const [what, value] of Object.entries(secret)) if (value.length > 3 && bytes.includes(value)) found.add(`${what} in ${part}`);
    for (const place of places) if (place.test(text)) found.add(`${text.match(place)[0]} in ${part}`);
  }
say(!found.size, `nothing of this computer in ${(looked / 1e6).toFixed(0)} MB of unpacked memory and code ${[...found].slice(0, 12).join('; ')}`);

// ---- somebody lives in it ----
const seconds = () => {
  const { user, system } = process.cpuUsage();
  return (user + system) / 1e6;
};
let last = seconds();
const took = [],
  lap = (name) => (took.push(`${name} ${(seconds() - last).toFixed(1)} s`), (last = seconds()));
const get = async (url) => {
  if (!existsSync(fileURLToPath(url))) throw Object.assign(new Missing(`${url} is not there`), { status: 404 });
  return new Uint8Array(readFileSync(fileURLToPath(url)));
};
const laps = {},
  python = await startPython(gather({ get }), { laps });
lap('Python, NumPy, MuJoCo and the engine');
const file = (name) => new Uint8Array(readFileSync(path.join(root, 'examples', name)));
python.begin({ character: file('alex.glb'), prepared: file('alex.prepared.json') });
lap('Alex');
say(python.python.runPython('from nce import live; live.engine.character.known is not None'), 'what was prepared for Alex fits the compiled engine');
const seen = new Set(),
  events = [];
let bones = null;
const live = (moments, until) => {
  for (let k = 0; k < moments; k++) {
    python.step(1 / 30);
    for (const [head, numbers] of python.news()) {
      seen.add(head.state);
      events.push(...head.events.map(([name]) => name));
      bones = numbers;
      if (until?.(head)) return;
    }
  }
};
live(5);
python.say({ walk: [0, 0.8] });
live(150, () => events.includes('arrived'));
python.say({ push: { bone: 'chest', force: [500, 0, 0] } });
live(450, (h) => h.state === 'standing' && seen.has('getting up'));
lap('a walk, a fall and getting up');
const missing = ['standing', 'walking', 'falling', 'lying', 'getting up'].filter((s) => !seen.has(s));
say(
  !missing.length && events.includes('arrived') && bones?.length % 12 === 0 && bones.every(Number.isFinite),
  `Alex walks, falls and gets up ${missing}`,
);
say(true, `processor time: ${took.join(', ')}`);
process.exit(bad ? 1 : 0);
