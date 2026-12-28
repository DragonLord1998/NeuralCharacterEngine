// The engine beside the page, in a worker of its own, so that the picture never waits for it. engine.js starts it and talks to it.
import { gather, startPython } from './start.js';

const RATE = 1000 / 30, // milliseconds between two moments
  LONGEST = 0.05, // seconds; if the device cannot keep up, time goes slower instead of jumping
  MANY = 60; // moments of which the middle cost is told
let files = null,
  how = {},
  python = null, // a promise of it
  world = 0, // the number of the world that lives now, 0: none. What was meant for another one is dropped
  there = null, // Python, as soon as this world has begun
  resting = false,
  timer = 0,
  last = 0;
const costs = [],
  tell = (t, more, hand = []) => postMessage({ t, ...more }, hand);

function send(id) {
  const news = there.news();
  if (news.length)
    tell(
      'news',
      { id, news },
      news.flatMap(([, numbers]) => (numbers ? [numbers.buffer] : [])),
    );
}
function tick() {
  if (!there || resting) return;
  const now = performance.now();
  try {
    there.step(Math.min((now - last) / 1000, LONGEST));
    send(world);
  } catch (e) {
    fail(world, 'stopped', e);
    there = null;
    return;
  }
  last = now;
  costs.push(performance.now() - now);
  if (costs.length >= MANY) tell('cost', { ms: costs.splice(0).sort((a, b) => a - b)[MANY / 2] });
  timer = setTimeout(tick, Math.max(0, RATE - (performance.now() - now)));
}
function wake() {
  clearTimeout(timer);
  last = performance.now();
  timer = setTimeout(tick, 0);
}
// Python says in its last line what went wrong, behind the name of the exception
function fail(id, kind, e) {
  const whole = String(e.message || e).trim();
  tell('wrong', {
    id,
    kind,
    text: whole
      .split('\n')
      .at(-1)
      .replace(/^[\w.]*(Error|Exception|Exit): /, ''),
    whole,
  });
}

const does = {
  files(m) {
    how = m;
    files = gather({ ...m, told: (share) => tell('progress', { stage: 'files', share }) });
  },
  async begin({ id, given, options }) {
    world = id;
    there = null;
    const laps = {},
      stage = (name) => world && tell('progress', { stage: name });
    try {
      python ||= startPython(files, { world: how.world, told: stage, laps });
      const now = await python.catch((e) => {
        python = null; // it may be tried again
        throw e;
      });
      if (id !== world) return;
      stage('character');
      const began = performance.now();
      now.begin(given, options);
      now.step(1 / 30); // ready means that there is a moment to be drawn
      there = now;
      laps.character = Math.round(performance.now() - began);
      send(id);
      tell('ready', { id, laps, files: performance.getEntriesByType('resource').map((e) => e.name) });
      if (!resting) wake();
    } catch (e) {
      if (id === world) fail(id, 'refused', e);
    }
  },
  still() {
    world = 0;
    there = null;
  },
  give: ({ name, bytes }) => there.give(name, bytes),
  say: ({ orders }) => there.say(orders),
  rest({ on }) {
    resting = on;
    clearTimeout(timer);
    if (!on && there) wake();
  },
};
onmessage = ({ data: m }) => {
  if ((m.t === 'say' || m.t === 'give') && (!there || m.id !== world)) return;
  try {
    does[m.t](m);
  } catch (e) {
    fail(m.id, m.t === 'say' || m.t === 'give' ? 'wrong' : 'stopped', e);
  }
};
