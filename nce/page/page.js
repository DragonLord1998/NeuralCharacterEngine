// the page: what a finger or a mouse does goes to the engine, what the engine answers is drawn
import { add, dot, long, unit } from './space.js';
import { Stage } from './draw.js';

const $ = (id) => document.getElementById(id);
const view = $('view');
const DRAG = 6; // pixels: less is a tap
const HOLD = 220; // ms: a finger that stays takes hold
const LATE = 30; // ms the picture is behind the engine, so that there is always a next one to go to
const OPEN = 0.62; // how wide the camera sees, radians

const WORDS = {
  standing: 'Standing',
  walking: 'Walking',
  led: 'Coming along',
  balancing: 'Finding balance',
  stepping: 'Catching itself',
  falling: 'Falling',
  lying: 'On the floor',
  'getting up': 'Getting up',
};
const HINT = 'Tap the body to push it, drag it to pull, take a hand to lead. Tap the floor to walk there.';

let stage, socket, hello;
let frames = [],
  behind = Infinity; // of the clock of the engine against ours
const camera = { round: 0.45, up: 0.13, far: 0, at: null };
const fingers = new Map();
let grip = null; // what the finger is doing: { bone, kept, at, start, taken, to }
let arrows = [];
let goal = [0, 0, 0],
  going = false;
const tried = new Set();

const send = (what) => socket?.readyState == 1 && socket.send(JSON.stringify(what));

// ---- the engine ----
function connect() {
  socket = new WebSocket(`ws${location.protocol == 'https:' ? 's' : ''}://${location.host}/life`);
  socket.binaryType = 'arraybuffer';
  socket.onmessage = ({ data }) => (typeof data == 'string' ? heard(JSON.parse(data)) : arrived(data));
  socket.onclose = () => {
    if (hello?.full) return;
    say('No connection', 'Start the engine again in the terminal. This page finds it by itself.');
    frames = [];
    behind = Infinity;
    setTimeout(connect, 2000);
  };
}

function heard(m) {
  if (m.full) {
    hello = m;
    return say('All places are taken', `${m.full} pages are open already. Close one of them and load this one again.`);
  }
  if (m.moves) {
    hello = m;
    buttons(m.moves);
    return;
  }
  going = m.state == 'walking' && going;
  for (const b of $('moves').children)
    b.setAttribute('aria-pressed', String((b.value || null) == m.move && ['standing', 'playing'].includes(m.state)));
  say(m.state == 'playing' ? hello.moves[m.move] || 'Moving' : WORDS[m.state] || m.state, tried.size < 3 ? HINT : '');
}

function arrived(data) {
  const f = new Float32Array(data),
    J = stage.head.bones,
    time = f[0] * 1000;
  behind = Math.min(behind + 0.05, performance.now() - time);
  frames.push({ time, work: f.subarray(1, 1 + J), matrices: f.subarray(1 + J) });
  if (frames.length > 8) frames.shift();
}

function say(state, hint) {
  if ($('state').textContent != state) $('state').textContent = state;
  if ($('hint').textContent != hint) $('hint').textContent = hint;
}

function buttons(moves) {
  $('moves').replaceChildren(
    ...[['', 'Stand'], ...Object.entries(moves)].map(([value, text]) => {
      const b = Object.assign(document.createElement('button'), { value, textContent: text });
      b.setAttribute('aria-pressed', 'false');
      b.onclick = () => send({ do: 'play', name: value || null });
      return b;
    }),
  );
}

// ---- where a finger points ----
function ray(x, y) {
  const h = Math.tan(OPEN / 2),
    { eye, right, over, ahead } = camera.now;
  const a = ((2 * x) / innerWidth - 1) * h * (innerWidth / innerHeight),
    b = (1 - (2 * y) / innerHeight) * h;
  return { from: eye, way: unit(add(add(ahead, right, a), over, b)) };
}

function point(x, y) {
  const { from, way } = ray(x, y),
    body = stage.matrices && stage.pick(from, way);
  if (body) return { body, way };
  const t = way[1] < -0.02 ? -from[1] / way[1] : Infinity;
  return { floor: t < 12 ? add(from, way, t) : null, way };
}

/** on the plane through the place that was taken, straight across the view */
function across(x, y, through) {
  const { from, way } = ray(x, y),
    n = camera.now.ahead;
  return add(from, way, dot(add(through, from, -1), n) / dot(way, n));
}

// ---- hands ----
view.addEventListener('pointerdown', (e) => {
  if (!stage?.matrices || !camera.now) return;
  view.setPointerCapture(e.pointerId);
  fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (fingers.size > 1) return release(true);
  const p = e.button ? {} : point(e.clientX, e.clientY);
  grip = { x: e.clientX, y: e.clientY, way: p.way, floor: p.floor, id: e.pointerId };
  if (!p.body) return;
  Object.assign(grip, { bone: p.body.bone, at: p.body.at, kept: stage.keep(p.body.at, p.body.bone) });
  grip.wait = setTimeout(take, HOLD);
});

function take() {
  if (!grip?.kept || grip.taken) return;
  clearTimeout(grip.wait);
  grip.taken = true;
  grip.at = grip.to = stage.find(grip.kept, grip.bone);
  view.classList.add('busy');
  tried.add('pull');
  send({ do: 'take', bone: grip.bone, at: grip.at });
}

view.addEventListener('pointermove', (e) => {
  if (!stage?.matrices || !camera.now) return;
  const f = fingers.get(e.pointerId);
  if (!f) return hover(e);
  const dx = e.clientX - f.x,
    dy = e.clientY - f.y;
  if (fingers.size > 1) {
    const [a, b] = [...fingers.values()],
      before = Math.hypot(a.x - b.x, a.y - b.y);
    Object.assign(f, { x: e.clientX, y: e.clientY });
    zoom(before / Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)));
    return turn(dx / 2, dy / 2);
  }
  Object.assign(f, { x: e.clientX, y: e.clientY });
  if (!grip) return;
  grip.moved ||= Math.hypot(e.clientX - grip.x, e.clientY - grip.y) > DRAG;
  if (grip.kept) {
    if (grip.moved) take();
    if (grip.taken) {
      grip.to = across(e.clientX, e.clientY, grip.at);
      grip.to[1] = Math.max(0.02, grip.to[1]);
      send({ do: 'to', at: grip.to });
    }
  } else if (grip.moved) turn(dx, dy);
});

function release(stop) {
  if (!grip) return;
  clearTimeout(grip.wait);
  view.classList.remove('busy');
  const g = grip;
  grip = null;
  if (g.taken) return send({ do: 'free' });
  if (stop || g.moved) return;
  if (g.kept) shove(g.bone, stage.find(g.kept, g.bone), g.way);
  else if (g.floor) {
    goal = [g.floor[0], g.floor[2], 1];
    going = true;
    tried.add('walk');
    send({ do: 'walk', at: [g.floor[0], g.floor[2]] });
  }
}
for (const kind of ['pointerup', 'pointercancel'])
  view.addEventListener(kind, (e) => {
    fingers.delete(e.pointerId);
    if (grip?.id == e.pointerId) release(kind == 'pointercancel');
  });

/** a tap pushes away from the one who looks */
function shove(bone, at, way) {
  const force = +$('force').value,
    push = unit([way[0], way[1] * 0.4, way[2]]);
  tried.add('push');
  if (!force) return send({ do: 'touch', bone, at });
  arrows.push({ bone, kept: stage.keep(at, bone), way: push, long: 0.12 + force / 1200, born: performance.now() });
  send({ do: 'push', bone, at, way: push, force });
}

view.addEventListener('keydown', (e) => {
  const way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
  if (!way || !camera.now || !stage?.matrices || !hello) return;
  e.preventDefault();
  const { right, ahead } = camera.now;
  shove(hello.chest, stage.middle(hello.chest), unit([right[0] * way[0] + ahead[0] * way[1], 0, right[2] * way[0] + ahead[2] * way[1]]));
});

let looked = 0,
  idle;
function hover(e) {
  if (performance.now() - looked < 80) return;
  looked = performance.now();
  const p = point(e.clientX, e.clientY),
    { from, way } = ray(e.clientX, e.clientY);
  view.classList.toggle('body', !!p.body);
  view.classList.toggle('floor', !p.body && !!p.floor);
  // it looks at the pointer, which is somewhere between the two of them
  send({ do: 'look', at: add(from, way, 0.55 * long(add(camera.at, from, -1))) });
  clearTimeout(idle);
  idle = setTimeout(() => send({ do: 'look', at: null }), 5000);
}

function turn(dx, dy) {
  camera.round -= dx * 0.006;
  camera.up = Math.min(1.3, Math.max(-0.02, camera.up + dy * 0.005));
}
const zoom = (by) => (camera.far = Math.min(9, Math.max(1.2, camera.far * by)));
view.addEventListener('wheel', (e) => (e.preventDefault(), zoom(Math.exp(e.deltaY * 0.001))), { passive: false });

const strength = () => ($('newton').textContent = +$('force').value ? `${$('force').value} N` : 'a touch');
$('force').oninput = strength;
strength();
$('effort').onclick = () => $('effort').setAttribute('aria-pressed', String($('effort').getAttribute('aria-pressed') != 'true'));

// ---- pictures ----
function between(now) {
  const t = now - behind - LATE;
  let k = frames.findIndex((f) => f.time > t);
  if (k < 0) k = frames.length - 1;
  const a = frames[Math.max(0, k - 1)],
    b = frames[k],
    s = b.time > a.time ? Math.min(1, Math.max(0, (t - a.time) / (b.time - a.time))) : 1;
  const mix = (x, y) => x.map((v, i) => v + (y[i] - v) * s);
  stage.pose(mix(a.matrices, b.matrices), mix(a.work, b.work));
}

let before = 0,
  warm = 0,
  shown = false;
function picture(now) {
  requestAnimationFrame(picture);
  if (!frames.length || !hello) return;
  const dt = Math.min(0.1, (now - before) / 1000);
  before = now;
  between(now);
  const h = stage.head.height,
    hips = stage.middle(hello.hips),
    at = [hips[0], 0.3 * h + 0.32 * hips[1], hips[2]],
    soft = 1 - Math.exp(-3 * dt);
  camera.at = camera.at ? camera.at.map((v, k) => v + (at[k] - v) * soft) : at;
  camera.far ||= 2.05 * h;
  const wide = Math.max(1, 0.78 / (innerWidth / innerHeight)),
    out = [Math.sin(camera.round) * Math.cos(camera.up), Math.sin(camera.up), Math.cos(camera.round) * Math.cos(camera.up)],
    eye = add(camera.at, out, camera.far * wide * 1.02);
  eye[1] = Math.max(0.08, eye[1]);
  const ahead = unit(add(camera.at, eye, -1)),
    right = unit([-ahead[2], 0, ahead[0]]);
  const over = [right[1] * ahead[2] - right[2] * ahead[1], right[2] * ahead[0] - right[0] * ahead[2], right[0] * ahead[1] - right[1] * ahead[0]];
  camera.now = { eye, ahead, right, over };
  const lines = [];
  if (grip?.taken) {
    const from = stage.find(grip.kept, grip.bone);
    if (long(add(grip.to, from, -1)) > 0.03) lines.push({ from, to: grip.to, thick: [0.004, 0.009] });
  }
  arrows = arrows.filter((a) => now - a.born < 550);
  for (const a of arrows) {
    const tip = stage.find(a.kept, a.bone),
      size = Math.min(1, (550 - (now - a.born)) / 200),
      way = unit(add(add(a.way, right, -0.45), over, 0.35)), // seen a little from the side, or one would only see its end
      neck = add(tip, way, -0.09 * size);
    lines.push(
      { from: add(tip, way, -a.long * size), to: neck, thick: [0.008 * size, 0.008 * size] },
      { from: neck, to: tip, thick: [0.026 * size, 0] },
    );
  }
  goal[2] += ((going ? 1 : 0) - goal[2]) * Math.min(1, dt * 6);
  warm += (($('effort').getAttribute('aria-pressed') == 'true' ? 1 : 0) - warm) * Math.min(1, dt * 8);
  stage.draw({ eye, to: camera.at, lines, goal, effort: warm });
  if (!shown) document.body.dataset.ready = shown = true;
}

try {
  stage = new Stage(view);
  const answer = await fetch('mesh');
  if (!answer.ok) throw Error(`The character did not arrive (${answer.status}).`);
  stage.load(await answer.arrayBuffer());
  say('Getting ready', '');
  connect();
  requestAnimationFrame(picture);
} catch (wrong) {
  say('This does not work here', wrong.message);
}
