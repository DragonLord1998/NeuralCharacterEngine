import { loadModel, EYES, ONCE, add, sub, scale, dot, cross, unit, norm } from './model.js';
import { createGpu } from './gpu.js';
import { Pull } from './pull.js';
import { Panel } from './panel.js';
import { Bend } from './bend.js';
import { Soft, hopping } from './soft.js';
import { loadFigure } from './figure.js';
import { Touch, isTouch } from './touch.js';

const $ = (selector) => document.querySelector(selector);
const canvas = $('#view'), notice = $('#notice');

const TOOLS = {
  shape: { kind: 'identity', about: 'Use the sliders, or pull any point beside the suit by hand. The ring shows how far a pull spreads. Shift and scroll to resize it.', reset: 'Reset shape', both: true },
  pose: { kind: 'rotations', about: 'Pull a hand, a foot, the head or the hips. A finger moves by itself. Feet stay planted unless you pull them.', reset: 'Reset pose', both: false },
  look: { kind: 'identity', about: 'The colours of skin and eyes, and how firmly the hair keeps its style.', reset: 'Reset shape', both: true },
  softness: { kind: 'softness', about: 'Paint where the body is soft. Soft parts have weight: they hang, lag behind and wobble when the body moves.', reset: 'Reset softness', both: true },
};
const FIELD = Math.PI * 28 / 180;
const calm = matchMedia('(prefers-reduced-motion: reduce)');

let model, gpu, state, tool = 'shape';
let origin = null;               // the shape the editor starts with, and Reset goes back to
let past = [], future = [];
let panel, held = null;          // the sliders; the figure from before one was moved
let morph = null;                // another shape being taken on: {from, shift, began, done}
let soft, hop = null;            // the flesh; when a hop began
const brush = { does: 'paint', strength: 0.6 };
let radius = 80;                 // of the ring, in pixels
let hover = null;                // {spot, at, joint, home, can}
let action = null;               // what the pressed button is doing
let slide = [0, 0, 0];           // how far the figure is carried during a pull
const pointer = { x: 0, y: 0, inside: false };
const camera = { target: [0, 0.87, 0], distance: 4.3, yaw: 0.35, pitch: 0.06 };
const dirty = { form: true, pose: true, view: true };
let waiting = false;
let hands = null;                // the layout for iPhone and iPad, see touch.js
const room = { left: 0, top: 0, right: 0, bottom: 0 };  // pixels that panels take from the picture; the figure stands in the middle of the rest

// Camera --------------------------------------------------------------------

function axes() {
  const { yaw, pitch } = camera;
  const back = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
  const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
  return { right, up: cross(back, right), back };
}
const eye = () => add(camera.target, scale(axes().back, camera.distance));

function look(from, { right, up, back }, projection) {
  const v = [right, up, back].map((a) => [...a, -dot(a, from)]);
  v.push([0, 0, 0, 1]);
  const m = new Float32Array(16);  // column by column
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) for (let k = 0; k < 4; k++) m[4 * c + r] += projection[r][k] * v[k][c];
  return m;
}
// The free part of the picture: its middle and its size, in pixels.
function stage() {
  const width = Math.max(80, canvas.clientWidth - room.left - room.right), height = Math.max(80, canvas.clientHeight - room.top - room.bottom);
  // On a phone held upright the width decides how large the figure is, so that it stays the same whatever the panel shows.
  return { width, height: hands ? Math.min(height, 1.2 * width) : height, x: room.left + width / 2, y: room.top + height / 2 };
}
function viewMatrix() {
  const near = camera.distance * 0.02, far = camera.distance + 40, { height, x, y } = stage(), w = canvas.clientWidth, h = canvas.clientHeight;
  const f = height / Math.tan(FIELD / 2);
  return look(eye(), axes(), [[f / w, 0, 1 - 2 * x / w, 0], [0, f / h, 2 * y / h - 1, 0], [0, 0, far / (near - far), near * far / (near - far)], [0, 0, -1, 0]]);
}
const perPixel = (at) => 2 * Math.tan(FIELD / 2) * dot(sub(eye(), at), axes().back) / stage().height;

function toScreen(at) {
  const { right, up, back } = axes(), d = sub(at, eye()), depth = -dot(d, back);
  const { height, x, y } = stage(), k = height / 2 / Math.tan(FIELD / 2) / depth;
  return [x + dot(d, right) * k, y - dot(d, up) * k];
}

let flight = 0;
function fly(to) {
  const from = structuredClone(camera), began = performance.now(), mine = ++flight;
  const step = (now) => {
    if (mine !== flight) return;
    const t = calm.matches ? 1 : Math.min(1, (now - began) / 420), s = t * t * (3 - 2 * t);
    camera.target = add(scale(from.target, 1 - s), scale(to.target, s));
    camera.distance = from.distance * (to.distance / from.distance) ** s;
    if (to.pitch !== undefined) camera.pitch = from.pitch + (to.pitch - from.pitch) * s;
    ask('view');
    if (t < 1) requestAnimationFrame(step); else refreshHover();
  };
  step(began);
}
function view(name) {
  const { places } = model.skeleton(state);
  const at = (joint) => places[model.names.indexOf(joint)];
  const { width, height } = stage();
  if (name === 'face') return fly({ target: add(at('head'), [0, 0.07, 0.04]), distance: 0.95 * Math.max(1, 0.72 * height / width), pitch: 0.03 });
  const top = at('head')[1] + 0.2, foot = Math.min(at('left_foot')[1], at('right_foot')[1]) - 0.1;
  fly({ target: [places[0][0], (top + foot) / 2 + 0.02, places[0][2]], distance: Math.max(1.2, (top - foot) * 2.45, hands ? broad(places) * height / width : 0), pitch: 0.06 });
}

// From how far away the outstretched hands fit into a picture as wide as it is high.
function broad(places) {
  const { right } = axes(), far = ['left_hand', 'right_hand'].map((j) => Math.abs(dot(sub(places[model.names.indexOf(j)], places[0]), right)));
  return (2 * Math.max(...far) + 0.56) / 2 / Math.tan(FIELD / 2);
}

// Drawing -------------------------------------------------------------------

function ask(...what) {
  for (const w of what) dirty[w] = true;
  if (!waiting) { waiting = true; requestAnimationFrame(frame); }
}

const LIGHT = { colour: [1.72, 1.64, 1.52], around: [0.32, 0.325, 0.34] };  // as in the cloth designer
const linear = (hex) => [1, 3, 5].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255) ** 2.2);
const sceneData = new Float32Array(76);
function frame() {
  waiting = false;
  if (!gpu || !canvas.clientHeight) return;  // no window to draw in; `fit` asks again when there is
  if (action?.pull && action.stale) { action.stale = false; pullTo(); }
  if (morph) dirty.form = true;
  const joints = tool === 'pose' ? action?.pull ? [...action.pull.moving] : hover ? grips(hover.spot).map((s) => model.jointOf(s.spot)) : [] : [];
  const now = performance.now();
  const leap = hop === null ? null : hopping(model, state, (now - hop) / 1000);
  const landed = hop !== null && !leap;
  if (landed) hop = null;
  const shown = morph ? passing() : leap || state;
  // Flesh answers to movement. While the shape itself changes, it only goes along.
  if (dirty.form) soft.reshape();
  if (dirty.pose || leap || landed) soft.wake();
  const reshaping = morph || (action?.pull && tool !== 'pose');
  const swayed = !reshaping && soft.step(shown, frame.swayed ? (now - frame.swayed) / 1000 : 1 / 60);
  frame.swayed = swayed ? now : 0;
  const surface = dirty.form || dirty.pose || swayed || leap || landed || joints.join() !== frame.joints;
  if (swayed || soft.fresh) { gpu.flesh(soft.out); soft.fresh = false; }
  const { figure } = gpu, carried = slide.join();
  dress();
  if (surface || morph || carried !== frame.carried) {
    if (surface || morph) gpu.build(shown, { form: dirty.form || !!morph }, joints);
    figure.pose(shown, slide, dirty.form || !!morph);
    Object.assign(frame, { joints: joints.join(), carried });
  }
  if (swayed) figure.sway((v) => soft.carried([[v, 1]]));

  const { right, back } = axes();
  const forward = unit([back[0], 0, back[2]]);
  const place = (x, y, z) => unit(add(add(scale(right, x), scale(forward, z)), [0, y, 0]));
  const sun = place(-0.62, 0.78, 0.72);
  // The shadow map covers what the camera sees, so shadows stay crisp up close.
  const span = Math.min(Math.max(0.16, camera.distance * Math.tan(FIELD / 2) * Math.max(canvas.clientHeight, canvas.clientWidth) / stage().height * 1.05), 1.7);
  const lx = unit(cross([0, 1, 0], sun)), ly = cross(sun, lx);
  const middle = span > 1 ? [camera.target[0], Math.max(camera.target[1], 0.6), camera.target[2]] : camera.target;
  sceneData.set(viewMatrix(), 0);
  sceneData.set(look(add(middle, scale(sun, 3)), { right: lx, up: ly, back: sun }, [[1 / span, 0, 0, 0], [0, 1 / span, 0, 0], [0, 0, -1 / 6, 0], [0, 0, 0, 1]]), 16);
    sceneData.set([...eye(), 9, ...sun, 9, ...slide, slide[1]], 32);
  const pulling = action?.pull || action?.grab, held = pulling ? action.spots : hover ? grips(hover.spot) : [];
  for (let i = 0; i < 2; i++) sceneData.set(held[i] ? [...held[i].rest, 1] : [0, 0, 0, 0], 44 + 4 * i);
  const reach = pulling ? action.reach : hover ? radius * perPixel(hover.at) : 0;
  sceneData.set([reach || 1, pulling ? 0.55 : 1, held.length && !action?.turn ? (tool === 'pose' ? 2 : tool === 'softness' ? 3 : 1) : 0, 0], 52);
  sceneData.set([...place(0.75, 0.2, 0.6), tool !== 'softness' ? 0 : leap || action?.grab ? 0.45 : 1, ...place(0.6, 0.5, -0.8), 0, ...state.skin, ...linear(state.eyes), 0, ...model.gaze(state)], 56);
  // Time goes on for the hair only while pictures follow one another.
  const moves = figure.drawn.hair?.moves, dt = frame.last ? Math.min(0.1, (now - frame.last) / 1000) : 1 / 60;
  gpu.draw(sceneData, { view: sceneData.slice(0, 16), eye: eye(), dt, time: now / 1000, height: canvas.height, light: { ...LIGHT, to: sun } });
  const swinging = moves && !moves.still;
  dirty.form = dirty.pose = dirty.view = false;
  if (morph?.done === 1) { morph = null; refreshHover(); }
  if (landed) refreshHover();
  if (action?.stale || morph || leap || (soft.awake && !reshaping) || swinging) ask('view');
  frame.last = waiting ? now : 0;
  frame.count = (frame.count || 0) + 1;
  marks();
}

// The dot on the grabbed point, and a thread to the hand when the body cannot follow.
function marks() {
  const [line, ...dots] = $('#hand').children, tag = $('#tag');
  const spots = action?.pull || action?.grab ? action.spots : [];
  let first;
  dots.forEach((dot, i) => {
    dot.toggleAttribute('hidden', !spots[i]);
    if (!spots[i]) return;
    const at = toScreen(add(seenAt(spots[i].spot), slide));
    first ??= at;
    dot.setAttribute('cx', at[0]); dot.setAttribute('cy', at[1]);
  });
  const held = first && action.pull ? toScreen(add(whereIs(spots[0].spot), slide)) : first;  // a wobble is no miss
  const far = first && Math.hypot(held[0] - action.x, held[1] - action.y) > 9;
  line.toggleAttribute('hidden', !far);
  if (far) Object.entries({ x1: first[0], y1: first[1], x2: action.x, y2: action.y }).forEach(([k, v]) => line.setAttribute(k, v));
  tag.hidden = !first || tool === 'pose' || action.grab || !action.moved;
  if (!tag.hidden) {
    const mm = norm(action.moved) * 1000;
    tag.value = mm < 100 ? `${mm.toFixed(mm < 10 ? 1 : 0)} mm` : `${(mm / 10).toFixed(1)} cm`;
    tag.style.transform = `translate(${first[0] + 14}px, ${first[1] - 34}px)`;
  }
}

function whereIs(spot) {
  return model.posedSpot(spot, spot.map(([v]) => model.restPoint(v, state)), state, model.skeleton(state)).at;
}

// The same with what the flesh adds, as drawn.
const seenAt = (spot) => add(whereIs(spot), soft.carried(spot));

// Finding what is under the pointer -----------------------------------------

async function under(x, y) {
  // Narrow the camera to the single pixel at x, y.
  const m = viewMatrix(), w = canvas.clientWidth, h = canvas.clientHeight;
  const px = 2 * x / w - 1, py = 1 - 2 * y / h, narrow = Float32Array.from(m);
  for (let c = 0; c < 4; c++) { narrow[4 * c] = (m[4 * c] - px * m[4 * c + 3]) * w; narrow[4 * c + 1] = (m[4 * c + 1] - py * m[4 * c + 3]) * h; }
  const spot = await gpu.pick(narrow, slide);
  if (!spot) return null;
  return { spot, at: add(seenAt(spot), slide) };
}

// The suit is part of Alex: what it covers has sliders, and the pointer only turns the figure there.
let suited = null;
function inSuit(spot) {
  if (!suited) { suited = new Uint8Array(model.vertices); for (const d of model.meta.draws) if (model.meta.materials[d.material].name === 'Suit') for (let i = d.first; i < d.first + d.count; i++) suited[model.triangles[i]] = 1; }
  return spot.some(([v]) => suited[v]);
}
const home = (spot) => spot.reduce((p, [v, share]) => add(p, scale(model.points.subarray(4 * v, 4 * v + 3), share)), [0, 0, 0]);

// The grabbed spot, and its twin on the other side when both sides move together.
function grips(spot) {
  const out = [{ spot, rest: home(spot), mirrored: false }];
  const twin = spot.map(([v, share]) => [model.mirror[v], share]);
  if (TOOLS[tool].both && Math.abs(out[0].rest[0]) > 0.0015) out.push({ spot: twin, rest: home(twin), mirrored: true });
  return out;
}

let seeking = false, again = false;
async function refreshHover() {
  if (action || !gpu || hop !== null) return;
  if (seeking) { again = true; return; }
  seeking = true;
  const found = pointer.inside ? await under(pointer.x, pointer.y) : null;
  seeking = false;
  if (!action) {
    hover = found;
    canvas.classList.toggle('over', !!hover);
    ask('view');
  }
  if (again) { again = false; refreshHover(); }
}

// Pulling -------------------------------------------------------------------

const copy = (s) => ({ identity: Float64Array.from(s.identity), rotations: Float64Array.from(s.rotations), translation: [...s.translation], softness: s.softness, give: s.give, weight: s.weight, bust: s.bust, muscles: s.muscles, flex: s.flex, sculpted: s.sculpted, hair: s.hair, skin: s.skin, eyes: s.eyes });

function soleHeight() {
  const bones = model.skeleton(state), turns = model.boneTurns(state, bones);
  let low = Infinity;
  for (const v of model.soles) low = Math.min(low, model.posedSpot([[v, 1]], [model.restPoint(v, state)], state, bones, turns).at[1]);
  return low;
}

function beginPull(a, found) {
  const { right, up, back } = axes();
  const spots = grips(found.spot);
  a.spots = spots; a.at = found.at; a.before = copy(state); a.facing = [right, up, back];
  a.scale = perPixel(found.at); a.reach = radius * a.scale;
  if (tool === 'pose') {
    for (const s of spots) s.from = whereIs(s.spot);
    a.pull = new Bend(model, state, spots, a.facing, eye());
  } else {
    a.pull = new Pull(model, state, spots);
    a.pull.prepare(a.reach);
    a.sole = soleHeight();
  }
  hover = null;
  canvas.classList.add('pulling');
  if (a.x !== a.startX || a.y !== a.startY) a.stale = true;
  ask('view');
}

function pullTo() {
  const a = action, [right, up] = a.facing;
  const moved = add(scale(right, (a.x - a.startX) * a.scale), scale(up, (a.startY - a.y) * a.scale));
  a.moved = moved;
  if (tool === 'pose') {
    dirty.pose = true;
    if (!a.pull.to(moved)) a.stale = true;  // goes on with the next picture
    return;
  }
  state.translation = [...a.before.translation];
  slide = a.pull.to(moved, state);
  if (tool === 'shape') {
    // Keep the soles on the ground, without anything seeming to jump.
    const sunk = soleHeight() - a.sole;
    state.translation[1] -= sunk;
    slide[1] += sunk;
  }
  dirty.form = true;
}

// Painting softness. Within one stroke the middle of the brush sets the strength at once
// and its edge fades out, however often it passes.
function beginPaint(a, found, erase) {
  a.before = copy(state);
  a.paint = { from: state.softness, cover: new Float32Array(model.vertices), goal: erase ? 0 : 255 * brush.strength, last: null };
  state.softness = Uint8Array.from(state.softness);
  dab(a, found);
}
function dab(a, found) {
  const { from, cover, goal, last } = a.paint, { points: P, soft_normals: N, soft_shares: S } = model;
  const spots = grips(found.spot), reach = radius * perPixel(found.at);
  spots.forEach(({ spot, rest }, i) => {
    const out = unit(spot.reduce((n, [v, share]) => add(n, scale(N.subarray(3 * v, 3 * v + 3), share)), [0, 0, 0]));
    // From where the pointer was before, unless it jumped to another part.
    const start = last?.[i] && norm(sub(last[i], rest)) < 3 * reach ? last[i] : rest, way = sub(rest, start), long = dot(way, way) || 1;
    for (let v = 0; v < model.vertices; v++) {
      if (!S[8 * v]) continue;
      const x = P[4 * v] - start[0], y = P[4 * v + 1] - start[1], z = P[4 * v + 2] - start[2];
      const t = Math.max(0, Math.min(1, (x * way[0] + y * way[1] + z * way[2]) / long));
      const q = Math.hypot(x - t * way[0], y - t * way[1], z - t * way[2]) / reach;
      if (q >= 1) continue;
      // Not through to the other side of an arm or a hand.
      const facing = (N[3 * v] * out[0] + N[3 * v + 1] * out[1] + N[3 * v + 2] * out[2] + 0.4) / 0.4;
      if (facing <= 0) continue;
      const e = Math.min(1, (1 - q) / 0.7), c = e * e * (3 - 2 * e) * Math.min(1, facing);
      if (c > cover[v]) { cover[v] = c; state.softness[v] = Math.round(from[v] + (goal - from[v]) * c); }
    }
  });
  a.paint.last = spots.map((s) => s.rest);
  hover = found;
  touch();
}
async function paintOn(a) {
  if (a.busy) { a.again = true; return; }
  a.busy = true;
  do {
    a.again = false;
    const found = await under(a.x, a.y);
    if (action !== a) return;
    if (found) dab(a, found); else { a.paint.last = null; hover = null; ask('view'); }
  } while (a.again);
  a.busy = false;
}
const feel = () => { soft.feel(state.softness, state.give, state.weight, state.bust);  };
function touch() { feel(); gpu.softness(state.softness); ask('view'); }

function beginGrab(a, found) {
  const { right, up, back } = axes();
  a.spots = grips(found.spot); a.grab = true; a.facing = [right, up, back]; a.scale = perPixel(found.at); a.reach = radius * a.scale;
  soft.hold(a.spots.map((s) => s.rest), a.reach);
  hover = null;
  canvas.classList.add('pulling');
  ask('view');
}

function endPull(keep) {
  const a = action;
  action = null;
  canvas.classList.remove('pulling');
  if (a.grab) { soft.release(); ask('view'); }
  if (a.paint) {
    if (keep) { past.push(a.before); if (past.length > 200) past.shift(); future = []; remember(); }
    else { state = a.before; touch(); }
    buttons();
  }
  if (a.pull) {
    if (a.stale && keep) { action = a; pullTo(); action = null; }
    if (!keep) { state = a.before; slide = [0, 0, 0]; }
    else if (a.moved) { past.push(a.before); if (past.length > 200) past.shift(); future = []; remember(); }
    camera.target = sub(camera.target, slide);
    slide = [0, 0, 0];
    buttons();
    ask('form', 'view');
  }
  refreshHover();
}

// Pointer and keys ----------------------------------------------------------

canvas.addEventListener('contextmenu', (e) => e.preventDefault());
// Two fingers move and zoom the picture, whatever one of them was doing.
const fingers = new Map();
function pair() {
  const [a, b] = [...fingers.values()];
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, far: Math.max(24, Math.hypot(a.x - b.x, a.y - b.y)) };
}
function twoFingers() {
  const a = action;
  if (a) { a.over = true; endPull(!!a.moved && performance.now() - a.began > 350); }  // the first finger of a pair is no pull
  flight++;
  action = { id: -1, two: pair() };
  hover = null;
}
function spread() {
  const was = action.two, now = action.two = pair(), { right, up } = axes(), k = perPixel(camera.target), mid = stage();
  const shift = (x, y, by) => { camera.target = add(camera.target, add(scale(right, -x * by), scale(up, y * by))); };
  shift(now.x - was.x, now.y - was.y, k);
  // What lies between the fingers stays there.
  const z = Math.max(0.12 / camera.distance, Math.min(40 / camera.distance, was.far / now.far));
  shift((now.x - mid.x) * (z - 1), (now.y - mid.y) * (z - 1), k);
  camera.distance *= z;
  ask('view');
}
canvas.addEventListener('pointerdown', async (e) => {
  if (e.pointerType === 'touch' && gpu) {
    fingers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
    canvas.setPointerCapture(e.pointerId);
    if (fingers.size === 2) return twoFingers();
    if (fingers.size > 2) return;
  }
  if (action || !gpu) return;
  canvas.setPointerCapture(e.pointerId);
  canvas.focus({ preventScroll: true });
  flight++;
  if (morph) { morph.began = -1e9; frame(); }
  if (hop !== null) { hop = null; soft.jump(); gpu.figure.comb(); ask('pose'); frame(); }
  const a = action = { id: e.pointerId, x: e.offsetX, y: e.offsetY, startX: e.offsetX, startY: e.offsetY, began: performance.now(), touch: e.pointerType === 'touch' };
  if (e.button === 1 || (e.button === 2 && e.shiftKey)) { a.pan = true; return; }
  if (e.button === 2) { a.turn = true; return; }
  if (tool === 'look') { a.turn = true; return; }
  const found = await under(a.x, a.y);
  if (a.over || a.turn) return;
  if (found && a.touch && tool === 'shape' && !inSuit(found.spot)) {
    // A finger that swipes turns the figure; one that rests for a moment takes hold of the skin.
    hover = found; ask('view');
    await new Promise((go) => { setTimeout(go, Math.max(0, 260 - performance.now() + a.began)); });
    if (a.over || a.turn) return;
  }
  if (!found) {
    a.turn = true;
    orbit(a.x - a.startX, a.y - a.startY);
  } else if (tool === 'shape' && inSuit(found.spot)) { a.turn = true; if (!a.touch) say('Use the sliders for the parts under the suit.'); else orbit(a.x - a.startX, a.y - a.startY); }
  else if (tool !== 'softness') beginPull(a, found);
  else if (brush.does !== 'grab') beginPaint(a, found, e.ctrlKey || brush.does === 'erase');
  else if (inSuit(found.spot)) { a.turn = true; say('Parts under the suit move by themselves. Try Hop.'); }
  else if (found.spot.reduce((s, [v, share]) => s + share * state.softness[v], 0) > 6) beginGrab(a, found);
  else { a.turn = true; say('This part is firm. Paint it first.'); }
});
function orbit(dx, dy) {
  camera.yaw -= dx * 0.008;
  camera.pitch = Math.max(-1.5, Math.min(1.5, camera.pitch + dy * 0.006));
  ask('view');
}
canvas.addEventListener('pointermove', (e) => {
  const x = e.offsetX, y = e.offsetY, a = action;
  if (fingers.has(e.pointerId)) Object.assign(fingers.get(e.pointerId), { x, y });
  if (a?.two) { if (fingers.size === 2) spread(); return; }
  Object.assign(pointer, { x, y, inside: true });
  if (!a) { refreshHover(); return; }
  if (e.pointerId !== a.id) return;
  const dx = x - a.x, dy = y - a.y;
  a.x = x; a.y = y;
  if (a.touch && tool === 'shape' && !a.pull && !a.turn && Math.hypot(x - a.startX, y - a.startY) > 7) { a.turn = true; hover = null; orbit(x - a.startX, y - a.startY); return; }
  if (a.turn) orbit(dx, dy);
  else if (a.pan) {
    const { right, up } = axes(), k = perPixel(camera.target);
    camera.target = add(camera.target, add(scale(right, -dx * k), scale(up, dy * k)));
    ask('view');
  } else if (a.pull) { a.stale = true; ask('view'); }
  else if (a.paint) paintOn(a);
  else if (a.grab) {
    const [right, up] = a.facing;
    soft.drag(add(scale(right, (a.x - a.startX) * a.scale), scale(up, (a.startY - a.y) * a.scale)));
    ask('view');
  }
});
function lifted(e, keep) {
  if (fingers.delete(e.pointerId)) {
    pointer.inside = false;
    if (action?.two) {
      if (fingers.size > 1) { action.two = pair(); return; }
      // The finger that stays goes on turning.
      const [rest] = fingers;
      action = rest ? { id: rest[0], x: rest[1].x, y: rest[1].y, turn: true, touch: true } : null;
      return;
    }
  }
  if (action?.id === e.pointerId) { action.over = true; endPull(keep); }
}
canvas.addEventListener('pointerup', (e) => lifted(e, true));
canvas.addEventListener('pointercancel', (e) => lifted(e, false));
canvas.addEventListener('pointerleave', () => { pointer.inside = false; if (!action) refreshHover(); });

canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  if (!gpu) return;
  flight++;
  const notch = (e.deltaY || e.deltaX) * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
  if ((e.shiftKey || action?.pull || action?.paint) && tool !== 'pose') {
    radius = Math.max(12, Math.min(900, radius * Math.exp(-notch * 0.0011)));
    if (action?.pull) { action.reach = radius * action.scale; action.pull.prepare(action.reach); if (action.moved) action.stale = true; }
    ask('view');
    return;
  }
  if (action?.pull || action?.grab) return;
  const k = Math.max(0.12 / camera.distance, Math.min(40 / camera.distance, Math.exp(notch * 0.0013)));
  // What is under the pointer stays under it.
  const about = hover ? hover.at : camera.target;
  camera.target = add(about, scale(sub(camera.target, about), k));
  camera.distance *= k;
  ask('view');
}, { passive: false });

addEventListener('keydown', (e) => {
  if (!gpu || e.target.matches?.('[type=number]')) return;  // numbers are being typed
  const key = e.key.toLowerCase();
  if (e.ctrlKey || e.metaKey) {
    if (key === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    if (key === 'y') { e.preventDefault(); redo(); }
    if (key === 's') { e.preventDefault(); save(); }
    return;
  }
  if (key === 'escape' && action) { action.over = true; endPull(false); }
  if (action) return;
  if (key === '1') choose('shape'); if (key === '2') choose('pose'); if (key === '3') choose('softness');
  if (key === 'h') jumpUp();
  if (key === 'f') view('face'); if (key === 'b') view('body');
});

// Tools, history, files -----------------------------------------------------

function choose(name) {
  tool = name;
  document.querySelectorAll('[data-tool]').forEach((b) => { const on = b.dataset.tool === name; b.setAttribute('aria-checked', on); b.tabIndex = on ? 0 : -1; });
  $('#about').textContent = hands?.about(name) || TOOLS[name].about;
  $('#both input').checked = TOOLS[name].both;
  $('#reset').textContent = TOOLS[name].reset;
  hover = null;
  $('#soft').hidden = name !== 'softness';
  hands?.chosen(name);
  buttons();
  ask('view');
  refreshHover();
}
const FEELS = ['give', 'bust', 'weight'];  // the sliders for how everything painted feels, by the name of their number in the state
function buttons() {
  for (const id of FEELS) {
    $(`#${id}`).value = Math.round(state[id] * 100);
    $(`output[for=${id}]`).value = `${$(`#${id}`).value}%`;
  }
  $('#undo').disabled = !past.length;
  $('#redo').disabled = !future.length;
  $('#reset').disabled = tool === 'shape' ? isShape(origin) : !state[TOOLS[tool].kind].some((v) => v);
  panel.show(state);
  hands?.draw();
}
function restore(next) {
  const painted = next.softness !== state.softness || FEELS.some((id) => next[id] !== state[id]);
  state = next; morph = null; hop = null;
  soft.jump(); gpu.figure.comb();
  if (painted) touch();
  buttons(); remember(); ask('form', 'view'); refreshHover();
}
function undo() { if (past.length && !action) { future.push(state); step(past.pop()); } }
function redo() { if (future.length && !action) { past.push(state); step(future.pop()); } }
function step(next) { if (morph) passing(1); camera.target = add(camera.target, follow(state, next)); restore(next); }
// Close up, the view stays with the part it shows, however tall the body gets.
function follow(from, to) {
  if (camera.distance > 1.6) return [0, 0, 0];
  const a = model.skeleton(from).places, b = model.skeleton(to).places;
  const near = a.map((p) => norm(sub(p, camera.target))), j = near.indexOf(Math.min(...near));
  return sub(b[j], a[j]);
}
function change(next) { past.push(state); future = []; restore(next); }

// Shapes are { identity, sculpted }: the sliders, and what was pulled by hand.
const isShape = (s) => !!s.identity && (s.sculpted ?? null) === state.sculpted && s.identity.every((v, i) => v === state.identity[i]);

// The current pose with another shape, standing on the same ground.
function reshaped({ identity, sculpted = null, softness, give }) {
  const old = state, low = soleHeight(), next = copy(state);
  next.identity.set(identity); next.sculpted = sculpted;
  if (softness) { next.softness = softness; next.give = give; }
  state = next; next.translation[1] -= soleHeight() - low; state = old;
  return next;
}
function reset() {
  const { kind } = TOOLS[tool];
  if (tool === 'shape') return become(origin);
  const next = copy(state);
  if (tool === 'softness') { next.softness = model.firm; return change(next); }
  next[kind].fill(0);
  if (tool === 'pose') next.translation = [0, 0, 0];
  change(next);
}

function jumpUp() {
  if (action || morph || hop !== null) return;
  hop = performance.now(); hover = null;
  ask('pose');
}

// The sliders. While one moves the figure follows at once; letting go makes it one step to undo.
function slider(i, value) {
  if (action || !gpu) return;
  if (morph) { passing(1); morph = null; }
  held ??= state;
  const identity = Float64Array.from(state.identity), before = state;
  identity[i] = value;
  state = reshaped({ identity, sculpted: state.sculpted });
  camera.target = add(camera.target, follow(before, state));
  panel.show(state); hands?.draw(); hover = null;
  ask('form', 'view');
}
function sliderDone() {
  if (!held) return;
  if (held.hair !== state.hair || held.skin !== state.skin || held.eyes !== state.eyes || held.identity.some((v, i) => v !== state.identity[i])) { past.push(held); if (past.length > 200) past.shift(); future = []; remember(); }
  held = null;
  buttons(); refreshHover();
}
// How firmly hair keeps its style; letting go shows it with a hop.
function stiffen(value) {
  if (action || !gpu) return;
  if (morph) { passing(1); morph = null; }
  held ??= state;
  state = { ...copy(state), hair: value };
  panel.show(state); hands?.draw(); ask('view');
}
// Skin, eyes and hair as the figure has them. The sliders start at how Alex looks everywhere.
function dress() {
  const { drawn } = gpu.figure, [tan, red, shine, pores] = state.skin, key = [state.skin, state.eyes, state.hair].join();
  if (key === dress.last) return;
  dress.last = key;
  drawn.look({ tone: Math.max(0, Math.min(1, drawn.tone + 0.2 * tan)), oil: 0.35 * shine, pores, iris: state.eyes });
  drawn.values({ blood: red });
  drawn.hair?.look({ stiffness: state.hair });
}
// How the skin looks. i: which of browner, redder, shine, pores; 4 is the colour of the eyes.
function paintSkin(i, value) {
  if (action || !gpu) return;
  if (morph) { passing(1); morph = null; }
  held ??= state;
  state = { ...copy(state), ...(i === 4 ? { eyes: value } : { skin: state.skin.map((v, k) => k === i ? value : v) }) };
  panel.show(state); hands?.draw(); ask('view');
}
function size(name, goal) {
  const [i, value] = model.reach(state, name, model.meta.sizes.find((s) => s[0] === name)[2], goal);
  if (!Number.isFinite(value)) return panel.show(state);
  const { low, high, name: label } = model.meta.sliders[i];
  if (value < low || value > high) say(`That is as far as ${label} goes.`);
  slider(i, Math.min(high, Math.max(low, value))); sliderDone();
}

// The figure grows from what it is into what it will be.
function become(shape) {
  if (action || !shape.identity || isShape(shape)) return;
  const next = reshaped(shape), from = morph ? passing() : state, shift = follow(from, next);
  change(next);
  morph = { from, shift, began: performance.now(), done: 0 };
  ask('form');
}
function passing(t = calm.matches ? 1 : Math.min(1, (performance.now() - morph.began) / 450)) {
  const s = t * t * (3 - 2 * t);
  camera.target = add(camera.target, scale(morph.shift, s - morph.done));
  morph.done = s;
  const mix = (a, b) => a.map((v, i) => v + (b[i] - v) * s);
  const a = morph.from.sculpted, b = state.sculpted;
  const sculpted = a === b || s === 1 ? b : Float32Array.from(a || b, (_, i) => (a ? a[i] * (1 - s) : 0) + (b ? b[i] * s : 0));
  return { ...state, sculpted, identity: mix(morph.from.identity, state.identity), translation: mix(morph.from.translation, state.translation) };
}
const text64 = (bytes) => { let s = ''; for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192)); return btoa(s); };
const bytes64 = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
const known = new Map();
const written = new WeakMap();  // sculpted shifts never change, so they are written out once
function sculptedText(shift) {
  if (!written.has(shift)) {
    const scale = (shift.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1) / 32767;
    written.set(shift, { sculpted: text64(new Uint8Array(Int16Array.from(shift, (v) => Math.round(v / scale)).buffer)), sculpted_scale: scale });
  }
  return written.get(shift);
}
const pack = (s) => JSON.stringify({ model: 'Alex', sliders: Object.fromEntries(model.meta.sliders.map((q, i) => [q.name, s.identity[i]])), points: model.vertices, rotations: Array.from({ length: model.J }, (_, j) => [...s.rotations.subarray(3 * j, 3 * j + 3)]), translation: s.translation, hair_stiffness: s.hair, skin: s.skin, eyes: s.eyes, ...(s.softness.some((v) => v) && { softness: btoa(Array.from(s.softness, (v) => String.fromCharCode(v)).join('')), overall_softness: s.give, weight: s.weight, bust_softness: s.bust }), ...(s.sculpted && sculptedText(s.sculpted)) });
function unpack(text) {
  const d = JSON.parse(text), fresh = model.neutral();
  const right = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);
  const values = model.meta.sliders.map((q) => d.sliders?.[q.name] ?? 0);
  // Figures from before the new head: what was painted or pulled by hand goes to the same points of the body.
  const before = d.points === model.before_head?.length ? model.before_head : null;
  if (d.model !== 'Alex' || (!before && d.points !== model.vertices) || !right(values, model.sliders) || !right(d.rotations?.flat(), 3 * model.J) || !right(d.translation, 3)) throw new Error('shape');
  fresh.identity.set(values); fresh.rotations.set(d.rotations.flat()); fresh.translation = d.translation;
  const moved = (old, per) => {
    if (!before || old.length !== per * before.length) return old;
    const out = new old.constructor(per * model.vertices);
    before.forEach((to, v) => { if (to >= 0) for (let k = 0; k < per; k++) out[per * to + k] = old[per * v + k]; });
    return out;
  };
  if (d.hair_stiffness >= 0) fresh.hair = d.hair_stiffness;
  if (right(d.skin, 4)) fresh.skin = d.skin;
  if (/^#[0-9a-f]{6}$/i.test(d.eyes)) fresh.eyes = d.eyes === ONCE ? EYES : d.eyes;
  if (d.softness) {
    fresh.softness = moved(Uint8Array.from(atob(d.softness), (c) => c.charCodeAt(0)), 1);
    if (fresh.softness.length !== model.vertices) throw new Error('softness');
    fresh.give = d.overall_softness ?? 1;
    fresh.weight = d.weight ?? 1;
    fresh.bust = d.bust_softness ?? 1;  // files from before this slider keep their look
    if (![fresh.give, fresh.weight, fresh.bust].every((v) => Number.isFinite(v) && v >= 0)) throw new Error('softness');
  }
  if (d.sculpted) {
    const shift = moved(new Int16Array(bytes64(d.sculpted).buffer), 3);
    if (shift.length !== 3 * model.vertices || !(d.sculpted_scale > 0 && d.sculpted_scale < 1)) throw new Error('sculpted');
    // The same shifts are the same array, so that Reset knows its shape again.
    if (!known.has(d.sculpted)) known.set(d.sculpted, Float32Array.from(shift, (v) => v * d.sculpted_scale));
    fresh.sculpted = known.get(d.sculpted);
    if (!before) written.set(fresh.sculpted, { sculpted: d.sculpted, sculpted_scale: d.sculpted_scale });
  }
  return fresh;
}
function remember() { try { localStorage.setItem('alex_figure', pack(state)); } catch { /* private window: nothing is kept */ } }

async function download(name, parts, type) {
  const file = hands && new File(parts, name, { type });
  if (file && navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file] }); return; } catch (error) { if (error.name === 'AbortError') return; /* else as on other computers */ }
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob(parts, { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1e4);
}
function save() { download('figure.json', [pack(state)], 'application/json'); }
async function exportObj() {
  // The points and faces in the order of the file.
  const p = await gpu.surface(), q = model.faces, lines = ['# Alex, metres, y up\no figure\n'];
  for (const v of model.first) lines.push(`v ${p[3 * v].toFixed(6)} ${p[3 * v + 1].toFixed(6)} ${p[3 * v + 2].toFixed(6)}\n`);
  for (let i = 0; i < q.length; i += 4) if (!model.old_hair?.[i / 4]) lines.push(`f ${Array.from(q.subarray(i, i + 4)).filter((v) => v >= 0).map((v) => v + 1).join(' ')}\n`);
  const hair = await gpu.strands(14000);
  if (hair) {  // strands as lines
    const { points: s, along: n } = hair, first = model.first.length + 1;
    lines.push('o hair\n');
    for (let i = 0; i < s.length; i += 3) lines.push(`v ${s[i].toFixed(5)} ${s[i + 1].toFixed(5)} ${s[i + 2].toFixed(5)}\n`);
    for (let i = 0; i < s.length / 3; i += n) lines.push(`l ${Array.from({ length: n }, (_, k) => first + i + k).join(' ')}\n`);
  }
  download('figure.obj', lines, 'text/plain');
}

let hush;
function say(text) {
  notice.className = 'brief'; notice.innerHTML = '<b></b>'; notice.firstChild.textContent = text; notice.hidden = false;
  clearTimeout(hush); hush = setTimeout(() => { notice.hidden = true; }, 3500);
}
function stop(title, ...lines) {
  notice.className = ''; notice.hidden = false; notice.innerHTML = '';
  const b = document.createElement('b'); b.textContent = title; notice.append(b);
  for (const line of lines) { const p = document.createElement('p'); p.innerHTML = line; notice.append(p); }
}

// A page that closes in the middle of drawing can take Firefox down with it, so finish first.
addEventListener('pagehide', () => { const last = gpu; gpu = null; last?.device.destroy(); });
addEventListener('pageshow', (e) => { if (e.persisted) location.reload(); });
$('#undo').onclick = undo; $('#redo').onclick = redo; $('#reset').onclick = reset;
$('#save').onclick = save; $('#export').onclick = exportObj; $('#open').onclick = () => $('#file input').click();
$('#file input').onchange = async (e) => {
  const [file] = e.target.files; e.target.value = '';
  if (!file) return;
  try { change(unpack(await file.text())); } catch { say(`${file.name} is not a figure saved here.`); }
};
$('#both input').onchange = (e) => { TOOLS[tool].both = e.target.checked; ask('view'); };
document.querySelectorAll('[data-tool]').forEach((b, i, all) => {
  b.onclick = () => choose(b.dataset.tool);
  b.onkeydown = (e) => { const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); const n = all[(i + d + all.length) % all.length]; choose(n.dataset.tool); n.focus(); } };
});
$('#soft').onchange = (e) => { if (e.target.name === 'does') { brush.does = e.target.value; $('#brush').hidden = brush.does !== 'paint'; ask('view'); } };
$('#strength').oninput = (e) => { brush.strength = e.target.value / 100; $('output[for=strength]').value = `${e.target.value}%`; };
// Acts on everything painted at once; letting go shows it with a hop.
let settled = null;
for (const id of FEELS) $(`#${id}`).oninput = (e) => {
  settled ??= copy(state);
  state[id] = e.target.value / 100;
  $(`output[for=${id}]`).value = `${e.target.value}%`;
  feel(); ask('view');
};
for (const id of FEELS) $(`#${id}`).onchange = () => {
  if (settled && FEELS.some((q) => settled[q] !== state[q])) { past.push(settled); future = []; remember(); buttons(); }
  settled = null;
  if (state.softness.some((v) => v)) jumpUp();
};
$('#usual').onclick = () => { if (!action) change({ ...copy(state), softness: model.soft_usual }); };
$('#hop').onclick = jumpUp;
document.querySelectorAll('[data-look]').forEach((b) => { b.onclick = () => view(b.dataset.look); });

// Start ---------------------------------------------------------------------

async function start() {
  if (!navigator.gpu) {
    if (isTouch) return stop('This browser cannot draw the figure yet', 'It takes WebGPU. On an iPhone or iPad that means iOS or iPadOS 26 or later, in Safari.');
    stop('This browser has WebGPU switched off', 'In Firefox, open <code>about:config</code>, set <code>dom.webgpu.enabled</code> to true, and reload this page.', 'Chrome, Edge and Safari 26 or later have it on.');
    return;
  }
  const coming = loadFigure(); coming.catch(() => {});  // asked for at once; whether it came shows below
  model = await loadModel((done) => notice.style.setProperty('--done', `${done * 100}%`));
  state = model.sent();
  origin = { identity: Float64Array.from(state.identity), sculpted: state.sculpted };
  try {
    // The figure from last time, unless a newer body was sent; the older figure is then put aside.
    const kept = localStorage.getItem('alex_figure'), before = localStorage.getItem('alex_body'), { body } = model.meta;
    if (kept && before && before !== body) localStorage.setItem('alex_before', kept);
    else if (kept) state = unpack(kept);
    localStorage.setItem('alex_body', body);
  } catch (error) { console.error(error); /* go on with the body it starts with */ }
  try {
    gpu = await createGpu(canvas, model, coming, (why) => { gpu = null; stop('The graphics card stopped responding', 'Reload the page to go on. Your figure is kept.', why); });
  } catch (error) {
    console.error(error);
    if (!await coming.then(() => true, () => false)) return stop('Alex could not be loaded', 'Check the connection and reload.');
    stop('The graphics card cannot be reached', 'WebGPU is on, but no graphics card answered. Close other tabs and reload.');
    return;
  }
  soft = new Soft(model);
  touch();
  const fit = () => {
    const k = Math.min(devicePixelRatio, 2);
    gpu?.resize(Math.max(1, Math.round(canvas.clientWidth * k)), Math.max(1, Math.round(canvas.clientHeight * k)));
    ask('view');
  };
  new ResizeObserver(fit).observe(canvas);
  fit();
  panel = new Panel($('#body'), model, { slide: slider, done: sliderDone, skin: paintSkin, stiffen, stiffened: () => { sliderDone(); jumpUp(); }, reach: size, reset: () => become({ identity: new Float64Array(model.sliders), sculpted: state.sculpted }) });
  buttons();
  notice.hidden = true;
  if (!isTouch) for (const id of ['#tools', '#file', '#look', '#body']) $(id).hidden = false;
  if (isTouch) {
    hands = new Touch({ model, panel, room, choose, view, say, ask, undo, redo, size, get state() { return state; }, get radius() { return radius; }, set radius(v) { radius = v; } });
  }
  choose('shape');
  // For checks from the console.
  window.editor = { become, unpack, slider, sliderDone, size, stiffen, paintSkin, pack, soft, brush, seenAt, touch, model, gpu, camera, frame, get state() { return state; }, set state(s) { state = s; ask('form', 'view'); }, get action() { return action; }, get hover() { return hover; }, choose, view, ask, toScreen, whereIs, unpack };
}
start().catch((error) => { console.error(error); stop('The editor could not start', error.message); });
