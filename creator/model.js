// Alex: loading, its sliders, its sizes, and the parts of it that
// dragging needs on the processor (single points and the skeleton). The whole surface is
// worked out on the graphics card, see gpu.js.

// The skin as it is: browner, redder, shine, pores.
export const PLAIN = Object.freeze([0, 0, 1, 1]);
export const EYES = '#5f4330';
const TYPES = { float32: Float32Array, uint32: Uint32Array, int32: Int32Array, uint16: Uint16Array, int16: Int16Array, uint8: Uint8Array };

export async function loadModel(progress) {
  const meta = await (await fetch('data/alex.json', { cache: 'no-cache' })).json();
  const response = await fetch(`data/alex.bin?${encodeURIComponent(meta.made)}`);
  if (!response.ok) throw new Error('The model file did not arrive. Reload the page.');
  const bytes = new Uint8Array(meta.bytes);
  const reader = response.body.getReader();
  for (let at = 0; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes.set(value, at);
    at += value.length;
    progress(at / meta.bytes);
  }
  const model = new Model(meta, bytes.buffer);
  if (meta.skin) model.skin = Object.fromEntries(await Promise.all(Object.entries(meta.skin).map(async ([name, file]) => [name, await dots(file)])));
  return model;
}
// The dots of a picture file, exactly as they are in it.
async function dots(file) {
  const answer = await fetch(file);
  if (!answer.ok) throw new Error(`${file} is missing.`);
  const image = await createImageBitmap(await answer.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const paper = new OffscreenCanvas(image.width, image.height).getContext('2d', { willReadFrequently: true });
  paper.drawImage(image, 0, 0);
  return paper.getImageData(0, 0, image.width, image.height);
}

// 3x3 matrices are arrays of nine numbers, row by row.
export const mul = (a, b) => {
  const m = new Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) m[3 * r + c] = a[3 * r] * b[c] + a[3 * r + 1] * b[3 + c] + a[3 * r + 2] * b[6 + c];
  return m;
};
export const flip = (a) => [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
export const turn = (m, v) => [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => Math.hypot(a[0], a[1], a[2]);
export const unit = (a) => scale(a, 1 / (norm(a) || 1));

export function rotation(r) {
  const angle = Math.hypot(r[0], r[1], r[2]);
  const s = angle > 1e-6 ? Math.sin(angle) / angle : 1, c = angle > 1e-6 ? (1 - Math.cos(angle)) / (angle * angle) : 0.5;
  const [x, y, z] = r;
  return [1 - c * (y * y + z * z), c * x * y - s * z, c * x * z + s * y, c * x * y + s * z, 1 - c * (x * x + z * z), c * y * z - s * x, c * x * z - s * y, c * y * z + s * x, 1 - c * (x * x + y * y)];
}

export function axisAngle(m) {
  // By way of a quaternion, which stays accurate up to a half turn.
  const t = m[0] + m[4] + m[8];
  let q;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; q = [(m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s, s / 4]; }
  else if (m[0] > m[4] && m[0] > m[8]) { const s = Math.sqrt(1 + m[0] - m[4] - m[8]) * 2; q = [s / 4, (m[1] + m[3]) / s, (m[2] + m[6]) / s, (m[7] - m[5]) / s]; }
  else if (m[4] > m[8]) { const s = Math.sqrt(1 + m[4] - m[0] - m[8]) * 2; q = [(m[1] + m[3]) / s, s / 4, (m[5] + m[7]) / s, (m[2] - m[6]) / s]; }
  else { const s = Math.sqrt(1 + m[8] - m[0] - m[4]) * 2; q = [(m[2] + m[6]) / s, (m[5] + m[7]) / s, s / 4, (m[3] - m[1]) / s]; }
  if (q[3] < 0) q = q.map((v) => -v);
  const n = Math.hypot(q[0], q[1], q[2]);
  const k = n > 1e-9 ? 2 * Math.atan2(n, q[3]) / n : 2;
  return [q[0] * k, q[1] * k, q[2] * k];
}

// How long a tape lies round the points where the edges cross a level: their convex outline.
function tape(p, edges, level) {
  const at = [];
  for (let e = 0; e < edges.length; e += 2) {
    const a = 3 * edges[e], b = 3 * edges[e + 1], da = p[a + 1] - level, db = p[b + 1] - level;
    if (da < 0 === db < 0) continue;
    const t = da / (da - db);
    at.push([p[a] + (p[b] - p[a]) * t, p[a + 2] + (p[b + 2] - p[a + 2]) * t]);
  }
  if (at.length < 3) return 0;
  at.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (list) => {
    const h = [];
    for (const q of list) {
      while (h.length > 1) { const [a, b] = [h[h.length - 2], h[h.length - 1]]; if ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) > 0) break; h.pop(); }
      h.push(q);
    }
    return h.slice(0, -1);
  };
  const round = [...half(at), ...half(at.reverse())];
  return round.reduce((s, q, i) => { const n = round[(i + 1) % round.length]; return s + Math.hypot(n[0] - q[0], n[1] - q[1]); }, 0);
}

const BALL = .0161;  // metres; the same in skin.js

export class Model {
  constructor(meta, buffer) {
    Object.assign(this, { meta, vertices: meta.vertices, parents: meta.parents, names: meta.joint_names });
    for (const [name, a] of Object.entries(meta.arrays)) {
      const length = a.shape.reduce((x, y) => x * y, 1);
      this[name] = new TYPES[a.type](buffer, a.offset, length);
    }
    this.blocks = meta.blocks.map((b) => {
      const local = new Int32Array(this.vertices).fill(-1);
      this[b.name + '_vertices'].forEach((v, i) => { local[v] = i; });
      return { ...b, local, data: this[b.name], scales: this[b.name + '_scale'] };
    });
    this.J = this.parents.length;
    this.D = this.rig_follows.length;
    this.frames = this.parents.map((_, j) => Array.from(this.orientations.subarray(9 * j, 9 * j + 9)));
    this.sliders = meta.sliders.length;
    this.firm = new Uint8Array(this.vertices);  // softness of a body without soft parts
    this.descends = this.parents.map((_, a) => this.parents.map((_, j) => {  // descends[a][j]: a carries j
      while (j > a) j = this.parents[j];
      return j === a;
    }));
  }

  neutral() {
    return { identity: new Float64Array(this.sliders), rotations: new Float64Array(this.J * 3), translation: [0, 0, 0], softness: this.firm, give: 1, weight: 1, bust: 1, muscles: 1, flex: 0, sculpted: null, hair: this.meta.hair?.stiffness ?? 0, skin: PLAIN, eyes: EYES };
  }

  // The body as Alex has it.
  sent() {
    this.sent_sculpting ??= null;
    return { ...this.neutral(), identity: Float64Array.from(this.meta.sliders, (s) => s.value), softness: this.soft_usual, give: this.meta.overall_softness, sculpted: this.sent_sculpting };
  }

  // Every point before posing: the body plus every slider, plus what was shaped by hand.
  standing(state) {
    const n = this.vertices, out = new Float64Array(3 * n), { points } = this;
    for (let v = 0; v < n; v++) for (let k = 0; k < 3; k++) out[3 * v + k] = points[4 * v + k] + (state.sculpted ? state.sculpted[3 * v + k] : 0);
    for (const b of this.blocks) for (let c = 0, list = this[b.name + '_vertices']; c < b.count; c++) {
      const s = state.identity[b.start + c] * b.scales[c] / 32767;
      if (s) for (let i = 0; i < list.length; i++) { const at = 3 * (i * b.stride + c), to = 3 * list[i]; out[to] += s * b.data[at]; out[to + 1] += s * b.data[at + 1]; out[to + 2] += s * b.data[at + 2]; }
    }
    if (this.meta.eyes) {
      const balls = this.balls(state), p = [0, 0, 0];
      for (let v = 0; v < n; v++) if (this.lids[v]) { for (let k = 0; k < 3; k++) p[k] = out[3 * v + k]; this.overBall(p, this.lids[v], balls); out.set(p, 3 * v); }
    }
    return out;
  }

  // The middles of the eyes, as far as the body has carried them.
  balls(state) {
    return (this.meta.eyes ?? []).map(({ middle, point }) => {
      const at = [...middle], b = this.blocks[0], row = b.local[point];
      if (row >= 0) for (let c = 0; c < b.count; c++) { const s = state.identity[b.start + c] * b.scales[c] / 32767; if (s) for (let k = 0; k < 3; k++) at[k] += s * b.data[3 * (row * b.stride + c) + k]; }
      return at;
    });
  }
  // Lids slide over the ball of the eye and never sink into it.
  overBall(p, lid, balls) {
    const m = balls[p[0] < 0 ? 1 : 0], d = sub(p, m), far = norm(d), need = BALL + lid / 255e3;
    if (far < need && far > 1e-9) for (let k = 0; k < 3; k++) p[k] = m[k] + d[k] / far * need;
  }
  // Where the eyes look, and how far the mouth is open: 0 shut, 1 wide.
  gaze(state) {
    this.watch ??= ['Look sideways', 'Look up', 'Mouth open', 'Big smile', 'Surprise', 'Snarl'].map((name) => this.meta.sliders.findIndex((s) => s.name === name));
    const [x, y, ...open] = this.watch.map((i) => i < 0 ? 0 : state.identity[i]);
    return [Math.max(-1.6, Math.min(1.6, x)) * .5, Math.max(-1.6, Math.min(1.6, y)) * .36, Math.max(0, Math.min(1, 1.4 * open[0] + .6 * (open[1] + open[2] + open[3]))), 0];
  }

  // Sizes in cm: a tape round the suit or the skin at one level.
  measure(state, p = this.standing(state)) {
    const out = {};
    for (const [name] of this.meta.sizes) {
      if (name === 'height') {
        let low = Infinity, high = -Infinity;
        for (let i = 1; i < p.length; i += 3) { low = Math.min(low, p[i]); high = Math.max(high, p[i]); }
        out[name] = 100 * (high - low);
      } else out[name] = 100 * tape(p, this['tape_' + name], p[3 * this.meta.carriers[name] + 1]);
    }
    return out;
  }

  // The value of one slider at which the tape shows the goal.
  reach(state, name, slider, goal) {
    const i = this.meta.sliders.findIndex((s) => s.name === slider);
    const off = (value) => { const identity = Float64Array.from(state.identity); identity[i] = value; return this.measure({ ...state, identity })[name] - goal; };
    let a = state.identity[i], b = a + .5, fa = off(a), fb = off(b);
    for (let round = 0; round < 20 && Math.abs(fb) > .005 && Math.abs(fb - fa) > 1e-9; round++) { const c = b - fb * (b - a) / (fb - fa); a = b; fa = fb; b = c; fb = off(b); }
    return [i, b];
  }

  // One vertex before posing.
  restPoint(v, state) {
    const p = [this.points[4 * v], this.points[4 * v + 1], this.points[4 * v + 2]];
    // What was shaped by hand elsewhere and no parameter can express: a shift per vertex.
    if (state.sculpted) for (let k = 0; k < 3; k++) p[k] += state.sculpted[3 * v + k];
    for (const kind of ['identity']) {
      const values = state[kind];
      for (const b of this.blocks) {
        const row = b.kind === kind ? b.local[v] : -1;
        if (row < 0) continue;
        const at = row * b.stride * 3;
        for (let c = 0; c < b.count; c++) {
          const k = values[b.start + c] * b.scales[c] / 32767;
          if (k) { p[0] += k * b.data[at + 3 * c]; p[1] += k * b.data[at + 3 * c + 1]; p[2] += k * b.data[at + 3 * c + 2]; }
        }
      }
    }
    if (this.meta.eyes && this.lids[v]) this.overBall(p, this.lids[v], this.balls(state));
    return p;
  }

  restJoints(state) {
    const out = Float64Array.from(this.joints);
    const n = this.J * 3;
    state.identity.forEach((value, i) => {
      if (value) for (let k = 0; k < n; k++) out[k] += value * this.joint_basis[i * n + k];
    });
    return out;
  }

  // World rotation and position of every joint.
  skeleton(state, joints = this.restJoints(state)) {
    const turns = [], places = [];
    for (let j = 0; j < this.J; j++) {
      const f = this.frames[j], r = state.rotations.subarray(3 * j, 3 * j + 3);
      const own = r[0] || r[1] || r[2] ? mul(mul(f, rotation(r)), flip(f)) : null;
      const at = [joints[3 * j], joints[3 * j + 1], joints[3 * j + 2]];
      const p = this.parents[j];
      if (p < 0) { turns.push(own || [1, 0, 0, 0, 1, 0, 0, 0, 1]); places.push(add(at, state.translation)); continue; }
      turns.push(own ? mul(turns[p], own) : turns[p]);
      places.push(add(places[p], turn(turns[p], sub(at, [joints[3 * p], joints[3 * p + 1], joints[3 * p + 2]]))));
    }
    return { joints, turns, places };
  }

  // Rotation of each of the skinning bones: the joints, plus any helpers that spread
  // the twist of a limb along its length.
  boneTurns(state, bones) {
    const out = [];
    for (let d = 0; d < this.D; d++) {
      const c = this.rig_follows[d], k = this.rig_driver[d];
      if (k < 0) { out.push(bones.turns[c]); continue; }
      const fc = this.frames[c], fk = this.frames[k];
      const axis = [fc[2], fc[5], fc[8]];
      const r = turn(fk, state.rotations.subarray(3 * k, 3 * k + 3));
      const h = 0.5 * norm(r);
      const along = (h > 1e-6 ? 0.5 * Math.sin(h) / h : 0.5) * dot(r, axis);
      const twist = 2 * Math.atan2(along, Math.cos(h)) * (this.rig_fraction[d] - (k === c ? 1 : 0));
      out.push(twist ? mul(bones.turns[c], rotation(scale(axis, twist))) : bones.turns[c]);
    }
    return out;
  }

  // Matrices of 3 rows by 4, for the graphics card.
  boneMatrices(state, out) {
    const bones = this.skeleton(state);
    const turns = this.boneTurns(state, bones);
    for (let d = 0; d < this.D; d++) {
      const c = this.rig_follows[d], m = turns[d];
      const t = sub(bones.places[c], turn(m, bones.joints.subarray(3 * c, 3 * c + 3)));
      for (let r = 0; r < 3; r++) { out[12 * d + 4 * r] = m[3 * r]; out[12 * d + 4 * r + 1] = m[3 * r + 1]; out[12 * d + 4 * r + 2] = m[3 * r + 2]; out[12 * d + 4 * r + 3] = t[r]; }
    }
    return bones;
  }

  // Where a spot is after posing, and each bone's part in that.
  posedSpot(spot, rests, state, bones, turns = this.boneTurns(state, bones)) {
    const at = [0, 0, 0], parts = [];
    spot.forEach(([v, share], i) => {
      for (let k = 0; k < 8; k++) {
        const w = share * this.strength[8 * v + k];
        if (!w) continue;
        const d = this.bones[8 * v + k], c = this.rig_follows[d];
        const p = add(bones.places[c], turn(turns[d], sub(rests[i], bones.joints.subarray(3 * c, 3 * c + 3))));
        parts.push([c, w, p, turns[d]]);
        for (let a = 0; a < 3; a++) at[a] += w * p[a];
      }
    });
    return { at, parts };
  }

  // The joint that carries most of a spot.
  jointOf(spot) {
    const sums = new Map();
    for (const [v, share] of spot) for (let k = 0; k < 8; k++) {
      const c = this.rig_follows[this.bones[8 * v + k]];
      sums.set(c, (sums.get(c) || 0) + share * this.strength[8 * v + k]);
    }
    return [...sums].sort((a, b) => b[1] - a[1])[0][0];
  }
}
