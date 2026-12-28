// Soft parts of the body. Some 4,000 points of flesh are spread over the skin. Each hangs
// on the bones under it by a spring, is tied to its neighbours, and lags, sags and wobbles
// when they move. How soft a point is, is painted: at full softness flesh gives 3.4 cm
// under its own weight and swings 2.7 times a second, at half 1 cm and 5 times.
//
// Flesh has weight, more where there is more of it. The body as it was sent has its sag in
// it already, so standing, only what differs from that one shows: flesh that was made
// softer, thicker or heavier hangs lower. Made lighter it lifts; made firmer it keeps its shape.

import { mul, flip, turn, rotation, axisAngle, add, sub, scale, dot, cross, unit, norm } from './model.js';

const STEP = 1 / 240;            // seconds
const GRAVITY = 9.81;
const LAG = 0.015;               // seconds; how thick the flesh is, which calms it
const SPREAD = 0.35;             // m2/s2; how strongly neighbours drag each other along
// The stiffest springs that this step can follow: LAG and STEP allow 28,000 in all.
const STIFFEST = 9000, TIED = 6000, GRIP = 6000;
const THICK = 0.06;              // metres of flesh under the skin that weigh as much as they did
const LIGHTEST = 0.15;           // of the usual weight; lighter flesh would need shorter steps
const CALM = 0.13;               // least damping, or very loose flesh would swing for ever
// How far skin gives between two neighbours, in parts of their distance. Squeezed all the
// way it would fold over itself.
const SQUEEZE = 0.4, STRETCH = 0.7;
// How far flesh can get from its bone at all: 11 cm at full softness, 16 at most.
const stiffness = (s) => GRAVITY / (0.0011 + 0.033 * s * s);
const rise = (from, to, x) => { const t = Math.max(0, Math.min(1, (x - from) / (to - from))); return t * t * (3 - 2 * t); };
const furthest = (s) => s < 1 ? 0.02 + 0.09 * s : 0.11 + 0.05 * (1 - Math.exp(1.2 * (1 - s)));

export class Soft {
  constructor(model) {
    this.model = model;
    const n = this.count = model.soft_nodes.length;
    this.softness = new Float32Array(n);       // painted on each point, 0 to 1
    this.give = new Float32Array(n);           // the same times how soft the whole body is
    this.offset = new Float64Array(3 * n);     // from where the bones would have it
    this.last = new Float64Array(3 * n);       // the offset one picture ago
    this.speed = new Float64Array(3 * n);      // in the room
    this.felt = new Float64Array(3 * n);       // offset, and where it is about to go
    this.at = new Float64Array(3 * n);         // where the bones have it
    this.before = new Float64Array(3 * n);     // the same, one picture ago
    this.out = new Float32Array(4 * n);        // for the graphics card
    this.normal = new Float64Array(3 * n);
    this.facing = new Float64Array(3);
    this.weight = new Float64Array(3 * n);     // gravity, less that of the standing pose
    this.rest = new Float64Array(3 * n);
    this.known = new Int32Array(n).fill(-1);   // the shape `rest` was worked out for
    this.shape = 0;
    this.heavy = new Float64Array(n).fill(1);  // weight, in parts of that of the body as sent
    this.hold = new Float64Array(n).fill(1);   // how much of it the flesh as sent carries, over that weight
    this.heft = 1;                             // the same for all of it: the Weight slider
    this.weighed = -1;                         // the shape `heavy` was worked out for
    this.first = true;
    this.matrices = new Float32Array(model.D * 12);
    this.active = []; this.placed = [];
    this.awake = this.fresh = false;
    this.still = 0;
    this.held = null;
    const { soft_links: links, soft_shares: shares, soft_starts: starts, soft_near: near, soft_weights: w } = model;
    this.total = new Float64Array(n);
    for (let i = 0; i < links.length; i++) this.total[links[i]] += shares[i];
    // How strongly neighbours are tied, no more than the step can follow.
    const sum = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let e = starts[i]; e < starts[i + 1]; e++) sum[i] += SPREAD * w[e];
    // The body as sent: how soft it is, and where its skin and joints are.
    const sent = model.sent();
    this.own = this.spread(sent.softness).map((s) => s * sent.give ** 0.7);
    this.sentSkin = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) this.sentSkin.set(model.restPoint(model.soft_nodes[i], sent), 3 * i);
    this.sentJoints = model.restJoints(sent);
    this.findBust();
    this.tie = new Float64Array(near.length);
    for (let i = 0; i < n; i++) for (let e = starts[i]; e < starts[i + 1]; e++) this.tie[e] = SPREAD * w[e] * Math.min(1, TIED / Math.max(sum[i], sum[near[e]]));
  }

  // Which points of flesh belong to the bust, 0 to 1, found on the body as sent: around its foremost point, up to where the
  // chest begins and down to the fold. `high` tells the upper slope from the lower half, `area` how much skin a point carries, and
  // `faces` that skin with the way it faces: moved by u, a point adds faces times u to the volume.
  findBust() {
    const { model, sentSkin: x, count: n } = this;
    let apex = 0;
    for (let i = 1; i < n; i++) if (x[3 * i + 1] > 1.1 && x[3 * i + 1] < 1.4 && Math.abs(x[3 * i]) < 0.2 && x[3 * i + 2] > x[3 * apex + 2]) apex = i;
    const y = x[3 * apex + 1], z = x[3 * apex + 2];
    this.bust = new Float64Array(n); this.high = new Float64Array(n); this.area = new Float64Array(n); this.faces = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) {
      const up = x[3 * i + 1] - y;
      this.bust[i] = rise(-0.15, -0.09, x[3 * i + 2] - z) * rise(-0.16, -0.11, up) * (1 - rise(0.06, 0.15, up)) * (1 - rise(0.17, 0.21, Math.abs(x[3 * i])));
      this.high[i] = rise(-0.05, 0.05, up);
    }
    const { triangles: t, soft_links: links, soft_shares: shares } = model, sent = model.sent(), skin = model.standing(sent), painted = sent.softness;
    for (const d of model.meta.draws) for (let k = d.first; k < d.first + d.count; k += 3) {
      const at = [0, 1, 2].map((c) => [0, 1, 2].map((a) => skin[3 * t[k + c] + a]));
      if (at[0][1] < y - 0.25 || at[0][1] > y + 0.25) continue;
      const faces = scale(cross(sub(at[1], at[0]), sub(at[2], at[0])), 1 / 6), third = norm(faces);
      for (let c = 0; c < 3; c++) {
        const v = t[k + c];
        let usual = 0;
        for (let e = 8 * v; e < 8 * v + 8; e++) usual += shares[e] / 65535 * painted[model.soft_nodes[links[e]]] / 255;
        const part = Math.min(1, 1.6 * painted[v] / 255 / Math.max(usual, 1e-4));  // the same as in carried()
        for (let e = 8 * v; e < 8 * v + 8; e++) {
          const w = part * shares[e] / 65535, i = links[e];
          this.area[i] += w * third;
          for (let a = 0; a < 3; a++) this.faces[3 * i + a] += w * faces[a];
        }
      }
    }
  }

  // What is painted on the skin, a number from 0 to 255 per vertex, as 0 to 1 per point of flesh.
  spread(painted) {
    const { soft_links: links, soft_shares: shares } = this.model, sum = new Float64Array(this.count);
    for (let v = 0; v < painted.length; v++) {
      if (painted[v]) for (let k = 8 * v; k < 8 * v + 8; k++) sum[links[k]] += shares[k] * painted[v];
    }
    return sum.map((s, i) => s / (255 * this.total[i] || 1));
  }

  // How much flesh is under each point, from how far the shape has moved its skin outwards
  // from the joints. Averaged around, as flesh hangs together. A layer twice as thick weighs
  // twice as much on springs twice as long, so it hangs four times as low.
  weigh(state) {
    const { model, count: n, active, heavy, rest, sentSkin, sentJoints } = this, { soft_starts: starts, soft_near: near } = model;
    const joints = model.restJoints(state), out = new Float64Array(n);
    for (const i of this.placed) {
      const v = model.soft_nodes[i];
      for (let a = 0; a < 3; a++) {
        let by = rest[3 * i + a] - sentSkin[3 * i + a];
        for (let k = 8 * v; k < 8 * v + 8; k++) if (model.strength[k]) { const j = 3 * model.rig_follows[model.bones[k]] + a; by -= model.strength[k] * (joints[j] - sentJoints[j]); }
        out[i] += by * model.soft_normals[3 * v + a];
      }
    }
    for (let round = 0; round < 12; round++) for (const i of active) {
      let sum = out[i], count = 1;
      for (let e = starts[i]; e < starts[i + 1]; e++) { const s = this.softness[near[e]]; sum += s * out[near[e]]; count += s; }
      out[i] = sum / count;
    }
    for (const i of active) heavy[i] = Math.max(0.5, 1 + out[i] / THICK) ** 2;
    this.weighed = this.shape;
  }

  // Takes over what is painted, how soft all of it is, how heavy, and how much softer than that the bust is.
  feel(painted, overall = 1, heft = 1, bust = 1) {
    const { soft_starts: starts, soft_near: near } = this.model;
    this.painted = painted;
    this.heft = heft;
    this.weighed = -1;
    const spread = this.spread(painted);
    this.active = [];
    const placed = new Uint8Array(this.count);
    for (let i = 0; i < this.count; i++) {
      const s = this.softness[i] = spread[i];
      this.give[i] = s * overall ** 0.7 * (1 + (bust - 1) * this.bust[i]);  // so that every step of the slider shows alike
      if (s > 0.01) {
        this.active.push(i);
        placed[i] = 1;
        for (let e = starts[i]; e < starts[i + 1]; e++) placed[near[e]] = 1;
      } else for (let a = 3 * i; a < 3 * i + 3; a++) this.offset[a] = this.speed[a] = this.felt[a] = 0;
    }
    this.placed = [];
    placed.forEach((p, i) => { if (p) this.placed.push(i); });
    // Pairs of neighbours, and how much of a correction the first takes: the softer more.
    const pairs = [], parts = [];
    for (const i of this.active) for (let e = starts[i]; e < starts[i + 1]; e++) {
      const j = near[e], moves = this.softness[j] > 0.01;
      if (moves && j < i) continue;
      pairs.push(3 * i, 3 * j);
      parts.push(moves ? this.give[i] / (this.give[i] + this.give[j]) : 1);
    }
    this.pairs = Int32Array.from(pairs); this.parts = Float64Array.from(parts);
    this.way = new Float64Array(4 * parts.length);
    this.fresh = true;
    this.paused = true;
    this.wake();
    this.write();
  }
  wake() { this.awake = this.active.length > 0; this.still = 0; }
  // The body has another shape: that is no movement.
  reshape() { this.shape++; this.paused = true; this.wake(); }
  // The body is suddenly somewhere else: nor is that.
  jump() { this.paused = true; this.speed.fill(0); this.wake(); }

  // The weight of a point of flesh, in parts of the usual.
  load(i) { return Math.max(LIGHTEST, this.heft * this.heavy[i]); }

  // Where the bones have each point now.
  follow(state) {
    const { model, matrices: m, at, before, normal, weight, rest } = this;
    model.boneMatrices(state, m);
    before.set(at);
    for (const i of this.placed) if (this.known[i] !== this.shape) { this.known[i] = this.shape; rest.set(model.restPoint(model.soft_nodes[i], state), 3 * i); }
    if (this.weighed !== this.shape) {
      this.weigh(state);
      for (const i of this.active) {
        // The springs of the body as sent were stretched by its weight, and still are. In
        // softer flesh the same stretch carries less.
        const heavy = this.load(i), k = stiffness(this.give[i]);
        this.hold[i] = 1 + (Math.min(1, k / stiffness(this.own[i])) / heavy - 1) * Math.min(1, STIFFEST * heavy / k);
      }
    }
    for (const i of this.placed) {
      const v = model.soft_nodes[i], o = 3 * i;
      const x = rest[o], y = rest[o + 1], z = rest[o + 2];
      const nx = model.soft_normals[3 * v], ny = model.soft_normals[3 * v + 1], nz = model.soft_normals[3 * v + 2];
      let px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0, gx = 0, gy = 0, gz = 0;
      for (let k = 8 * v; k < 8 * v + 8; k++) {
        const w = model.strength[k];
        if (!w) continue;
        const d = 12 * model.bones[k];
        px += w * (m[d] * x + m[d + 1] * y + m[d + 2] * z + m[d + 3]);
        py += w * (m[d + 4] * x + m[d + 5] * y + m[d + 6] * z + m[d + 7]);
        pz += w * (m[d + 8] * x + m[d + 9] * y + m[d + 10] * z + m[d + 11]);
        qx += w * (m[d] * nx + m[d + 1] * ny + m[d + 2] * nz);
        qy += w * (m[d + 4] * nx + m[d + 5] * ny + m[d + 6] * nz);
        qz += w * (m[d + 8] * nx + m[d + 9] * ny + m[d + 10] * nz);
        gx += w * m[d + 1]; gy += w * m[d + 5]; gz += w * m[d + 9];
      }
      at[o] = px; at[o + 1] = py; at[o + 2] = pz;
      const l = 1 / (Math.hypot(qx, qy, qz) || 1);
      normal[o] = qx * l; normal[o + 1] = qy * l; normal[o + 2] = qz * l;
      const hold = GRAVITY * this.hold[i];
      weight[o] = hold * gx; weight[o + 1] = hold * gy - GRAVITY; weight[o + 2] = hold * gz;
    }
    if (this.paused) { this.paused = false; before.set(at); }
  }

  // Goes on by `time` seconds. True when the flesh moved, so the surface has to follow.
  step(state, time) {
    if (!this.awake) return false;
    this.follow(state);
    const { offset: u, speed: v, felt: f, at, before, normal: n, weight: g, give, active, tie, held } = this;
    const { soft_starts: starts, soft_near: near } = this.model;
    time = this.first ? 2 : Math.max(0.001, Math.min(time, 0.05));  // a figure that was just opened hangs already
    this.first = false;
    const rounds = Math.max(1, Math.round(time / STEP)), h = Math.min(STEP, time / rounds), per = 1 / (h * rounds);
    let fastest = 0, carried = 0;
    const load = this.loads ??= new Float64Array(this.count);
    for (const i of active) load[i] = this.load(i);
    const { pairs, parts, way } = this;
    for (let c = 0; c < parts.length; c++) {
      const a = pairs[2 * c], b = pairs[2 * c + 1], x = at[b] - at[a], y = at[b + 1] - at[a + 1], z = at[b + 2] - at[a + 2], l = Math.hypot(x, y, z) || 1e-9;
      way[4 * c] = x / l; way[4 * c + 1] = y / l; way[4 * c + 2] = z / l; way[4 * c + 3] = l;
    }
    for (let r = 0; r < rounds; r++) {
      for (const i of active) for (let a = 3 * i; a < 3 * i + 3; a++) f[a] = u[a] + LAG * (v[a] - (at[a] - before[a]) * per);
      for (const i of active) {
        const o = 3 * i, s = give[i], fx = f[o], fy = f[o + 1], fz = f[o + 2];
        const far = Math.hypot(u[o], u[o + 1], u[o + 2]) / (0.83 * furthest(s));
        // Flesh stiffens as it stretches, and gives less towards the bone than along it.
        const k = Math.min(STIFFEST, stiffness(s) / load[i] * (1 + 3 * far ** 4));
        const inwards = fx * n[o] + fy * n[o + 1] + fz * n[o + 2];
        const press = inwards * (Math.min(STIFFEST, k * (inwards < 0 ? 2.5 : 1.3)) - k);
        let ax = g[o] - k * fx - press * n[o], ay = g[o + 1] - k * fy - press * n[o + 1], az = g[o + 2] - k * fz - press * n[o + 2];
        for (let e = starts[i]; e < starts[i + 1]; e++) {
          const j = 3 * near[e], t = tie[e];
          ax += t * (f[j] - fx); ay += t * (f[j + 1] - fy); az += t * (f[j + 2] - fz);
        }
        const grip = held ? GRIP * Math.min(1, s) * held.share[i] : 0;  // firm flesh hardly follows a hand
        if (grip) { ax += grip * (held.to[o] - fx); ay += grip * (held.to[o + 1] - fy); az += grip * (held.to[o + 2] - fz); }
        const swing = Math.sqrt(k), drag = Math.max(0, 2 * CALM * swing - LAG * k);
        if (drag) { ax -= drag * (v[o] - (at[o] - before[o]) * per); ay -= drag * (v[o + 1] - (at[o + 1] - before[o + 1]) * per); az -= drag * (v[o + 2] - (at[o + 2] - before[o + 2]) * per); }
        v[o] += h * ax; v[o + 1] += h * ay; v[o + 2] += h * az;
      }
      for (const i of active) {
        const o = 3 * i, limit = furthest(give[i]);
        for (let a = o; a < o + 3; a++) u[a] += h * (v[a] - (at[a] - before[a]) * per);
        const far = Math.hypot(u[o], u[o + 1], u[o + 2]);
        if (far > limit) for (let a = o; a < o + 3; a++) { u[a] *= limit / far; v[a] = (at[a] - before[a]) * per; }
        if (at[o + 1] + u[o + 1] < 0 && at[o + 1] > 0) { u[o + 1] = -at[o + 1]; v[o + 1] = Math.max(0, v[o + 1]); }
      }
      this.holdTogether(h, r);
    }
    for (const i of active) {
      const o = 3 * i, bx = (at[o] - before[o]) * per, by = (at[o + 1] - before[o + 1]) * per, bz = (at[o + 2] - before[o + 2]) * per;
      // Judged by what is seen: held at its limit, skin is nudged without end but goes nowhere.
      const { last } = this;
      fastest = Math.max(fastest, Math.hypot(u[o] - last[o], u[o + 1] - last[o + 1], u[o + 2] - last[o + 2]) * per);
      last[o] = u[o]; last[o + 1] = u[o + 1]; last[o + 2] = u[o + 2];
      carried = Math.max(carried, Math.abs(bx) + Math.abs(by) + Math.abs(bz));
    }
    this.write();
    // Below a millimetre a second nobody sees it move.
    this.still = fastest < 0.001 && !carried ? this.still + 1 : 0;
    if (this.still > 12 && !held) { this.awake = false; for (const i of active) v.fill(0, 3 * i, 3 * i + 3); }
    this.fastest = fastest;
    return true;
  }

  // Pairs that are squeezed or stretched too far are brought back, to and fro along the list
  // so that neither side of the body is favoured.
  holdTogether(h, round) {
    const { offset: u, speed: v, pairs, parts, way } = this, n = parts.length;
    for (let sweep = 0; sweep < 2; sweep++) for (let k = 0; k < n; k++) {
      const c = (sweep + round) % 2 ? n - 1 - k : k, a = pairs[2 * c], b = pairs[2 * c + 1], l = way[4 * c + 3];
      let x = u[b] - u[a], y = u[b + 1] - u[a + 1], z = u[b + 2] - u[a + 2];
      const along = x * way[4 * c] + y * way[4 * c + 1] + z * way[4 * c + 2], size = x * x + y * y + z * z;
      if (along >= -SQUEEZE * l && size <= STRETCH * STRETCH * l * l) continue;
      const push = Math.max(0, -SQUEEZE * l - along);
      let nx = x + push * way[4 * c], ny = y + push * way[4 * c + 1], nz = z + push * way[4 * c + 2];
      const less = Math.min(1, STRETCH * l / Math.hypot(nx, ny, nz));
      x = nx * less - x; y = ny * less - y; z = nz * less - z;
      const p = parts[c], q = 1 - p, s = 1 / h;
      u[a] -= p * x; u[a + 1] -= p * y; u[a + 2] -= p * z;
      v[a] -= p * x * s; v[a + 1] -= p * y * s; v[a + 2] -= p * z * s;
      if (q) { u[b] += q * x; u[b + 1] += q * y; u[b + 2] += q * z; v[b] += q * x * s; v[b + 1] += q * y * s; v[b + 2] += q * z * s; }
    }
  }

  // Flesh keeps its volume: squeezed together along the skin it bulges, stretched it thins.
  write() {
    const { offset: u, at, normal: n, out, softness, give, model } = this;
    out.fill(0);
    for (let i = 0; i < this.count; i++) out[4 * i + 3] = softness[i];
    for (const i of this.active) {
      const o = 3 * i;
      let gap = 0;
      for (let e = model.soft_starts[i]; e < model.soft_starts[i + 1]; e++) {
        const j = 3 * model.soft_near[e];
        gap += model.soft_weights[e] / 2 * ((u[j] - u[o]) * (at[j] - at[o]) + (u[j + 1] - u[o + 1]) * (at[j + 1] - at[o + 1]) + (u[j + 2] - u[o + 2]) * (at[j + 2] - at[o + 2]));
      }
      const deep = 0.03 * Math.min(1, give[i]), bulge = -deep * Math.tanh(gap * 1.5) / 1.5;
      // Nearly firm flesh would still trail by its LAG; it should not be seen to.
      const shown = Math.min(1, 3 * give[i]);
      for (let a = 0; a < 3; a++) out[4 * i + a] = shown * (u[o + a] + bulge * n[o + a]);
    }
    this.keepBust();
    // Very loose flesh would crumple between its points: even it out with its neighbours.
    const { soft_starts: starts, soft_near: near } = model;
    for (let round = 0; round < 3; round++) for (const i of this.active) {
      const part = 0.6 * Math.min(1, give[i] - 0.8), count = starts[i + 1] - starts[i];
      if (part <= 0) continue;
      for (let a = 0; a < 3; a++) {
        let sum = 0;
        for (let e = starts[i]; e < starts[i + 1]; e++) sum += out[4 * near[e] + a];
        out[4 * i + a] += part * (sum / count - out[4 * i + a]);
      }
    }
  }

  // A bust that hangs lower takes no more room than before: what its lower half gains, the upper slope loses, and it settles
  // back towards the ribs. On women who stand, weight moves it 26 mm down and 15 mm back on average.
  keepBust() {
    const { model, matrices: m, out, normal: n, bust, high, faces, active, facing } = this;
    let more = 0, room = 0;
    for (const i of active) if (bust[i]) {
      const v = model.soft_nodes[i], x = faces[3 * i], y = faces[3 * i + 1], z = faces[3 * i + 2];
      facing.fill(0);
      for (let k = 8 * v; k < 8 * v + 8; k++) {
        const w = model.strength[k], d = 12 * model.bones[k];
        if (w) for (let a = 0; a < 3; a++) facing[a] += w * (m[d + 4 * a] * x + m[d + 4 * a + 1] * y + m[d + 4 * a + 2] * z);
      }
      const part = bust[i] * (0.25 + 0.75 * high[i]);
      for (let a = 0; a < 3; a++) { more += facing[a] * out[4 * i + a]; room += facing[a] * part * n[3 * i + a]; }
    }
    const by = room > 0 ? Math.max(-0.03, Math.min(0.03, more / room)) : 0;
    this.kept = { more, room, by };
    if (Math.abs(by) > 1e-6) for (const i of active) if (bust[i]) for (let a = 0; a < 3; a++) out[4 * i + a] -= by * bust[i] * (0.25 + 0.75 * high[i]) * n[3 * i + a];
  }

  // How far the flesh has carried a spot of the surface. The same sum as in gpu.js.
  carried(spot) {
    const all = [0, 0, 0];
    for (const [v, share] of spot) {
      const own = this.painted?.[v] / 255;
      if (!own) continue;
      const by = [0, 0, 0];
      let usual = 0;
      for (let k = 8 * v; k < 8 * v + 8; k++) {
        const w = this.model.soft_shares[k] / 65535, i = 4 * this.model.soft_links[k];
        for (let a = 0; a < 3; a++) by[a] += w * this.out[i + a];
        usual += w * this.out[i + 3];
      }
      const part = share * Math.min(1, 1.6 * own / Math.max(usual, 1e-4));
      for (let a = 0; a < 3; a++) all[a] += part * by[a];
    }
    return all;
  }

  // Takes hold of the flesh around some places of the average body.
  hold(places, reach) {
    const share = new Float64Array(this.count), side = new Int8Array(this.count), { points, soft_nodes: nodes } = this.model;
    for (const i of this.active) places.forEach((p, twin) => {
      const v = 4 * nodes[i], q = Math.hypot(points[v] - p[0], points[v + 1] - p[1], points[v + 2] - p[2]) / reach;
      const w = q < 1 ? (1 - q * q) ** 2 : 0;
      if (w > share[i]) { share[i] = w; side[i] = twin ? -1 : 1; }
    });
    this.held = { share, side, from: Float64Array.from(this.offset), to: Float64Array.from(this.offset) };
    this.wake();
  }
  drag(by) {
    const { side, from, to } = this.held;
    for (const i of this.active) {
      to[3 * i] = from[3 * i] + side[i] * by[0]; to[3 * i + 1] = from[3 * i + 1] + by[1]; to[3 * i + 2] = from[3 * i + 2] + by[2];
    }
    this.wake();
  }
  release() { this.held = null; this.wake(); }
}

// A hop on the spot: crouch, push off, fly, land, rise. Null when it is over.
const DEEP = 0.1, HIGH = 0.1, RISE = Math.sqrt(2 * GRAVITY * HIGH), PUSH = 2 * DEEP / RISE, AIR = 2 * RISE / GRAVITY;
const ease = (x) => x * x * (3 - 2 * x);
export function hopping(model, state, t) {
  if (t < 0.32) return crouch(model, state, DEEP * ease(Math.max(0, t) / 0.32), 0);
  t -= 0.32;
  if (t < PUSH) return crouch(model, state, DEEP * (1 - (t / PUSH) ** 2), 0);
  t -= PUSH;
  if (t < AIR) return crouch(model, state, 0, RISE * t - GRAVITY * t * t / 2);
  t -= AIR;
  if (t < PUSH) return crouch(model, state, DEEP * (1 - (1 - t / PUSH) ** 2), 0);
  t -= PUSH;
  return t < 0.5 ? crouch(model, state, DEEP * (1 - ease(t / 0.5)), 0) : null;
}
function crouch(model, state, low, up) {
  const next = { ...state, rotations: Float64Array.from(state.rotations), translation: add(state.translation, [0, up - low, 0]) };
  if (low < 1e-6) return next;
  const { places, turns } = model.skeleton(state), at = (name) => model.names.indexOf(name);
  for (const side of ['left', 'right']) {
    const [leg, knee, foot] = ['leg', 'knee', 'foot'].map((part) => at(`${side}_${part}`));
    const hip = sub(places[leg], [0, low, 0]), thigh = norm(sub(places[knee], places[leg])), shin = norm(sub(places[foot], places[knee]));
    const inner = (d) => Math.acos(Math.max(-1, Math.min(1, (thigh * thigh + shin * shin - d * d) / (2 * thigh * shin))));
    const reach = norm(sub(places[foot], hip)), hinge = unit(turn(turns[knee], [1, 0, 0]));
    // The hinge is not quite square to the leg, so close in on the right bend.
    let bend = 0, fold, ankle = places[foot];
    for (let i = 0; i < 4; i++) {
      bend += inner(norm(sub(ankle, places[leg]))) - inner(reach);
      fold = rotation(scale(hinge, bend));
      ankle = add(places[knee], turn(fold, sub(places[foot], places[knee])));
    }
    const from = unit(sub(ankle, places[leg])), to = unit(sub(places[foot], hip));
    const axis = cross(from, to), swing = rotation(scale(unit(axis), Math.atan2(norm(axis), dot(from, to))));
    const now = { [leg]: mul(swing, turns[leg]), [knee]: mul(swing, mul(fold, turns[knee])), [foot]: turns[foot] };
    for (const j of [leg, knee, foot]) {
      const p = model.parents[j], own = mul(flip(now[p] ?? turns[p]), now[j]);
      next.rotations.set(axisAngle(mul(mul(flip(model.frames[j]), own), model.frames[j])), 3 * j);
    }
  }
  return next;
}
