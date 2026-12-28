// Hair that moves. A few hundred guides are simulated, thousands of strands hang on them.
//
// A guide is a chain of points that cannot stretch, held at the scalp. It swings under its own
// weight, is stopped by the skin, and keeps the style it was combed into: standing still, every
// force on it cancels, so it rests exactly as it was made.

const STEP = 1 / 120;            // seconds
const GRAVITY = 9.81;
const PASSED = 0.92;             // how much of its pull each point hands on towards the root
const AIR = 0.9;                 // 1/s; how fast still air calms a strand
const CALM = 0.32;               // part of the damping at which it would not swing back
const ABOVE = 0.0035;            // metres between guides and skin, unless combed closer
const FREE = 0.025;              // metres from the root in which the root alone holds a strand
const CELL = 0.034, BUCKETS = 4096, NEAR = 6;
const bucket = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & (BUCKETS - 1);

export class Hair {
  constructor(model) {
    this.model = model;
    const { guides: G, points: K } = this.meta = model.meta.hair, n = this.count = G * K;
    this.G = G; this.K = K;
    this.rest = Float64Array.from(model.hair_guides);  // on the standing body
    this.moved = new Float64Array(3 * G);              // how far the sliders have carried each root
    this.length = new Float64Array(n);                 // to the point before it
    this.reach = new Float64Array(n);                  // from the root
    this.way = new Float64Array(3 * n);                // direction from the point before it
    this.lie = new Float64Array(3 * n);                // direction of the strand at the point
    for (let i = 0; i < n; i++) {
      const p = i % K ? i - 1 : i, d = [0, 1, 2].map((a) => this.rest[3 * (p + 1) + a] - this.rest[3 * p + a]);
      const l = Math.hypot(...d);
      this.length[i] = i % K ? l : 0; this.reach[i] = i % K ? this.reach[i - 1] + l : 0;
      this.way.set(d.map((v) => v / l), 3 * i);
    }
    this.tangents(this.way, this.lie);
    this.spring = new Float64Array(n); this.drag = new Float64Array(n); this.less = new Float64Array(n);
    this.style = new Float64Array(3 * n);              // the push that holds the combed shape
    this.tug = new Float64Array(3 * n);                // the speed a resting point has from the pull below it
    this.at = new Float64Array(3 * n);                 // where the points are, in the room
    this.speed = new Float64Array(3 * n);
    this.goal = new Float64Array(3 * n);               // where the head would carry them
    this.before = new Float64Array(3 * n);             // the same, one picture ago
    this.plane = new Float64Array(4 * n);              // the skin near a point: facing, and how far out
    this.margin = new Float64Array(n);
    this.seen = new Float64Array(3 * n);
    this.points = new Float32Array(4 * n); this.turns = new Float32Array(4 * n);  // for the graphics card
    this.matrices = new Float32Array(model.D * 12);
    this.head = 12 * model.names.indexOf('head');
    const S = this.S = model.hair_stops.length;
    this.stopRest = new Float64Array(3 * S); this.stop = new Float64Array(3 * S); this.face = new Float64Array(3 * S);
    this.starts = new Int32Array(BUCKETS + 1); this.list = new Int32Array(S); this.key = new Int32Array(S);
    this.near = new Int16Array(NEAR * n).fill(-1);     // the pieces of skin next to each point
    this.turn = 0;
    this.debt = 0; this.still = 0; this.shape = true; this.fresh = true; this.paused = 'start'; this.awake = true;
    // Combed closer to the skin than usual somewhere: then that is close enough there.
    const sent = model.sent();
    this.margin.fill(-1);
    this.stiffen(this.meta.stiffness);
    this.follow(sent, null);
    for (let i = 0; i < n; i++) {
      const o = 3 * i, q = 4 * i, p = this.plane;
      const gap = p[q] * this.at[o] + p[q + 1] * this.at[o + 1] + p[q + 2] * this.at[o + 2] - p[q + 3];
      this.margin[i] = p[q] || p[q + 1] || p[q + 2] ? Math.min(ABOVE, gap) : ABOVE;
    }
    this.shape = true; this.paused = 'start';
    this.write();
  }

  // Averages the directions before and after each point.
  tangents(way, out) {
    const { K } = this;
    for (let i = 0, n = way.length / 3; i < n; i++) {
      const o = 3 * i, k = i % K, a = k ? o : o + 3, b = k < K - 1 ? o + 3 : o;
      const x = way[a] + way[b], y = way[a + 1] + way[b + 1], z = way[a + 2] + way[b + 2], l = 1 / (Math.sqrt(x * x + y * y + z * z) || 1);
      out[o] = x * l; out[o + 1] = y * l; out[o + 2] = z * l;
    }
  }

  // How firmly hair keeps its style: 0 hangs like silk, 1 hardly moves.
  stiffen(value) {
    this.stiffness = value;
    const { G, K, spring, drag, less, reach, way, style, tug } = this, h = STEP;
    const usual = 3 + 170 * value * value;
    for (let g = 0; g < G; g++) {
      const whole = reach[g * K + K - 1], short = Math.min(14, Math.max(1, (0.32 / whole) ** 2));
      let pull = 0;  // what the points below hand on, along the next piece
      for (let k = K - 1; k >= 0; k--) {
        const i = g * K + k, o = 3 * i;
        spring[i] = usual * short + 900 * Math.exp(-reach[i] / 0.025);
        drag[i] = 2 * CALM * Math.sqrt(spring[i]);
        less[i] = 1 / (1 + h * (drag[i] + AIR) + h * h * spring[i]);
        // Whatever would turn the piece above this point away from its style is cancelled.
        const below = k < K - 1 ? pull * PASSED : 0, f = [0, 0, 0];
        for (let a = 0; a < 3; a++) f[a] = (k < K - 1 ? below * way[o + 3 + a] : 0) - (a === 1 ? GRAVITY : 0);
        const along = Math.max(0, f[0] * way[o] + f[1] * way[o + 1] + f[2] * way[o + 2]);
        for (let a = 0; a < 3; a++) {
          style[o + a] = along * way[o + a] - f[a];
          tug[o + a] = k < K - 1 ? h * below * way[o + 3 + a] : 0;
        }
        pull = along * less[i];
      }
    }
    this.wake();
  }

  // The middle of the head, for the light.
  middle() {
    const m = this.matrices, H = this.head, y = 1.56 + this.moved[1];
    return [0, 1, 2].map((a) => m[H + 4 * a + 1] * y + m[H + 4 * a + 2] * -0.01 + m[H + 4 * a + 3]);
  }

  wake() { this.awake = true; this.still = 0; this.quiet = 0; }
  // The body has another shape: roots go along, which is no swing.
  reshape() { this.shape = true; this.paused ||= 'shape'; this.wake(); }
  // The body is suddenly somewhere else: begin again, combed.
  jump() { this.paused = 'start'; this.wake(); }

  // Where the head carries every point now, and where the skin is.
  follow(state, soft) {
    const { model, matrices: m, head: H, goal, before, rest, moved, K, at } = this;
    model.boneMatrices(state, m);
    if (this.shape) {
      this.shape = false;
      const { points } = model, by = new Map();
      model.hair_roots.forEach((v, g) => {
        if (!by.has(v)) by.set(v, model.restPoint(v, state).map((p, a) => p - points[4 * v + a]));
        moved.set(by.get(v), 3 * g);
      });
      model.hair_stops.forEach((v, s) => this.stopRest.set(model.restPoint(v, state), 3 * s));
    }
    before.set(goal);
    for (let i = 0; i < this.count; i++) {
      const o = 3 * i, g = 3 * Math.floor(i / K), x = rest[o] + moved[g], y = rest[o + 1] + moved[g + 1], z = rest[o + 2] + moved[g + 2];
      goal[o] = m[H] * x + m[H + 1] * y + m[H + 2] * z + m[H + 3];
      goal[o + 1] = m[H + 4] * x + m[H + 5] * y + m[H + 6] * z + m[H + 7];
      goal[o + 2] = m[H + 8] * x + m[H + 9] * y + m[H + 10] * z + m[H + 11];
    }
    if (this.paused) {
      if (this.paused === 'start') {
        const { tug, speed } = this;
        at.set(goal); this.debt = 0;
        for (let o = 0; o < tug.length; o += 3) for (let a = 0; a < 3; a++) speed[o + a] = m[H + 4 * a] * tug[o] + m[H + 4 * a + 1] * tug[o + 1] + m[H + 4 * a + 2] * tug[o + 2];
      }
      else for (let a = 0; a < at.length; a++) at[a] += goal[a] - before[a];
      before.set(goal); this.paused = null; this.whole = true;
    }
    // Two seconds after the body has stopped, the hair is brought to rest within two more.
    let carried = 0;
    for (let a = 0; a < goal.length; a += 3 * K) carried = Math.max(carried, Math.abs(goal[a] - before[a]) + Math.abs(goal[a + 1] - before[a + 1]) + Math.abs(goal[a + 2] - before[a + 2]));
    if (carried > 1e-5 || soft?.awake) this.quiet = 0;
    this.skin(soft);
  }

  // The skin where the bones and the flesh have it, and which piece of it is near each point.
  skin(soft) {
    const { model, matrices: m, S, stopRest: r, stop, face, plane, at, near } = this;
    const { hair_stops: stops, hair_stop_normals: n, bones, strength, soft_links: links, soft_shares: shares } = model;
    for (let s = 0; s < S; s++) {
      const v = stops[s], o = 3 * s, x = r[o], y = r[o + 1], z = r[o + 2], a = n[o], b = n[o + 1], c = n[o + 2];
      let px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0;
      for (let k = 8 * v; k < 8 * v + 8; k++) {
        const w = strength[k];
        if (!w) continue;
        const d = 12 * bones[k];
        px += w * (m[d] * x + m[d + 1] * y + m[d + 2] * z + m[d + 3]); qx += w * (m[d] * a + m[d + 1] * b + m[d + 2] * c);
        py += w * (m[d + 4] * x + m[d + 5] * y + m[d + 6] * z + m[d + 7]); qy += w * (m[d + 4] * a + m[d + 5] * b + m[d + 6] * c);
        pz += w * (m[d + 8] * x + m[d + 9] * y + m[d + 10] * z + m[d + 11]); qz += w * (m[d + 8] * a + m[d + 9] * b + m[d + 10] * c);
      }
      const own = soft?.painted?.[v] / 255;
      if (own > 0) {  // the same sum as in gpu.js
        let fx = 0, fy = 0, fz = 0, usual = 0;
        for (let k = 8 * v; k < 8 * v + 8; k++) { const w = shares[k] / 65535, i = 4 * links[k]; fx += w * soft.out[i]; fy += w * soft.out[i + 1]; fz += w * soft.out[i + 2]; usual += w * soft.out[i + 3]; }
        const part = Math.min(1, 1.6 * own / Math.max(usual, 1e-4));
        px += part * fx; py += part * fy; pz += part * fz;
      }
      const l = 1 / (Math.sqrt(qx * qx + qy * qy + qz * qz) || 1);
      stop[o] = px; stop[o + 1] = py; stop[o + 2] = pz; face[o] = qx * l; face[o + 1] = qy * l; face[o + 2] = qz * l;
    }
    this.search();
    for (let i = 0; i < this.count; i++) {
      const q = 4 * i, o = 3 * i;
      let all = 0, a = 0, b = 0, c = 0, far = 0;
      for (let e = NEAR * i; e < NEAR * i + NEAR && near[e] >= 0; e++) {
        const s = 3 * near[e], dx = at[o] - stop[s], dy = at[o + 1] - stop[s + 1], dz = at[o + 2] - stop[s + 2], d = dx * dx + dy * dy + dz * dz + 4e-6, w = 1 / (d * d);
        all += w; a += w * face[s]; b += w * face[s + 1]; c += w * face[s + 2];
        far += w * (stop[s] * face[s] + stop[s + 1] * face[s + 1] + stop[s + 2] * face[s + 2]);
      }
      const l = Math.sqrt(a * a + b * b + c * c);
      // Between two sides of the body there is no telling which way is out.
      if (!all || l < 0.3 * all) { plane[q] = plane[q + 1] = plane[q + 2] = plane[q + 3] = 0; continue; }
      plane[q] = a / l; plane[q + 1] = b / l; plane[q + 2] = c / l; plane[q + 3] = far / l;
    }
  }

  // Which pieces of skin are close to each point: a quarter of the hair each picture, as this
  // takes the longest and changes the least.
  search() {
    const { S, G, K, stop, starts, list, key, at, near, reach } = this, best = this.best ??= new Float64Array(NEAR);
    const every = this.whole ? 1 : 4, turn = this.turn++ % every;
    this.whole = false;
    starts.fill(0);
    for (let s = 0; s < S; s++) { const o = 3 * s; key[s] = bucket(Math.floor(stop[o] / CELL), Math.floor(stop[o + 1] / CELL), Math.floor(stop[o + 2] / CELL)); starts[key[s] + 1]++; }
    for (let i = 0; i < BUCKETS; i++) starts[i + 1] += starts[i];
    const next = this.next ??= new Int32Array(BUCKETS);
    next.set(starts.subarray(0, BUCKETS));
    for (let s = 0; s < S; s++) list[next[key[s]]++] = s;
    for (let g = turn; g < G; g += every) for (let k = 2; k < K; k++) {
      const i = g * K + k, o = 3 * i, e0 = NEAR * i, x = at[o], y = at[o + 1], z = at[o + 2];
      near.fill(-1, e0, e0 + NEAR);
      if (reach[i] < FREE) continue;
      const cx = Math.floor(x / CELL), cy = Math.floor(y / CELL), cz = Math.floor(z / CELL);
      let found = 0;
      for (let u = cx - 1; u <= cx + 1; u++) for (let v = cy - 1; v <= cy + 1; v++) for (let w = cz - 1; w <= cz + 1; w++) {
        const q = bucket(u, v, w);
        for (let e = starts[q]; e < starts[q + 1]; e++) {
          const s = 3 * list[e], dx = x - stop[s], dy = y - stop[s + 1], dz = z - stop[s + 2], d = dx * dx + dy * dy + dz * dz;
          if (d > CELL * CELL || (found === NEAR && d >= best[NEAR - 1])) continue;
          let j = found < NEAR ? found++ : NEAR - 1;
          while (j && best[j - 1] > d) { best[j] = best[j - 1]; near[e0 + j] = near[e0 + j - 1]; j--; }
          best[j] = d; near[e0 + j] = list[e];
        }
      }
    }
  }

  // Goes on by `time` seconds. True when the hair moved.
  step(state, time, soft) {
    if (!this.awake) return false;
    this.follow(state, soft);
    const { G, K, at: x, speed: v, goal, before, spring, drag, less, style, length, plane, margin, matrices: m, head: H, seen } = this;
    this.debt = Math.min(this.debt + Math.max(0, time), 0.06);
    const rounds = Math.floor(this.debt / STEP + 1e-6), h = STEP;
    this.debt -= rounds * STEP;
    const per = 1 / Math.max(rounds * h, h);
    this.quiet += rounds * h;
    const loose = Math.min(1, Math.max(0, 2 - this.quiet / 2)), tight = 1 - loose;
    for (let r = 1; r <= rounds; r++) {
      const t = r / rounds;
      for (let g = 0; g < G; g++) {
        const first = 3 * g * K;
        for (let a = first; a < first + 6; a++) { const to = before[a] + (goal[a] - before[a]) * t; v[a] = 0; x[a] = to; }
        for (let k = 2; k < K; k++) {
          const i = g * K + k, o = 3 * i, q = 4 * i, s = spring[i], c = drag[i], f = less[i];
          const sx = style[o], sy = style[o + 1], sz = style[o + 2];
          const ax = m[H] * sx + m[H + 1] * sy + m[H + 2] * sz, ay = m[H + 4] * sx + m[H + 5] * sy + m[H + 6] * sz - GRAVITY, az = m[H + 8] * sx + m[H + 9] * sy + m[H + 10] * sz;
          const bx = (goal[o] - before[o]) * per, by = (goal[o + 1] - before[o + 1]) * per, bz = (goal[o + 2] - before[o + 2]) * per;
          const gx = before[o] + (goal[o] - before[o]) * t, gy = before[o + 1] + (goal[o + 1] - before[o + 1]) * t, gz = before[o + 2] + (goal[o + 2] - before[o + 2]) * t;
          const ox = x[o], oy = x[o + 1], oz = x[o + 2];
          const px = ox + h * f * (v[o] + h * (ax + s * (gx - ox) + c * bx)), py = oy + h * f * (v[o + 1] + h * (ay + s * (gy - oy) + c * by)), pz = oz + h * f * (v[o + 2] + h * (az + s * (gz - oz) + c * bz));
          // Put back to its length from the point above, and out of the skin.
          const ux = x[o - 3], uy = x[o - 2], uz = x[o - 1], l = length[i];
          let dx = px - ux, dy = py - uy, dz = pz - uz, w = l / (Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-9);
          dx *= w; dy *= w; dz *= w;
          const nx = plane[q], ny = plane[q + 1], nz = plane[q + 2];
          let touch = false;
          if (nx || ny || nz) for (let again = 0; again < 2; again++) {
            const deep = margin[i] - (nx * (ux + dx) + ny * (uy + dy) + nz * (uz + dz) - plane[q + 3]);
            if (deep <= 0 || deep > 0.03) break;  // that deep it is some other side of the body
            const out = Math.min(deep, 0.01);  // gently, if the body grew over it
            dx += out * nx; dy += out * ny; dz += out * nz; w = l / Math.sqrt(dx * dx + dy * dy + dz * dz);
            dx *= w; dy *= w; dz *= w; touch = true;
          }
          x[o] = ux + dx; x[o + 1] = uy + dy; x[o + 2] = uz + dz;
          if (tight) { x[o] += tight * (ox - x[o]); x[o + 1] += tight * (oy - x[o + 1]); x[o + 2] += tight * (oz - x[o + 2]); }
          v[o] = (x[o] - ox) / h; v[o + 1] = (x[o + 1] - oy) / h; v[o + 2] = (x[o + 2] - oz) / h;
          if (touch) {  // skin does not throw hair back, and slows it a little
            const away = Math.max(0, (v[o] - bx) * nx + (v[o + 1] - by) * ny + (v[o + 2] - bz) * nz);
            v[o] = bx + 0.85 * (v[o] - away * nx - bx); v[o + 1] = by + 0.85 * (v[o + 1] - away * ny - by); v[o + 2] = bz + 0.85 * (v[o + 2] - away * nz - bz);
          }
          if (k > 2) { v[o - 3] -= PASSED * (x[o] - px) / h; v[o - 2] -= PASSED * (x[o + 1] - py) / h; v[o - 1] -= PASSED * (x[o + 2] - pz) / h; }
        }
      }
    }
    if (!rounds) return false;
    let fastest = 0;
    for (let i = 0; i < x.length; i += 3) fastest = Math.max(fastest, Math.abs(x[i] - seen[i]) + Math.abs(x[i + 1] - seen[i + 1]) + Math.abs(x[i + 2] - seen[i + 2]));
    seen.set(x);
    this.fastest = fastest * per;
    this.still = this.fastest < 0.002 ? this.still + 1 : 0;
    if (this.still > 15) this.awake = false;
    this.write();
    return true;
  }

  // Place and turn of every guide point.
  write() {
    const { at, points, turns, lie, matrices: m, head: H, count: n, K } = this;
    const way = this.ways ??= new Float64Array(3 * n), now = this.nows ??= new Float64Array(3 * n);
    for (let i = 0; i < n; i++) {
      const o = 3 * i, p = i % K ? o - 3 : o, x = at[p + 3] - at[p], y = at[p + 4] - at[p + 1], z = at[p + 5] - at[p + 2], l = 1 / (Math.sqrt(x * x + y * y + z * z) || 1);
      way[o] = x * l; way[o + 1] = y * l; way[o + 2] = z * l;
    }
    this.tangents(way, now);
    const [a, b, c, d] = quaternion([m[H], m[H + 1], m[H + 2], m[H + 4], m[H + 5], m[H + 6], m[H + 8], m[H + 9], m[H + 10]]);
    for (let i = 0; i < n; i++) {
      const o = 3 * i, q = 4 * i, lx = lie[o], ly = lie[o + 1], lz = lie[o + 2];
      const x = m[H] * lx + m[H + 1] * ly + m[H + 2] * lz, y = m[H + 4] * lx + m[H + 5] * ly + m[H + 6] * lz, z = m[H + 8] * lx + m[H + 9] * ly + m[H + 10] * lz;
      const u = now[o], v = now[o + 1], w = now[o + 2];
      // The least turn from where the head would have the strand to where it lies.
      let e = y * w - z * v, f = z * u - x * w, g = x * v - y * u, s = Math.max(1 + x * u + y * v + z * w, 1e-3);
      const l = 1 / Math.sqrt(e * e + f * f + g * g + s * s); e *= l; f *= l; g *= l; s *= l;
      turns[q] = s * a + e * d + f * c - g * b; turns[q + 1] = s * b - e * c + f * d + g * a;
      turns[q + 2] = s * c + e * b - f * a + g * d; turns[q + 3] = s * d - e * a - f * b - g * c;
      points[q] = at[o]; points[q + 1] = at[o + 1]; points[q + 2] = at[o + 2]; points[q + 3] = 1;
    }
    this.fresh = true;
  }

  // For the graphics card: per strand point the shift from each of its three guides and where
  // along them it hangs; per strand which guides, and how much each counts.
  ties() {
    const { model, meta, rest, K } = this, { strands: N, strand_points: P, size } = meta;
    const { hair_strands: s, hair_bind: bind, hair_share: share, hair_place: place } = model;
    const ties = new Int16Array(N * P * 12), marks = new Uint16Array(ties.buffer), bunch = new Uint16Array(N * 8);
    let most = 0;
    const off = new Float32Array(N * P * 9);
    for (let i = 0; i < N * P; i++) for (let j = 0; j < 3; j++) {
      const along = place[3 * i + j] / 65535 * K, k = Math.min(K - 2, Math.floor(along)), f = along - k, o = 3 * (bind[3 * Math.floor(i / P) + j] * K + k);
      for (let a = 0; a < 3; a++) { const d = s[3 * i + a] / 32767 * size - rest[o + a] - (rest[o + 3 + a] - rest[o + a]) * f; off[9 * i + 3 * j + a] = d; most = Math.max(most, Math.abs(d)); }
      marks[12 * i + 9 + j] = place[3 * i + j];
    }
    for (let i = 0; i < N * P; i++) for (let a = 0; a < 9; a++) ties[12 * i + a] = Math.round(off[9 * i + a] / most * 32767);
    for (let i = 0; i < N; i++) for (let j = 0; j < 3; j++) { bunch[8 * i + j] = bind[3 * i + j]; bunch[8 * i + 4 + j] = share[3 * i + j]; }
    return { ties, bunch, most };
  }
}

function quaternion(m) {
  const t = m[0] + m[4] + m[8];
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; return [(m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s, s / 4]; }
  if (m[0] > m[4] && m[0] > m[8]) { const s = Math.sqrt(1 + m[0] - m[4] - m[8]) * 2; return [s / 4, (m[1] + m[3]) / s, (m[2] + m[6]) / s, (m[7] - m[5]) / s]; }
  if (m[4] > m[8]) { const s = Math.sqrt(1 + m[4] - m[0] - m[8]) * 2; return [(m[1] + m[3]) / s, s / 4, (m[5] + m[7]) / s, (m[2] - m[6]) / s]; }
  const s = Math.sqrt(1 + m[8] - m[0] - m[4]) * 2;
  return [(m[2] + m[6]) / s, (m[5] + m[7]) / s, s / 4, (m[3] - m[1]) / s];
}
