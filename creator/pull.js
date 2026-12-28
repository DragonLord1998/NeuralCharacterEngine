// Shaping by hand: a grabbed point goes where the hand goes and takes what is near it
// along, less and less towards the ring.
// What is pulled is kept as a shift per point, next to the sliders.

import { flip, turn } from './model.js';

// Solves A x = b in place. A: lower triangle, row by row. Used by bend.js.
export function solveDense(A, n, b) {
  for (let j = 0; j < n; j++) {
    const rj = j * n;
    for (let i = j; i < n; i++) {
      const ri = i * n;
      let s = A[ri + j];
      for (let k = 0; k < j; k++) s -= A[ri + k] * A[rj + k];
      A[ri + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / A[rj + j];
    }
  }
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= A[i * n + k] * b[k]; b[i] = s / A[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < n; k++) s -= A[k * n + i] * b[k]; b[i] = s / A[i * n + i]; }
  return b;
}

export class Pull {
  // spots: one grabbed spot, or two when both sides move together. Each has
  // {spot, rest: its place on the standing body}.
  constructor(model, state, spots) {
    Object.assign(this, { model, spots, start: state.sculpted });
    const bones = model.skeleton(state), joint = model.jointOf(spots[0].spot);
    this.back = flip(bones.turns[joint]);  // from the room to the standing body
  }

  // reach: radius in metres. Outside it nothing moves.
  prepare(reach) {
    const { points: P, vertices } = this.model;
    this.near = []; this.shares = [];
    for (let v = 0; v < vertices; v++) {
      const w = this.spots.map(({ rest }) => {
        const q = ((P[4 * v] - rest[0]) ** 2 + (P[4 * v + 1] - rest[1]) ** 2 + (P[4 * v + 2] - rest[2]) ** 2) / (reach * reach);
        return q < 1 ? (1 - q) ** 2 : 0;
      });
      const sum = w.reduce((a, b) => a + b, 0);
      if (!sum) continue;
      this.near.push(v);
      // Where both sides reach, neither counts twice.
      for (let i = 0; i < 2; i++) this.shares.push((w[i] || 0) / Math.max(1, sum));
    }
  }

  // moved: how far the hand went, in metres.
  to(moved, state) {
    const [x, y, z] = turn(this.back, moved), { near, shares } = this;
    const out = this.start ? Float32Array.from(this.start) : new Float32Array(3 * this.model.vertices);
    near.forEach((v, i) => {
      const a = shares[2 * i], b = shares[2 * i + 1];
      out[3 * v] += (a - b) * x; out[3 * v + 1] += (a + b) * y; out[3 * v + 2] += (a + b) * z;
    });
    state.sculpted = out;
    return [0, 0, 0];
  }
}
