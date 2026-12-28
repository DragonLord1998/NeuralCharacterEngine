// Dragging the pose: turns joints until the grabbed point is where the hand is, with
// the feet planted. Of all poses that do so it takes the one that turns the joints
// least from where the drag began, stiff joints (spine, collarbones) counting more.

import { mul, flip, turn, add, sub, scale, cross, dot, unit, rotation, axisAngle } from './model.js';
import { solveDense } from './pull.js';

const PI = Math.PI;
// Per joint: stiffness, then the range of each axis in radians. Third axis: along the
// bone. Second: elbows, knees and fingers fold. Left and right share the same signs.
const free = [-PI, PI];
const JOINTS = {
  hips: [60, [-1.2, 1.2], [-1.2, 1.2], free],
  spine_1: [14, [-.35, .35], [-.35, .5], [-.4, .4]],
  spine_2: [14, [-.35, .35], [-.35, .5], [-.4, .4]],
  spine_3: [14, [-.35, .35], [-.35, .5], [-.4, .4]],
  neck: [3, [-.5, .5], [-.6, .6], [-.7, .7]],
  head: [2, [-.5, .5], [-.6, .6], [-.7, .7]],
  shoulder: [8, [-.35, .35], [-.5, .5], [-.1, .1]],
  arm: [1, [-1.9, 1.9], [-1.9, 1.9], [-1.4, 1.4]],
  elbow: [.8, [0, 0], [-.5, 2.2], [0, 0]],
  hand: [4, [-.5, .5], [-1.2, 1.2], [-1.4, 1.4]],
  leg: [1.2, [-.6, 1.2], [-2.3, .7], [-.8, .8]],
  knee: [.8, [0, 0], [-.05, 2.5], [0, 0]],
  foot: [3, [-.5, .5], [-.8, .8], [-.4, .4]],
  finger_1: [1, [-.3, .3], [-.4, 1.6], [0, 0]],
  finger_2: [1, [0, 0], [-.05, 1.8], [0, 0]],
  finger_3: [1.4, [0, 0], [-.05, 1.3], [0, 0]],
  thumb_1: [1, [-.6, .6], [-.6, .8], [-.5, .5]],
  thumb_2: [1, [-.1, .1], [-.4, 1], [0, 0]],
  thumb_3: [1.2, [0, 0], [-.3, 1.4], [0, 0]],
};

function rule(name) {
  if (JOINTS[name]) return JOINTS[name];
  const plain = name.replace(/^(left|right)_/, '');
  const digit = plain.match(/^hand_(thumb|index|middle|ring|pinky)_(\d)$/);
  if (digit) return JOINTS[`${digit[1] === 'thumb' ? 'thumb' : 'finger'}_${digit[2]}`];
  return JOINTS[plain];
}

export class Bend {
  // facing: the camera's right, up and back; eye: where it is.
  constructor(model, state, spots, facing, eye) {
    Object.assign(this, { model, state, spots, facing, eye });
    this.start = Float64Array.from(state.rotations);
    this.origin = [...state.translation];
    this.joints = model.restJoints(state);
    for (const s of spots) {
      s.joint = model.jointOf(s.spot);
      s.rests = s.spot.map(([v]) => model.restPoint(v, state));
    }
    const names = model.names, used = new Set();
    const local = spots.every((s) => /thumb|index|middle|ring|pinky/.test(names[s.joint]));
    // A finger turns by itself. Anything else can take the body along.
    for (const s of spots) {
      for (let j = s.joint; j >= 0; j = model.parents[j]) { if (local && !/thumb|index|middle|ring|pinky/.test(names[j])) break; used.add(j); }
    }
    this.pins = [];
    this.carry = !local;
    if (this.carry) {
      const bones = model.skeleton(state, this.joints);
      for (const side of ['left', 'right']) {
        const [leg, knee, foot, toe] = ['leg', 'knee', 'foot', 'toe_base'].map((n) => names.indexOf(`${side}_${n}`));
        if (spots.some((s) => s.joint === foot || s.joint === toe)) continue;
        // Pull a knee and its foot stays down while it can, then hangs below it.
        const firm = spots.some((s) => s.joint === leg || s.joint === knee) ? 60 : 2e6;
        for (const j of [leg, knee, foot]) used.add(j);
        // Three points fix a foot: ankle, ball, and one to the side.
        const across = turn(bones.turns[foot], [0.08, 0, 0]);
        for (const at of [bones.places[foot], bones.places[toe], add(bones.places[foot], across)]) {
          this.pins.push({ joint: foot, at, firm, local: turn(flip(bones.turns[foot]), sub(at, bones.places[foot])) });
        }
      }
    }
    this.used = [...used].filter((j) => rule(names[j])).sort((a, b) => a - b);
    // The range of each axis, widened to hold the pose the drag begins with: one that
    // came from elsewhere may lie outside, and should not snap back when touched.
    this.rules = this.used.map((j) => {
      const [stiff, ...ranges] = rule(names[j]);
      return [stiff, ranges.map(([low, high], a) => { const r = state.rotations[3 * j + a]; return [Math.min(low, r), Math.max(high, r)]; })];
    });
    this.slide = spots.some((s) => s.joint <= 1) ? 2 : 60;  // how unwilling the hips are to travel
    this.moving = new Set(spots.map((s) => s.joint));
  }

  // How bad the current pose is, and with `A` and `b` the step that would improve it.
  judge(goals, A, b) {
    const { model, state, used, rules, spots } = this;
    const n = 3 * used.length + (this.carry ? 3 : 0);
    const bones = model.skeleton(state, this.joints), turns = model.boneTurns(state, bones);
    let cost = 0;
    const demand = (want, weight, fill) => {
      cost += weight * want * want;
      if (!A) return;
      const row = fill(new Float64Array(n));
      for (let i = 0; i < n; i++) {
        if (!row[i]) continue;
        b[i] += weight * row[i] * want;
        for (let k = 0; k <= i; k++) A[i * n + k] += weight * row[i] * row[k];
      }
    };
    // Axes of each joint in the world.
    const axes = A && used.map((j) => {
      const p = model.parents[j], m = mul(p < 0 ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : bones.turns[p], model.frames[j]);
      return [[m[0], m[3], m[6]], [m[1], m[4], m[7]], [m[2], m[5], m[8]]];
    });
    const bring = (parts, at, goal, directions) => {
      const sweeps = A && used.map((j) => {
        let arm = [0, 0, 0];
        for (const [c, w, p] of parts) if (model.descends[j][c]) arm = add(arm, scale(sub(p, bones.places[j]), w));
        return arm;
      });
      for (const [axis, weight] of directions) demand(dot(axis, sub(goal, at)), weight, (row) => {
        sweeps.forEach((arm, u) => { for (let a = 0; a < 3; a++) row[3 * u + a] = dot(axis, cross(axes[u][a], arm)); });
        if (this.carry) for (let a = 0; a < 3; a++) row[3 * used.length + a] = axis[a];
        return row;
      });
    };
    // The point belongs on the line of sight through the hand. Where on that line is
    // nearly free: the hand says little about depth.
    const ahead = unit(sub(goals[0], this.eye));
    const right = unit(cross(ahead, this.facing[1])), up = cross(right, ahead);
    spots.forEach((s, i) => {
      const { at, parts } = model.posedSpot(s.spot, s.rests, state, bones, turns);
      bring(parts, at, goals[i], [[right, 3e5], [up, 3e5], [ahead, 3]].map(([v, w]) => [s.mirrored ? [-v[0], v[1], v[2]] : v, w]));
    });
    for (const pin of this.pins) {
      const at = add(bones.places[pin.joint], turn(bones.turns[pin.joint], pin.local));
      bring([[pin.joint, 1, at]], at, pin.at, [[[1, 0, 0], pin.firm], [[0, 1, 0], pin.firm], [[0, 0, 1], pin.firm]]);
    }
    // Stay near the pose the drag began with, and within what joints can do.
    const only = (i, want, weight) => { cost += weight * want * want; if (A) { A[i * n + i] += weight; b[i] += weight * want; } };
    used.forEach((j, u) => {
      const [stiff, ranges] = rules[u];
      for (let a = 0; a < 3; a++) {
        const now = state.rotations[3 * j + a], [low, high] = ranges[a];
        only(3 * u + a, this.start[3 * j + a] - now, stiff * 0.05);
        if (low === high || now < low || now > high) only(3 * u + a, Math.min(Math.max(now, low), high) - now, 4e3);
      }
    });
    if (this.carry) for (let a = 0; a < 3; a++) only(3 * used.length + a, this.origin[a] - state.translation[a], this.slide);
    return cost;
  }

  // Steps towards the best pose. Turning joints moves planted feet a little before the
  // next step puts them back, so a few steps may look worse on the way; the best pose
  // found is what counts, and a dead end is left by going back to it more carefully.
  // Returns whether it is done: a hard pose takes more than one picture.
  to(moved) {
    const { state, used, spots } = this;
    const n = 3 * used.length + (this.carry ? 3 : 0);
    const goals = spots.map((s) => add(s.from, s.mirrored ? [-moved[0], moved[1], moved[2]] : moved));
    const until = performance.now() + 8;
    const measure = () => { const A = new Float64Array(n * n), b = new Float64Array(n); return { A, b, cost: this.judge(goals, A, b), rotations: Float64Array.from(state.rotations), translation: [...state.translation] }; };
    let best = measure(), here = best, caution = 1e-3, worse = 0, done = false;
    this.rounds = 0;
    while (!done && performance.now() < until) {
      this.rounds++;
      const L = Float64Array.from(here.A), step = Float64Array.from(here.b);
      for (let i = 0; i < n; i++) L[i * n + i] += caution;
      solveDense(L, n, step);
      let largest = 0;
      for (const v of step) largest = Math.max(largest, Math.abs(v));
      const ease = Math.min(1, 0.35 / largest);
      used.forEach((j, u) => {
        const by = [step[3 * u] * ease, step[3 * u + 1] * ease, step[3 * u + 2] * ease];
        state.rotations.set(axisAngle(mul(rotation(by), rotation(state.rotations.subarray(3 * j, 3 * j + 3)))), 3 * j);
      });
      if (this.carry) for (let a = 0; a < 3; a++) state.translation[a] += step[3 * used.length + a] * ease;
      here = measure();
      if (here.cost < best.cost) {
        done = caution < 1e-2 && best.cost - here.cost < 1e-4 * best.cost + 1e-7;
        best = here; worse = 0; caution = Math.max(caution / 4, 1e-4);
      } else if (++worse > 4 || largest < 1e-4) {
        done = caution > 1e3 || largest < 1e-4;
        state.rotations.set(best.rotations); state.translation = [...best.translation];
        here = best; worse = 0; caution *= 12;
      }
    }
    state.rotations.set(best.rotations); state.translation = [...best.translation];
    this.cost = best.cost;
    return done;
  }
}
