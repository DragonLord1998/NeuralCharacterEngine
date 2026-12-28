// Bones for pictures: thirty moments a second are blended, so that sixty pictures or more look smooth.
const LATE = 1.3 / 30, // seconds that the picture is behind the newest moment: a little more than one
  JUMP = 0.4, // seconds; if the picture is further away from where it should be, it goes there at once
  KEPT = 6; // moments

export class Moments {
  #all = [];
  #shown = null;

  clear() {
    this.#all = [];
    this.#shown = null;
  }

  /** moment: { time, bones, ... }, bones x 12 numbers */
  add(moment) {
    this.#all.push(moment);
    if (this.#all.length > KEPT) this.#all.shift();
  }

  /** dt: seconds since the last picture -> { time, bones, from, to }: how all bones lie at that time, and the moments before and after it.
   *  null as long as there is none */
  at(dt) {
    const last = this.#all.at(-1);
    if (!last) return null;
    const goal = last.time - LATE;
    if (this.#shown === null || Math.abs(goal - this.#shown) > JUMP) this.#shown = goal;
    // the clock of the picture goes a little faster or slower instead of jumping
    this.#shown += dt * (1 + Math.max(-0.5, Math.min(0.5, (goal - this.#shown) * 6)));
    const time = Math.min(this.#shown, last.time);
    while (this.#all.length > 2 && this.#all[1].time <= time) this.#all.shift();
    const [from, to = from] = this.#all,
      u = to.time > from.time ? Math.max(0, Math.min(1, (time - from.time) / (to.time - from.time))) : 1,
      bones = to.bones.slice();
    // whoever takes something into a hand has more bones than a moment ago: the new ones begin where they are
    if (from.bones.length === bones.length) for (let i = 0; i < bones.length; i++) bones[i] = from.bones[i] + (to.bones[i] - from.bones[i]) * u;
    return { time, bones, from, to };
  }
}

/** bones of somebody in the middle of a room, facing +z -> the same at a place: x, z, angle */
export function standing(bones, [x, z, angle]) {
  const c = Math.cos(angle),
    s = Math.sin(angle),
    out = Float32Array.from(bones);
  for (let i = 0; i < out.length; i += 12)
    for (let k = 0; k < 4; k++) {
      const a = bones[i + k],
        b = bones[i + 8 + k];
      out[i + k] = c * a + s * b + (k === 3 ? x : 0);
      out[i + 8 + k] = c * b - s * a + (k === 3 ? z : 0);
    }
  return out;
}
