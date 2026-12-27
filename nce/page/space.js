// numbers for places and directions, and 4 x 4 matrices written column by column as WebGL wants them
export const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const long = (a) => Math.hypot(...a);
export const unit = (a) => {
  const l = long(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

export function multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) out[4 * c + r] += a[4 * k + r] * b[4 * c + k];
  return out;
}

export function lookAt(eye, to) {
  const z = unit(add(eye, to, -1)),
    x = unit(cross([0, 1, 0], z)),
    y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
}

export function perspective(open, wide, near, far) {
  const f = 1 / Math.tan(open / 2);
  return new Float32Array([f / wide, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0]);
}

export const box = (half, near, far) =>
  new Float32Array([1 / half, 0, 0, 0, 0, 1 / half, 0, 0, 0, 0, 2 / (near - far), 0, 0, 0, (far + near) / (near - far), 1]);

/** where a ray meets a triangle: how far along the ray, or Infinity */
export function meet(from, way, a, b, c) {
  const e = add(b, a, -1),
    f = add(c, a, -1),
    p = cross(way, f),
    d = dot(e, p);
  if (Math.abs(d) < 1e-12) return Infinity;
  const s = add(from, a, -1),
    u = dot(s, p) / d;
  if (u < 0 || u > 1) return Infinity;
  const q = cross(s, e),
    v = dot(way, q) / d;
  if (v < 0 || u + v > 1) return Infinity;
  const t = dot(f, q) / d;
  return t > 0.01 ? t : Infinity;
}
