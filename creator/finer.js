// Finer skin for the picture only. The points of the body are up to 10 cm apart on the legs, so an outline has corners. Here every side of a triangle that is
// longer than LONGEST gets a new point in its middle, up to four times over; the graphics card puts it on the curve that fits the skin at both ends (PN triangles,
// Vlachos and others 2001). Everything else, softness, muscles, clicking and saving, goes on with the points Alex was made with.
const LONGEST = 0.009;  // metres
const TIMES = 4;

const BETWEEN = /* wgsl */`
struct Range { first: u32, count: u32, made: u32, none: u32 }
@group(0) @binding(0) var<uniform> range: Range;
@group(0) @binding(1) var<storage, read> ends: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> points: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> normals: array<vec4f>;
@compute @workgroup_size(64) fn between(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= range.count) { return; }
  let i = range.first + id.x; let e = ends[i - range.made];
  let a = points[e.x]; let b = points[e.y]; let p = normals[e.x]; let q = normals[e.y];
  let d = b.xyz - a.xyz; let far = max(dot(d, d), 1e-12);
  // Across a sharp fold there is no smooth curve: there the new point stays on the straight line.
  let even = smoothstep(0.0, 0.5, dot(p.xyz, q.xyz));
  var off = (dot(d, q.xyz) * q.xyz - dot(d, p.xyz) * p.xyz) / 8;
  off *= even * min(1.0, 0.2 * sqrt(far) / max(length(off), 1e-9));
  points[i] = vec4f((a.xyz + b.xyz) / 2 + off, (a.w + b.w) / 2);
  // The light goes on falling as between the old points: a truer direction shows every unevenness of the triangles as a ripple.
  normals[i] = vec4f(normalize(p.xyz + q.xyz + vec3f(0, 1e-9, 0)), (p.w + q.w) / 2);
}`;

// Where the new points go: pairs of ends, triangles, and the part of each material. `which` says for a material whether it is refined.
export function split(model, which) {
  const { vertices: V, meta } = model, home = Array.from(model.points.subarray(0, 4 * V)), ends = [], levels = [];
  let parts = meta.draws.map((d) => ({ material: d.material, refined: which(meta.materials[d.material]), list: model.triangles.subarray(d.first, d.first + d.count) }));
  const long = (a, b) => (home[4 * a] - home[4 * b]) ** 2 + (home[4 * a + 1] - home[4 * b + 1]) ** 2 + (home[4 * a + 2] - home[4 * b + 2]) ** 2 > LONGEST * LONGEST;
  for (let time = 0; time < TIMES; time++) {
    const first = V + ends.length / 2, known = new Map();
    const middle = (a, b) => {
      if (!long(a, b)) return -1;
      const [p, q] = a < b ? [a, b] : [b, a], key = p * 4194304 + q; let m = known.get(key);
      if (m === undefined) { m = V + ends.length / 2; known.set(key, m); ends.push(p, q); for (let k = 0; k < 4; k++) home.push((home[4 * p + k] + home[4 * q + k]) / 2); }
      return m;
    };
    parts = parts.map((part) => {
      if (!part.refined) return part;
      const out = [];
      for (let t = 0; t < part.list.length; t += 3) {
        let [a, b, c] = [part.list[t], part.list[t + 1], part.list[t + 2]], [x, y, z] = [middle(a, b), middle(b, c), middle(c, a)];
        const n = (x >= 0) + (y >= 0) + (z >= 0);
        if (n === 0) { out.push(a, b, c); continue; }
        if (n === 3) { out.push(a, x, z, x, b, y, z, y, c, x, y, z); continue; }
        while (n === 1 ? x < 0 : z >= 0) [a, b, c, x, y, z] = [b, c, a, y, z, x]; // turned so that the first side is split, or the last is not
        if (n === 1) out.push(a, x, c, x, b, c); else out.push(x, b, y, a, x, y, a, y, c);
      }
      return { ...part, list: out };
    });
    const count = V + ends.length / 2 - first; if (!count) break;
    levels.push({ first, count });
  }
  const triangles = new Uint32Array(parts.reduce((n, p) => n + p.list.length, 0)); let at = 0;
  const draws = parts.map((p) => { triangles.set(p.list, at); const d = { material: p.material, first: at, count: p.list.length }; at += d.count; return d; });
  return { points: V + ends.length / 2, ends: Uint32Array.from(ends), levels, triangles, draws };
}

// The same for what a point carries that never changes: `size` numbers each. whole: numbers of 0 to 255.
export function spread(values, size, plan, V, unit = false) {
  const out = new values.constructor(plan.points * size), whole = values instanceof Uint8Array; out.set(values.subarray(0, V * size));
  for (let i = V, e = 0; i < plan.points; i++, e += 2) {
    const [a, b] = [plan.ends[e] * size, plan.ends[e + 1] * size]; let l = 0;
    for (let k = 0; k < size; k++) { const v = (out[a + k] + out[b + k]) / 2; out[i * size + k] = whole ? Math.round(v) : v; l += v * v; }
    if (unit && l > 1e-12) for (let k = 0; k < size; k++) out[i * size + k] /= Math.sqrt(l);
  }
  return out;
}

export async function makeFiner({ device, model, posed, normals }) {
  const S = GPUBufferUsage, V = model.vertices, plan = split(model, (m) => m.kind === 1 || m.name === 'Suit');
  const put = (a, usage) => { const b = device.createBuffer({ size: a.byteLength, usage: usage | S.COPY_DST }); device.queue.writeBuffer(b, 0, a); return b; };
  const own = () => device.createBuffer({ size: plan.points * 16, usage: S.STORAGE | S.VERTEX | S.COPY_DST | S.COPY_SRC }), points = own(), ways = own(), ends = put(plan.ends, S.STORAGE);
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: BETWEEN }), entryPoint: 'between' } });
  const groups = plan.levels.map(({ first, count }) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [put(new Uint32Array([first, count, V, 0]), S.UNIFORM), ends, points, ways].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
  const soft = device.createBuffer({ size: plan.points * 4, usage: S.VERTEX | S.COPY_DST });
  return {
    plan, points, normals: ways, soft, triangles: put(plan.triangles, S.INDEX), draws: plan.draws,
    uv: put(spread(model.uv, 2, plan, V), S.VERTEX), home: put(spread(model.points, 4, plan, V), S.VERTEX), sides: put(spread(model.soft_normals, 3, plan, V, true), S.VERTEX), marks: put(spread(model.skin_marks, 8, plan, V), S.VERTEX),
    softness: (values) => device.queue.writeBuffer(soft, 0, spread(values, 4, plan, V)),
    step(encoder) {
      encoder.copyBufferToBuffer(posed, 0, points, 0, V * 16); encoder.copyBufferToBuffer(normals, 0, ways, 0, V * 16);
      const pass = encoder.beginComputePass(); pass.setPipeline(pipeline);
      groups.forEach((g, i) => { pass.setBindGroup(0, g); pass.dispatchWorkgroups(Math.ceil(plan.levels[i].count / 64)); });
      pass.end();
    },
  };
}
