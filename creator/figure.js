// Alex as every page of the series draws them: skin, eyes, lashes and hair come from NeuralShaders. This page works out where the points are (gpu.js); here they
// are handed over. The model file and examples/alex.glb hold the same points, so for each point of the one its twin in the other is looked up once.
const LIVE = 'https://dragonlord1998.github.io/NeuralShaders/src/index.js';

// NeuralShaders lies beside this repo, online as well as in the folder of somebody who has all of them; else it comes from its page.
export async function shaders() {
  try { return await import('../../NeuralShaders/src/index.js'); } catch { return import(LIVE); }
}
export async function loadFigure() {
  const kit = await shaders(), beside = new URL('../examples/', import.meta.url).href;
  const get = async (address) => {
    // the character itself lies in this repo, wherever it stands
    const answer = await fetch(/\/examples\/[^/]+\.glb$/.test(address) ? beside + address.split('/').pop() : address);
    if (!answer.ok) throw new Error(`${address.split('/').pop()} did not arrive. Reload the page.`);
    return answer.arrayBuffer();
  };
  return { kit, mesh: (await kit.readPerson('alex', get)).mesh };
}

// What the surface says is turned back through the bones: NeuralShaders moves the points by the bones itself, and so it knows where the head, the eyes and the
// hair are. Only the difference to the figure as it was sent counts, so finer things that NeuralShaders does to the face stay.
const CARRY = /* wgsl */`
struct Given { slide: vec4f, eyes: array<vec4f, 2> }  // how far each eye was carried by the sliders
@group(0) @binding(0) var<uniform> given: Given;
@group(0) @binding(1) var<storage, read> home: array<f32>;
@group(0) @binding(2) var<storage, read> hang: array<vec4u>;
@group(0) @binding(3) var<storage, read> bones: array<vec4f>;
@group(0) @binding(4) var<storage, read> posed: array<vec4f>;
@group(0) @binding(5) var<storage, read> normals: array<vec4f>;
@group(0) @binding(6) var<storage, read> twin: array<array<vec4f, 2>>;  // place, which point; direction, 1 or 2 for the eyes
@group(0) @binding(7) var<storage, read_write> at: array<f32>;
@compute @workgroup_size(64) fn carry(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= arrayLength(&twin)) { return; }
  let own = twin[i]; let o = 6u * i;
  var off = vec3f(0); var lean = vec3f(0);
  if (own[1].w > 0) { off = given.eyes[u32(own[1].w) - 1u].xyz; }
  else {
    var a = vec4f(0); var b = vec4f(0); var c = vec4f(0);
    for (var k = 0u; k < 4u; k++) {
      let j = 3u * ((hang[i][k / 2u] >> (16u * (k % 2u))) & 65535u); let w = f32((hang[i][2u + k / 2u] >> (16u * (k % 2u))) & 65535u) / 65535;
      a += w * bones[j]; b += w * bones[j + 1u]; c += w * bones[j + 2u];
    }
    // the inverse of the three rows, by their cross products
    let x = cross(b.xyz, c.xyz); let y = cross(c.xyz, a.xyz); let z = cross(a.xyz, b.xyz); let whole = dot(a.xyz, x);
    let v = bitcast<u32>(own[0].w); let p = posed[v].xyz + given.slide.xyz - vec3f(a.w, b.w, c.w); let n = normals[v].xyz;
    if (whole > 0.05) {
      off = (x * p.x + y * p.y + z * p.z) / whole - own[0].xyz;
      lean = normalize(x * n.x + y * n.y + z * n.z) - own[1].xyz;
    }
  }
  let to = normalize(vec3f(home[o + 3u], home[o + 4u], home[o + 5u]) + lean);
  for (var k = 0u; k < 3u; k++) { at[o + k] = home[o + k] + off[k]; at[o + 3u + k] = to[k]; }
}`;

const turnBy = (x, y) => {  // up, then to the left: how far off the way ahead
  const a = Math.atan(x), b = Math.atan(y), [c, s, d, t] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)];
  return [c, -s * t, s * d, 0, d, t, -s, -c * t, c * d];
};

// surface: { posed, normals }, four numbers for each point of the model
export async function createFigure(device, options, model, { kit, mesh }, surface) {
  const drawn = await kit.createCharacter(device, options, mesh), { card } = drawn, U = GPUBufferUsage;
  const n = mesh.points.length / 3, sent = model.sent(), stands = model.standing(sent), sentJoints = model.restJoints(sent), sentEyes = model.balls(sent);
  const like = twins(mesh, stands, model.uv), facing = directions(model, stands);
  const eyes = new Uint8Array(n), [, from, to] = mesh.parts.find(([name]) => name === 'eyes');
  for (let f = 3 * from; f < 3 * to; f++) eyes[mesh.faces[f]] = mesh.points[3 * mesh.faces[f]] > 0 ? 1 : 2;
  const own = new Float32Array(8 * n), which = new Uint32Array(own.buffer);
  for (let i = 0; i < n; i++) { const v = 3 * like[i]; own.set([stands[v], stands[v + 1], stands[v + 2], 0, facing[v], facing[v + 1], facing[v + 2], eyes[i]], 8 * i); which[8 * i + 3] = like[i]; }
  const put = (data, usage) => { const b = device.createBuffer({ size: data.byteLength, usage: usage | U.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };
  const given = put(new Float32Array(12), U.UNIFORM);
  const pipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: CARRY }), entryPoint: 'carry' } });
  const group = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [given, put(card.home, U.STORAGE), card.hang, card.bones, surface.posed, surface.normals, put(own, U.STORAGE), card.at].map((buffer, binding) => ({ binding, resource: { buffer } })) });

  const homeNormals = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) homeNormals.set(card.home.subarray(6 * i + 3, 6 * i + 6), 3 * i);
  // The bones of the file, and of which joint of the model each is. Eyes hang on the head and turn by themselves.
  const joint = mesh.joints.map((name) => model.names.indexOf(name)), head = model.names.indexOf('head'), look = { eye_l: 0, eye_r: 1 };
  const matrices = new Float32Array(12 * mesh.joints.length), rows = new Float32Array(12 * model.D);
  const shift = new Float64Array(3 * model.J), by = new Float32Array(3 * n), soft = new Float32Array(3 * n), swell = [[0, 0, 0], [0, 0, 0]];
  let changed = false, plain = true;

  return {
    drawn, like,
    // state: the figure to show, slide: how far it is carried. form: its shape is another one
    pose(state, slide, form) {
      const { joints } = model.boneMatrices(state, rows);
      if (form) for (let a = 0; a < shift.length; a++) shift[a] = joints[a] - sentJoints[a];
      const way = (m, o, x) => [0, 1, 2].map((r) => m[o + 4 * r] * x[0] + m[o + 4 * r + 1] * x[1] + m[o + 4 * r + 2] * x[2]);
      if (form) {
        const now = model.balls(state);
        now.forEach((p, e) => { swell[e] = p.map((v, a) => v - sentEyes[e][a] - shift[3 * head + a]); });
      }
      const gaze = model.gaze(state);
      mesh.joints.forEach((name, k) => {
        const j = joint[k] < 0 ? head : joint[k], o = 12 * j, go = way(rows, o, shift.subarray(3 * j, 3 * j + 3)), to = 12 * k;
        matrices.set(rows.subarray(o, o + 12), to);
        for (let r = 0; r < 3; r++) matrices[to + 4 * r + 3] += go[r] + slide[r];
        if (joint[k] >= 0) return;
        // Not as far as eyes can turn: what comes out from under the lids then is made for being covered, and dark.
        const e = look[name], c = sentEyes[e].map((v, a) => v + swell[e][a]), t = turnBy(0.6 * gaze[0], 0.55 * gaze[1]), q = [0, 1, 2].map((r) => c[r] - (t[3 * r] * c[0] + t[3 * r + 1] * c[1] + t[3 * r + 2] * c[2]));
        const h = matrices.slice(to, to + 12), m = way(h, 0, q);
        for (let r = 0; r < 3; r++) { for (let a = 0; a < 3; a++) matrices[to + 4 * r + a] = h[4 * r] * t[a] + h[4 * r + 1] * t[3 + a] + h[4 * r + 2] * t[6 + a]; matrices[to + 4 * r + 3] = h[4 * r + 3] + m[r]; }
      });
      drawn.pose(matrices);
      device.queue.writeBuffer(given, 0, new Float32Array([...slide, 0, ...swell[0], 0, ...swell[1], 0]));
      if (form) {
        // Lashes, eyebrows and what the hair lies on need to know the new shape on the processor as well.
        const p = model.standing(state);
        for (let i = 0; i < n; i++) {
          const o = 3 * i, v = 3 * like[i];
          if (eyes[i]) { by.set(swell[eyes[i] - 1], o); continue; }
          let x = p[v] - stands[v], y = p[v + 1] - stands[v + 1], z = p[v + 2] - stands[v + 2];
          for (let k = 0; k < 4; k++) { const w = mesh.weights[4 * i + k]; if (w) { const j = 3 * Math.max(joint[mesh.bones[4 * i + k]], 0); x -= w * shift[j]; y -= w * shift[j + 1]; z -= w * shift[j + 2]; } }
          by[o] = x; by[o + 1] = y; by[o + 2] = z;
        }
        drawn.offset(by, homeNormals);
        plain = true;
      }
      changed = true;
    },
    // Flesh that hangs and sways: the hair on it goes along. carried(v): how far it moves a point of the model, in the room
    sway(carried) {
      const moves = drawn.hair?.moves; if (!moves) return;
      if (plain) { soft.set(by); plain = false; }
      for (const i of moves.stops.like) {
        const d = carried(like[i]), o = 12 * mesh.bones[4 * i];
        for (let a = 0; a < 3; a++) soft[3 * i + a] = by[3 * i + a] + matrices[o + a] * d[0] + matrices[o + 4 + a] * d[1] + matrices[o + 8 + a] * d[2];
      }
      moves.offset(soft);
    },
    // The body is suddenly somewhere else: the hair begins again, combed.
    comb() { const moves = drawn.hair?.moves; if (moves) { moves.first = true; moves.quiet = 0; } },
    // Before the picture. moved: the surface itself was worked out anew
    prepare(encoder, frame, moved) {
      if (changed || moved) {
        const pass = encoder.beginComputePass(); pass.setPipeline(pipe); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(n / 64)); pass.end();
        changed = false;
      }
      drawn.prepare(encoder, frame);
    },
  };
}

// For each point of the file the one of the model in the same place. Seams have two there: then the one with the same place in the picture.
function twins(mesh, stands, uv) {
  const cell = 0.004, cells = new Map(), key = (x, y, z) => x * 4000003 + y * 2003 + z, of = (p, o) => [0, 1, 2].map((a) => Math.floor(p[o + a] / cell) + 700);
  for (let v = 0; v < stands.length / 3; v++) { const k = key(...of(stands, 3 * v)); cells.has(k) ? cells.get(k).push(v) : cells.set(k, [v]); }
  return Uint32Array.from({ length: mesh.points.length / 3 }, (_, i) => {
    const p = mesh.points.subarray(3 * i, 3 * i + 3), [x, y, z] = of(p, 0); let best = -1, least = Infinity;
    for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) for (const v of cells.get(key(x + a, y + b, z + c)) || []) {
      const off = Math.hypot(p[0] - stands[3 * v], p[1] - stands[3 * v + 1], p[2] - stands[3 * v + 2]) + 5e-4 * Math.min(1, Math.hypot(mesh.uv[2 * i] - uv[2 * v], mesh.uv[2 * i + 1] - uv[2 * v + 1]));
      if (off < least) { least = off; best = v; }
    }
    if (least > 1.5e-3) throw new Error('examples/alex.glb and creator/data/alex.bin are not the same Alex.');
    return best;
  });
}
// Which way the skin faces, the same sum as NORMALS in gpu.js.
function directions({ triangles: t, fan, fan_starts: starts }, x) {
  const out = new Float32Array(x.length);
  for (let v = 0; v < x.length / 3; v++) {
    let a = 0, b = 1e-20, c = 0;
    for (let i = starts[v]; i < starts[v + 1]; i++) {
      const [p, q, r] = [0, 1, 2].map((k) => 3 * t[3 * fan[i] + k]), e = [x[q] - x[p], x[q + 1] - x[p + 1], x[q + 2] - x[p + 2]], f = [x[r] - x[p], x[r + 1] - x[p + 1], x[r + 2] - x[p + 2]];
      a += e[1] * f[2] - e[2] * f[1]; b += e[2] * f[0] - e[0] * f[2]; c += e[0] * f[1] - e[1] * f[0];
    }
    const l = Math.hypot(a, b, c); out.set([a / l, b / l, c / l], 3 * v);
  }
  return out;
}
