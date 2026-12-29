// Everything on the graphics card: building the surface from the parameters, the room and the
// marks of the tools, and finding which spot of the surface lies under the pointer. How Alex
// looks is not decided here: see figure.js.

import { createFigure } from './figure.js';
import { SCENE } from './scene.js';

const BUILD = /* wgsl */`
struct Block { data: u32, vertices: u32, stride: u32, coefficients: u32, list: u32 }
@group(0) @binding(0) var<uniform> block: Block;
@group(0) @binding(1) var<storage, read> basis: array<u32>;
@group(0) @binding(2) var<storage, read> lists: array<u32>;
@group(0) @binding(3) var<storage, read> coefficients: array<f32>;
@group(0) @binding(4) var<storage, read_write> rest: array<vec4f>;

// Adds one family of parameters. Two parameters fill three words of the basis.
@compute @workgroup_size(64) fn blend(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= block.vertices) { return; }
  var at = block.data + id.x * (block.stride / 2u) * 3u;
  var sum = vec3f(0);
  for (var c = 0u; c < block.stride; c += 2u) {
    let a = unpack2x16snorm(basis[at]); let b = unpack2x16snorm(basis[at + 1u]); let d = unpack2x16snorm(basis[at + 2u]);
    sum += coefficients[block.coefficients + c] * vec3f(a, b.x) + coefficients[block.coefficients + c + 1u] * vec3f(b.y, d);
    at += 3u;
  }
  let v = lists[block.list + id.x];
  rest[v] = vec4f(rest[v].xyz + sum, 1);
}`;

const POSE = /* wgsl */`
struct Lit { joints: vec4i, follows: array<vec4i, 22>, balls: array<vec4f, 2> }
@group(0) @binding(0) var<storage, read> rest: array<vec4f>;
@group(0) @binding(1) var<storage, read> bones: array<vec2u>;
@group(0) @binding(2) var<storage, read> strength: array<array<f32, 8>>;
@group(0) @binding(3) var<storage, read> matrices: array<mat3x4f>;
@group(0) @binding(4) var<storage, read_write> posed: array<vec4f>;
@group(0) @binding(5) var<uniform> lit: Lit;
@group(0) @binding(6) var<storage, read> flesh: array<vec4f>;  // offset; w: softness. After its points: how far muscles lift the skin, a number a vertex
@group(0) @binding(7) var<storage, read> links: array<array<u32, 8>>;  // 8 points, 8 shares. After them: which way the skin rises, a number a vertex
@group(0) @binding(8) var<storage, read> softness: array<u32>;

fn unfold(e: vec2f) -> vec3f { var v = vec3f(e, 1 - abs(e.x) - abs(e.y)); if (v.z < 0) { let s = select(vec2f(-1), vec2f(1), v.xy >= vec2f(0)); v = vec3f((vec2f(1) - abs(v.yx)) * s, v.z); } return normalize(v); }
fn half(v: u32, k: u32) -> u32 { return (links[v][k / 2u] >> (16u * (k % 2u))) & 65535u; }

@compute @workgroup_size(64) fn pose(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&rest)) { return; }
  var p = rest[id.x];
  // Lids slide over the ball of the eye and never sink into it.
  let lid = (softness[id.x] >> 8u) & 255u;
  if (lid > 0u) {
    let ball = lit.balls[select(0u, 1u, p.x < 0)]; let off = p.xyz - ball.xyz; let need = ball.w + f32(lid) / 255e3;
    let far = length(off);
    if (far < need) { p = vec4f(ball.xyz + off / max(far, 1e-9) * need, 1); }
  }
  // Muscles that work lift the skin, see strength.js.
  let many = arrayLength(&rest); let lifts = arrayLength(&flesh) - (many + 3u) / 4u;
  let lift = flesh[lifts + id.x / 4u][id.x % 4u];
  if (lift != 0) { p = vec4f(p.xyz + lift * unfold(unpack2x16snorm(links[many + id.x / 8u][id.x % 8u])), p.w); }
  var at = vec3f(0); var glow = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let w = strength[id.x][k];
    if (w == 0) { continue; }
    let d = (bones[id.x][k / 4u] >> (8u * (k % 4u))) & 255u;
    at += w * (p * matrices[d]);
    if (any(lit.joints == vec4i(lit.follows[d / 4u][d % 4u]))) { glow += w; }
  }
  // Soft parts are carried by the flesh, see soft.js.
  let own = f32(softness[id.x] & 255u) / 255;
  if (own > 0) {
    var by = vec4f(0);
    for (var k = 0u; k < 8u; k++) { by += f32(half(id.x, 8u + k)) / 65535 * flesh[half(id.x, k)]; }
    at += by.xyz * min(1.0, 1.6 * own / max(by.w, 1e-4));
  }
  posed[id.x] = vec4f(at, glow);
}`;

const NORMALS = /* wgsl */`
@group(0) @binding(0) var<storage, read> posed: array<vec4f>;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> fan: array<u32>;
@group(0) @binding(3) var<storage, read> starts: array<u32>;
@group(0) @binding(4) var<storage, read_write> normals: array<vec4f>;

@compute @workgroup_size(64) fn normal(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&posed)) { return; }
  var sum = vec3f(0);
  for (var i = starts[id.x]; i < starts[id.x + 1u]; i++) {
    let t = 3u * fan[i];
    let a = posed[triangles[t]].xyz;
    sum += cross(posed[triangles[t + 1u]].xyz - a, posed[triangles[t + 2u]].xyz - a);
  }
  let n = normalize(sum + vec3f(0, 1e-20, 0));
  // How tightly it is curved here: 1 over the radius in metres, from how far the neighbours lie below.
  let here = posed[id.x].xyz; var bend = 0.0; var way = 1e-6;
  for (var i = starts[id.x]; i < starts[id.x + 1u]; i++) { for (var k = 0u; k < 3u; k++) {
    let e = posed[triangles[3u * fan[i] + k]].xyz - here; let far = length(e);
    if (far > 1e-6) { bend -= 2 * dot(n, e) / far; way += far; }
  } }
  normals[id.x] = vec4f(n, clamp(bend / way, -300, 300));
}`;


const LIGHT = SCENE + /* wgsl */`
@group(0) @binding(1) var shade: texture_depth_2d;
@group(0) @binding(2) var nearer: sampler_comparison;
fn lightOn(at: vec3f, normal: vec3f) -> f32 {
  let p = scene.light * vec4f(at + normal * 0.004, 1);
  let uv = p.xy * vec2f(0.5, -0.5) + 0.5;
  var sum = 0.0;
  for (var y = -1.5; y < 2; y += 1) { for (var x = -1.5; x < 2; x += 1) {
    sum += textureSampleCompareLevel(shade, nearer, uv + vec2f(x, y) * 1.3 / 1024, p.z - 0.0008);
  } }
  if (any(abs(p.xy) > vec2f(0.99))) { return 1.0; }
  return sum / 16;
}
fn wall(y: f32) -> vec3f { return mix(vec3f(0.30, 0.36, 0.40), vec3f(0.52, 0.59, 0.62), smoothstep(0.0, 1.0, y)); }
fn finish(c: vec3f) -> vec4f {
  let soft = c * (1 + c * 0.12) / (1 + c * 0.42);
  return vec4f(pow(soft, vec3f(1 / 2.2)), 1);
}
`;

const DRAW = LIGHT + /* wgsl */`
// What the tools show on the body: the dye where a pull will reach or which part will turn, and painted softness. Laid over the finished picture.
struct Out { @builtin(position) clip: vec4f, @location(0) normal: vec3f, @location(1) home: vec3f, @location(2) glow: f32, @location(3) soft: f32 }
@vertex fn body(@location(0) posed: vec4f, @location(1) normal: vec4f, @location(2) home: vec4f, @location(3) soft: vec4f) -> Out {
  // A hair's breadth nearer, as the picture under it may differ by that.
  let at = posed.xyz + scene.slide.xyz; let to = scene.eye.xyz - at;
  return Out(scene.view * vec4f(at + to / max(length(to), 1e-6) * min(0.0025, 0.004 * length(to)), 1), normal.xyz, home.xyz, posed.w, soft.x);
}
const DYE = vec3f(0.035, 0.10, 0.62);
const SOFT = vec3f(0.0, 0.33, 0.27);
@fragment fn marks(i: Out) -> @location(0) vec4f {
  // Painted softness, with a line at every quarter like heights on a map.
  let q = i.soft * 4;
  let line = (1 - smoothstep(0.5, 1.4, abs(fract(q + 0.5) - 0.5) / max(fwidth(q), 1e-5))) * step(0.5, q) * step(q, 3.9);
  let painted = scene.fill.w * max(pow(i.soft, 0.7) * 0.88, line * 0.95);
  var d = 1e3;
  for (var s = 0; s < 2; s++) { if (scene.spots[s].w > 0) { d = min(d, distance(i.home, scene.spots[s].xyz)); } }
  let width = max(fwidth(d), 1e-6); var dye = 0.0; var ring = 0.0;
  if (scene.mark.z == 1 || scene.mark.z == 3) {
    let far = d / scene.mark.x;
    dye = exp(-2 * far * far) * 0.62 * smoothstep(1.7, 0.9, far);
    ring = (1 - smoothstep(0.6, 1.6, abs(d - scene.mark.x) / width)) * 0.75;
    if (scene.mark.z == 3) { dye *= 0.25; }
  } else if (scene.mark.z == 2) { dye = i.glow * 0.42; }
  let blue = max(dye, ring) * scene.mark.y;
  let all = 1 - (1 - painted) * (1 - blue);
  if (all < 0.002) { discard; }
  let light = 0.40 + 1.5 * max(dot(normalize(i.normal), scene.sun.xyz), 0);
  return vec4f(finish((SOFT * painted * (1 - blue) + DYE * blue) / all * light).rgb, 1) * all;
}

struct Floor { @builtin(position) clip: vec4f, @location(0) at: vec3f }
@vertex fn ground(@builtin(vertex_index) i: u32) -> Floor {
  let c = vec2f(f32(i & 1u), f32(i >> 1u)) * 2 - 1;
  var o: Floor;
  o.at = vec3f(c.x * 1.6, scene.slide.w, c.y * 1.6);
  o.clip = scene.view * vec4f(o.at, 1);
  return o;
}
@fragment fn groundColour(i: Floor) -> @location(0) vec4f {
  let r = length(i.at.xz);
  // A turntable: rings every 25 cm.
  let line = abs(fract(r / 0.25 + 0.5) - 0.5) * 0.25 / max(fwidth(r), 1e-5);
  let rim = (1 - smoothstep(0.5, 1.5, line)) * step(0.1, r) * 0.16;
  let dark = (1 - lightOn(i.at, vec3f(0, 1, 0))) * 0.42;
  let near = exp(-r * r * 9) * 0.22;
  let fade = smoothstep(1.52, 0.7, r) * select(0.25, 1.0, scene.eye.y > i.at.y);
  return vec4f(vec3f(0.03, 0.05, 0.08) , clamp(dark + rim + near, 0, 1) * fade);
}

struct Wall { @builtin(position) clip: vec4f, @location(0) y: f32 }
@vertex fn backdrop(@builtin(vertex_index) i: u32) -> Wall {
  let c = vec2f(f32(i & 1u) * 4 - 1, f32(i >> 1u) * 4 - 1);
  return Wall(vec4f(c, 1, 1), c.y * 0.5 + 0.5);
}
@fragment fn backColour(i: Wall) -> @location(0) vec4f { return finish(wall(i.y)); }
`;

// One pixel, looking exactly through the pointer. Says which triangle, and where in it.
const PICK = /* wgsl */`
struct Aim { view: mat4x4f, slide: vec4f }
@group(0) @binding(0) var<uniform> aim: Aim;
@group(0) @binding(1) var<storage, read> posed: array<vec4f>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
struct Out { @builtin(position) clip: vec4f, @location(0) @interpolate(flat) triangle: u32, @location(1) shares: vec2f }
@vertex fn point(@builtin(vertex_index) i: u32) -> Out {
  var o: Out;
  o.clip = aim.view * vec4f(posed[triangles[i]].xyz + aim.slide.xyz, 1);
  o.triangle = i / 3u;
  o.shares = vec2f(f32(i % 3u == 0u), f32(i % 3u == 1u));
  return o;
}
@fragment fn found(i: Out) -> @location(0) vec4f { return vec4f(f32(i.triangle) + 1, i.shares, 1); }
`;

const SAMPLES = 4, SHADE = 1024, SCENE_BYTES = 304;

export async function createGpu(canvas, model, coming, lost) {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no adapter');
  const device = await adapter.requestDevice({ requiredFeatures: ['shader-f16'].filter((f) => adapter.features.has(f)) });
  device.lost.then((info) => { if (info.reason !== 'destroyed') lost(info.message); });
  const errors = [];
  device.addEventListener('uncapturederror', (e) => { errors.push(e.error.message); console.error(e.error.message); });
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const U = GPUBufferUsage;
  const store = (data, usage = U.STORAGE) => {
    const b = device.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage: usage | U.COPY_DST });
    // In parts, so no second copy of the whole model is needed at once.
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength), part = 1 << 24;
    for (let at = 0; at < bytes.length; at += part) {
      let piece = bytes.subarray(at, at + part);
      if (piece.length % 4) { const whole = new Uint8Array(Math.ceil(piece.length / 4) * 4); whole.set(piece); piece = whole; }
      device.queue.writeBuffer(b, at, piece);
    }
    return b;
  };
  const empty = (size, usage) => device.createBuffer({ size, usage });
  const V = model.vertices;

  // The bases, one after the other in a single buffer.
  let words = 0, listed = 0, total = 0;
  const plan = model.blocks.map((b) => {
    const p = { ...b, word: words, list: listed, first: total };
    words += b.data.byteLength / 4; listed += b.vertices; total += b.stride;
    return p;
  });
  const basis = empty(words * 4, U.STORAGE | U.COPY_DST), lists = empty(listed * 4, U.STORAGE | U.COPY_DST);
  const blockInfo = empty(256 * plan.length, U.UNIFORM | U.COPY_DST);
  plan.forEach((p, i) => {
    const part = 1 << 23;
    for (let at = 0; at < p.data.length; at += part) device.queue.writeBuffer(basis, p.word * 4 + at * 2, p.data.subarray(at, at + part));
    device.queue.writeBuffer(lists, p.list * 4, model[p.name + '_vertices']);
    device.queue.writeBuffer(blockInfo, 256 * i, new Uint32Array([p.word, p.vertices, p.stride, p.first, p.list]));
  });
  const coefficients = empty(total * 4, U.STORAGE | U.COPY_DST), coefficientValues = new Float32Array(total);

  const average = store(model.points, U.VERTEX), unshaped = store(model.points, U.COPY_SRC | U.COPY_DST), start = new Float32Array(V * 4);
  let sculpted = null;  // the hand-made shifts now in unshaped
  const rest = empty(V * 16, U.STORAGE | U.COPY_DST | U.COPY_SRC);
  const posed = empty(V * 16, U.STORAGE | U.VERTEX | U.COPY_SRC), normals = empty(V * 16, U.STORAGE | U.VERTEX | U.COPY_SRC);
  const triangles = store(model.triangles, U.STORAGE | U.INDEX);
  const matrices = empty(model.D * 48, U.STORAGE | U.COPY_DST), matrixValues = new Float32Array(model.D * 12);
  const lit = empty(16 + 88 * 4 + 32, U.UNIFORM | U.COPY_DST);
  device.queue.writeBuffer(lit, 16, Int32Array.from(model.rig_follows));
  const flesh = empty((model.soft_nodes.length + Math.ceil(V / 4)) * 16, U.STORAGE | U.COPY_DST);
  const softness = empty(V * 4, U.STORAGE | U.VERTEX | U.COPY_DST), softnessValues = new Uint8Array(V * 4);
  const links = new Uint16Array((V + Math.ceil(V / 8)) * 16), folded = new Int16Array(links.buffer, V * 32);
  for (let v = 0; v < V; v++) {
    const [x, y, z] = model.soft_normals.subarray(3 * v, 3 * v + 3), l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1, [a, b] = [x / l, y / l], out = z < 0 ? [(1 - Math.abs(b)) * (a < 0 ? -1 : 1), (1 - Math.abs(a)) * (b < 0 ? -1 : 1)] : [a, b];
    folded.set(out.map((q) => Math.round(32767 * q)), 2 * v);
  }
  for (let v = 0; v < V; v++) { links.set(model.soft_links.subarray(8 * v, 8 * v + 8), 16 * v); links.set(model.soft_shares.subarray(8 * v, 8 * v + 8), 16 * v + 8); }
  const scene = empty(SCENE_BYTES, U.UNIFORM | U.COPY_DST), aim = empty(80, U.UNIFORM | U.COPY_DST);

  const compute = (code, entryPoint, layout = 'auto') => device.createComputePipelineAsync({ layout, compute: { module: device.createShaderModule({ code }), entryPoint } });
  const group = (pipeline, ...buffers) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map((b, binding) => ({ binding, resource: b.createView || b.constructor === GPUSampler || b.constructor === GPUTextureView ? b : b.buffer ? b : { buffer: b } })) });
  const blendLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 20 } },
    ...[1, 2, 3].map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } })),
    { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });

  const drawModule = device.createShaderModule({ code: DRAW });
  const attribute = (shaderLocation, format, arrayStride) => ({ arrayStride, attributes: [{ shaderLocation, format, offset: 0 }] });
  const surface = [attribute(0, 'float32x4', 16), attribute(1, 'float32x4', 16), attribute(2, 'float32x4', 16), attribute(3, 'unorm8x4', 4)];
  const sceneLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } }] });
  const under = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
  const draw = (vertex, fragment, { buffers = [], blend, compare = 'less', topology = 'triangle-list' }) => device.createRenderPipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [sceneLayout] }),
    vertex: { module: drawModule, entryPoint: vertex, buffers }, fragment: { module: drawModule, entryPoint: fragment, targets: [{ format, blend }] },
    primitive: { topology }, multisample: { count: SAMPLES }, depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: compare } });
  const over = Object.fromEntries(['color', 'alpha'].map((k) => [k, { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }]));
  const pickModule = device.createShaderModule({ code: PICK });
  const [blend, poser, shaper, tinted, ground, back, picker, figure] = await Promise.all([
    compute(BUILD, 'blend', device.createPipelineLayout({ bindGroupLayouts: [blendLayout] })), compute(POSE, 'pose'), compute(NORMALS, 'normal'),
    draw('body', 'marks', { buffers: surface, blend: over, compare: 'less-equal' }),
    draw('ground', 'groundColour', { blend: under, topology: 'triangle-strip' }),
    draw('backdrop', 'backColour', { compare: 'always' }),
    device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: pickModule, entryPoint: 'point' }, fragment: { module: pickModule, entryPoint: 'found', targets: [{ format: 'rgba32float' }] }, primitive: {}, depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' } }),
    coming.then((parts) => createFigure(device, { format, depth: 'depth24plus', samples: SAMPLES }, model, parts, { posed, normals })),
  ]);

  const shadeMap = device.createTexture({ size: [SHADE, SHADE], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }).createView();
  const nearer = device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });
  const blendGroup = device.createBindGroup({ layout: blendLayout, entries: [{ binding: 0, resource: { buffer: blockInfo, size: 20 } }, ...[basis, lists, coefficients, rest].map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))] });
  const poseGroup = group(poser, rest, store(model.bones), store(model.strength), matrices, posed, lit, flesh, store(links), softness);
  const normalGroup = group(shaper, posed, triangles, store(model.fan), store(model.fan_starts), normals);
  const sceneGroup = device.createBindGroup({ layout: sceneLayout, entries: [{ binding: 0, resource: { buffer: scene } }, { binding: 1, resource: shadeMap }, { binding: 2, resource: nearer }] });
  const pickGroup = group(picker, aim, posed, triangles);
  const pickColour = device.createTexture({ size: [1, 1], format: 'rgba32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const pickDepth = device.createTexture({ size: [1, 1], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT }).createView();
  const spare = [];

  let colourTarget, depthTarget;
  const gpu = { device, errors, figure, info: adapter.info, builds: 0 };
  let moved = true;

  gpu.resize = (width, height) => {
    canvas.width = width; canvas.height = height;
    colourTarget?.destroy(); depthTarget?.destroy();
    const target = (f) => device.createTexture({ size: [width, height], format: f, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    colourTarget = target(format); depthTarget = target('depth24plus');
  };

  // Rebuilds the surface. what.form: the shape changed.
  gpu.build = (state, what, litJoints) => {
    const encoder = device.createCommandEncoder();
    model.boneMatrices(state, matrixValues);
    device.queue.writeBuffer(matrices, 0, matrixValues);
    device.queue.writeBuffer(lit, 0, new Int32Array([0, 1, 2, 3].map((i) => litJoints[i] ?? -1)));
    if (model.meta.eyes) device.queue.writeBuffer(lit, 16 + 88 * 4, new Float32Array(model.balls(state).flatMap((m) => [...m, .0161])));
    if (what.form) {
      const busy = [];
      plan.forEach((p, i) => {
        let any = false;
        for (let c = 0; c < p.count; c++) { const value = state[p.kind][p.start + c]; coefficientValues[p.first + c] = value * p.scales[c]; any ||= value !== 0; }
        if (any) busy.push(i);
      });
      device.queue.writeBuffer(coefficients, 0, coefficientValues);
      if (state.sculpted !== sculpted) {
        sculpted = state.sculpted; start.set(model.points);
        if (sculpted) for (let v = 0; v < V; v++) for (let k = 0; k < 3; k++) start[4 * v + k] += sculpted[3 * v + k];
        device.queue.writeBuffer(unshaped, 0, start);
      }
      encoder.copyBufferToBuffer(unshaped, 0, rest, 0, V * 16);
      const pass = encoder.beginComputePass();
      pass.setPipeline(blend);
      for (const i of busy) { pass.setBindGroup(0, blendGroup, [256 * i]); pass.dispatchWorkgroups(Math.ceil(plan[i].vertices / 64)); }
      pass.end();
    }
    const pass = encoder.beginComputePass();
    pass.setPipeline(poser); pass.setBindGroup(0, poseGroup); pass.dispatchWorkgroups(Math.ceil(V / 64));
    pass.setPipeline(shaper); pass.setBindGroup(0, normalGroup); pass.dispatchWorkgroups(Math.ceil(V / 64));
    pass.end();
    device.queue.submit([encoder.finish()]);
    moved = true; gpu.builds++;
  };

  gpu.flesh = (points) => device.queue.writeBuffer(flesh, 0, points);
  gpu.lift = (metres) => device.queue.writeBuffer(flesh, model.soft_nodes.length * 16, metres);
  gpu.softness = (painted) => {
    for (let v = 0; v < V; v++) { softnessValues[4 * v] = painted[v]; softnessValues[4 * v + 1] = model.lids?.[v] ?? 0; }
    device.queue.writeBuffer(softness, 0, softnessValues);
  };

  // view: the numbers of SCENE; frame: the same picture as NeuralShaders wants it.
  gpu.draw = (view, frame) => {
    device.queue.writeBuffer(scene, 0, view);
    const encoder = device.createCommandEncoder();
    figure.prepare(encoder, frame, moved); moved = false;
    // Once more from the lamp, for the shadow on the floor.
    const shadow = encoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: shadeMap, depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store' } });
    figure.drawn.cast(shadow, { matrix: view.slice(16, 32) });
    shadow.end();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: colourTarget.createView(), resolveTarget: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 1] }],
      depthStencilAttachment: { view: depthTarget.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'discard' } });
    pass.setBindGroup(0, sceneGroup); pass.setPipeline(back); pass.draw(3);
    figure.drawn.draw(pass, frame);
    pass.setBindGroup(0, sceneGroup);
    if (view[54] > 0 || view[59] > 0) {  // a mark, or painted softness
      pass.setPipeline(tinted); [posed, normals, average, softness].forEach((b, i) => pass.setVertexBuffer(i, b)); pass.setIndexBuffer(triangles, 'uint32');
      for (const d of model.meta.draws) if (model.meta.materials[d.material].kind !== 2) pass.drawIndexed(d.count, 1, d.first);  // not on lashes
    }
    pass.setPipeline(ground); pass.draw(4);
    pass.end();
    device.queue.submit([encoder.finish()]);
  };

  // Firefox looks for finished work ten times a second, or when new work comes in. So
  // hand it nothing, often, until the answer is there: 4 ms instead of 100.
  const soon = async (promise) => {
    let there = false;
    const nudge = () => { if (!there) { device.queue.submit([]); setTimeout(nudge, 3); } };
    setTimeout(nudge, 1);
    try { return await promise; } finally { there = true; }
  };

  // aimed: the camera matrix narrowed to one pixel. Resolves to null or
  // [[vertex, share], x3].
  gpu.pick = async (aimed, slide) => {
    device.queue.writeBuffer(aim, 0, aimed);
    device.queue.writeBuffer(aim, 64, new Float32Array([...slide, 0]));
    const read = spare.pop() || empty(256, U.COPY_DST | U.MAP_READ);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: pickColour.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }], depthStencilAttachment: { view: pickDepth, depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'discard' } });
    pass.setPipeline(picker); pass.setBindGroup(0, pickGroup);
    for (const d of model.meta.draws) pass.draw(d.count, 1, d.first);
    pass.end();
    encoder.copyTextureToBuffer({ texture: pickColour }, { buffer: read, bytesPerRow: 256 }, [1, 1]);
    device.queue.submit([encoder.finish()]);
    await soon(read.mapAsync(GPUMapMode.READ));
    const [found, a, b] = new Float32Array(read.getMappedRange(0, 16));
    read.unmap(); spare.push(read);
    if (!found) return null;
    const t = 3 * (found - 1);
    return [[model.triangles[t], a], [model.triangles[t + 1], b], [model.triangles[t + 2], 1 - a - b]];
  };

  // Points as the graphics card has them, for saving: x, y, z of each.
  const points = async (from, n) => {
    const read = empty(n * 16, U.COPY_DST | U.MAP_READ), encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(from, 0, read, 0, n * 16);
    device.queue.submit([encoder.finish()]);
    await soon(read.mapAsync(GPUMapMode.READ));
    const all = new Float32Array(read.getMappedRange()), out = new Float32Array(n * 3);
    for (let v = 0; v < n; v++) { out[3 * v] = all[4 * v]; out[3 * v + 1] = all[4 * v + 1]; out[3 * v + 2] = all[4 * v + 2]; }
    read.destroy();
    return out;
  };
  gpu.surface = () => points(posed, V);
  // The first strands of the hair, which are mixed: { points, along }, along: so many points each.
  gpu.strands = async (most) => {
    const { hair } = figure.drawn; if (!hair) return null;
    const { strands, count, points: along } = hair.card, many = Math.min(count, most);
    if (hair.moves && hair.moves.hung < many) { const encoder = device.createCommandEncoder(); hair.moves.move(encoder, 0, many); device.queue.submit([encoder.finish()]); }
    return { points: await points(strands, many * along), along };
  };
  return gpu;
}
