// Everything on the graphics card: building the surface from the parameters, drawing
// it, and finding which spot of it lies under the pointer.

import { makeFiner } from './finer.js';
import { SCENE } from './scene.js';
import { SKIN, RELIEF, HALF, TILE, tile } from './skin.js';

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
    sum += textureSampleCompareLevel(shade, nearer, uv + vec2f(x, y) * 1.3 / 2048, p.z - 0.0006);
  } }
  if (any(abs(p.xy) > vec2f(0.99))) { return 1.0; }
  return sum / 16;
}
fn wall(y: f32) -> vec3f { return mix(vec3f(0.30, 0.36, 0.40), vec3f(0.52, 0.59, 0.62), smoothstep(0.0, 1.0, y)); }
fn finish(c: vec3f) -> vec4f {
  let soft = c * (1 + c * 0.12) / (1 + c * 0.42);
  return vec4f(pow(soft, vec3f(1 / 2.2)), 1);
}
fn gleam(n: vec3f, v: vec3f, l: vec3f, rough: f32) -> f32 {
  let h = normalize(v + l); let nh = max(dot(n, h), 0); let nl = max(dot(n, l), 0); let nv = max(dot(n, v), 0.05);
  let a = rough * rough; let d = nh * nh * (a * a - 1) + 1;
  let fresnel = 0.035 + 0.965 * pow(1 - max(dot(h, v), 0), 5);
  return a * a / (3.1416 * d * d) * fresnel * nl / (4 * mix(nl, 1, a / 2) * mix(nv, 1, a / 2) + 0.02);
}

`;

const DRAW = LIGHT + SKIN + /* wgsl */`
struct Out {
  @builtin(position) @invariant clip: vec4f, @location(0) at: vec3f, @location(1) normal: vec3f,
  @location(2) uv: vec2f, @location(3) home: vec3f, @location(4) glow: f32, @location(5) soft: f32,
  @location(6) curve: f32, @location(7) side: vec3f, @location(8) marks: vec4f, @location(9) nail: vec3f,
}
@vertex fn body(@location(0) posed: vec4f, @location(1) normal: vec4f, @location(2) uv: vec2f,
                @location(3) home: vec4f, @location(4) soft: vec4f, @location(5) side: vec3f,
                @location(6) marks: vec4f, @location(7) nail: vec4f) -> Out {
  var o: Out;
  o.at = posed.xyz + scene.slide.xyz;
  // Without lids round it an eyeball has its true size: 25 mm across instead of 32.
  if (marks.z > 0.5) { o.at -= normalize(normal.xyz) * 0.0036 * smoothstep(-0.004, 0.004, home.x - scene.eye.w); }
  o.clip = scene.view * vec4f(o.at, 1);
  o.normal = normal.xyz; o.uv = uv; o.home = home.xyz; o.glow = posed.w; o.soft = soft.x;
  o.curve = normal.w; o.side = side; o.marks = marks; o.nail = nail.xyz;
  return o;
}
// Opened up: the skin ends at scene.eye.w, from her left. The eyes stay.
fn opened(i: Out) -> bool { return i.home.x > scene.eye.w && i.marks.z < 0.5; }
@fragment fn nothing(i: Out) -> @location(0) vec4f { if (opened(i)) { discard; } return vec4f(0); }
struct Cast { @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) open: f32 }
@vertex fn shadowOf(@location(0) posed: vec4f, @location(1) uv: vec2f, @location(2) home: vec4f) -> Cast {
  return Cast(scene.light * vec4f(posed.xyz + scene.slide.xyz, 1), uv, home.x - scene.eye.w);
}
@fragment fn shadowCut(i: Cast) { if (textureSample(picture, evenly, i.uv).a < 0.5 || i.open > 0) { discard; } }

const DYE = vec3f(0.035, 0.10, 0.62);
const SOFT = vec3f(0.0, 0.33, 0.27);

@fragment fn skin(i: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  if (opened(i)) { discard; }
  let v = normalize(scene.eye.xyz - i.at);
  var n = normalize(i.normal);
  let paint = textureSample(picture, evenly, i.uv);
  let bumps = textureSample(relief, evenly, i.uv); let map = textureSample(maps, evenly, i.uv);
  let px = dpdx(i.at); let py = dpdy(i.at); let dx = dpdx(i.home); let dy = dpdy(i.home);
  let size = vec2f(textureDimensions(relief)); let ux = dpdx(i.uv) * size; let uy = dpdy(i.uv) * size;
  // Hairs stay about as wide however far away they are; the edge itself is smoothed.
  let there = select(1.0, clamp((paint.a - 0.45) / max(fwidth(paint.a), 1e-4) + 0.5, 0, 1), look.y > 0);
  if (there <= 0) { discard; }
  if (look.y > 0 && dot(n, v) < 0) { n = -n; }
  if (dot(n, v) < 0) { n = normalize(n - 1.02 * dot(n, v) * v); }
  let l = scene.sun.xyz;
  let fill = scene.fill.xyz; let back = scene.back.xyz;
  var base = paint.rgb;

  // Painted softness, with a line at every quarter like heights on a map.
  if (scene.fill.w > 0) {
    let q = i.soft * 4;
    let line = (1 - smoothstep(0.5, 1.4, abs(fract(q + 0.5) - 0.5) / max(fwidth(q), 1e-5))) * step(0.5, q) * step(q, 3.9);
    base = mix(base, SOFT, scene.fill.w * max(pow(i.soft, 0.7) * 0.88, line * 0.95));
  }

  // The dye: where the pull will reach, or which part will turn.
  var dye = 0.0; var ring = 0.0;
  if (scene.mark.z == 1 || scene.mark.z == 3) {
    var d = 1e3;
    for (var s = 0; s < 2; s++) { if (scene.spots[s].w > 0) { d = min(d, distance(i.home, scene.spots[s].xyz)); } }
    let q = d / scene.mark.x;
    dye = exp(-2 * q * q) * 0.62 * smoothstep(1.7, 0.9, q);
    let width = max(fwidth(d), 1e-6);
    ring = (1 - smoothstep(0.6, 1.6, abs(d - scene.mark.x) / width)) * 0.75;
    if (scene.mark.z == 3) { dye *= 0.25; }
  } else if (scene.mark.z == 2) { dye = i.glow * 0.42; }
  base = mix(base, DYE, max(dye, ring) * scene.mark.y);

  // Lashes are fine dark hairs: hardly any shine.
  if (look.z == 2) { return finish(vec3f(0.0075, 0.0050, 0.0040) * (0.6 + 0.8 * lightOn(i.at, n) * max(dot(n, l) + 0.3, 0.0))); }
  if (look.z == 1) {
    var p: Paint;
    p.at = i.at; p.n = n; p.v = v; p.base = base; p.home = i.home; p.side = normalize(i.side); p.curve = i.curve;
    p.open = mix(i.marks.x, i.nail.y, scene.gaze.z); p.face = i.marks.y; p.eye = i.marks.z; p.wet = i.marks.w; p.nail = i.nail.x; p.thick = i.nail.z;
    p.lip = bumps.a * (1 - p.eye) * (1 - p.wet); p.rough = map.g; p.blood = map.b; p.pixel = i.clip.xy;
    let slope = (bumps.xy * 2 - 1) * 1.6e-4;
    p.rise = vec2f(dot(slope, ux), dot(slope, uy)); p.spread = bumps.z * 0.35;
    if (p.eye > 0.5) { return vec4f(finish(eyeLight(p, px, py, dx, dy)).rgb, there); }
    return vec4f(finish(skinLight(p, px, py, dx, dy)).rgb, there);
  }
  let sun = lightOn(i.at, n);
  let nl = dot(n, l);
  // Skin lets light through, red furthest: soften the edge of the shadow by colour.
  let wrap = vec3f(0.30, 0.13, 0.08);
  let direct = clamp((vec3f(nl) + wrap) / (1 + wrap), vec3f(0), vec3f(1)) * mix(vec3f(0.10, 0.03, 0.02) * step(0, nl), vec3f(1), sun);
  let sky = mix(vec3f(0.20, 0.17, 0.16), vec3f(0.44, 0.50, 0.56), n.y * 0.5 + 0.5);
  var light = direct * vec3f(2.05, 1.92, 1.76) + sky + max(dot(n, fill), 0) * vec3f(0.16, 0.20, 0.25) + max(dot(n, back), 0) * vec3f(0.42, 0.46, 0.50);
  let rough = mix(0.72, 0.22, look.x);
  let shine = gleam(n, v, l, rough) * sun * 2.4 + gleam(n, v, back, rough) * 1.1 + pow(1 - max(dot(n, v), 0), 4) * 0.05 * (0.5 + n.y * 0.5);
  return vec4f(finish(base * light + shine).rgb, there);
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

const HAIR = /* wgsl */`
struct Hair {
  strands: u32, points: u32, guide: u32, parts: u32,  // parts: pieces drawn between two points
  most: f32, width: f32, tight: f32, loose: f32,
  centre: vec4f, colour: vec4f,  // the middle of the head
}
`;

// Hangs every strand on its three guides, see hair.js.
const HANG = HAIR + /* wgsl */`
@group(0) @binding(0) var<uniform> hair: Hair;
@group(0) @binding(1) var<storage, read> guides: array<vec4f>;
@group(0) @binding(2) var<storage, read> turns: array<vec4f>;
@group(0) @binding(3) var<storage, read> ties: array<array<u32, 6>>;  // three shifts, three places
@group(0) @binding(4) var<storage, read> bunch: array<vec4u>;         // three guides, three shares
@group(0) @binding(5) var<storage, read> depth: array<u32>;
@group(0) @binding(6) var<storage, read_write> strands: array<vec4f>;

fn shift(i: u32, k: u32) -> f32 {
  let w = ties[i][k / 2u];
  return f32(select(i32(w) >> 16u, i32(w << 16u) >> 16u, k % 2u == 0u)) / 32767 * hair.most;
}
fn half(w: vec4u, k: u32) -> u32 { return (w[k / 2u] >> (16u * (k % 2u))) & 65535u; }

@compute @workgroup_size(64) fn hang(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= hair.strands * hair.points) { return; }
  let own = bunch[i / hair.points];
  var at = vec3f(0);
  for (var j = 0u; j < 3u; j++) {
    let mark = (ties[i][(9u + j) / 2u] >> (16u * ((9u + j) % 2u))) & 65535u;
    let along = f32(mark) / 65535 * f32(hair.guide);
    let k = min(hair.guide - 2u, u32(along)); let f = along - f32(k);
    let g = half(own, j) * hair.guide + k;
    let p = turns[g]; var q = turns[g + 1u];
    if (dot(p, q) < 0) { q = -q; }
    let t = normalize(mix(p, q, f));
    let o = vec3f(shift(i, 3u * j), shift(i, 3u * j + 1u), shift(i, 3u * j + 2u));
    let turned = o + 2 * cross(t.xyz, cross(t.xyz, o) + t.w * o);
    at += f32(half(own, 4u + j)) / 65535 * (mix(guides[g].xyz, guides[g + 1u].xyz, f) + turned);
  }
  strands[i] = vec4f(at, f32((depth[i / 4u] >> (8u * (i % 4u))) & 255u) / 255);
}`;

// A strand is a ribbon that always faces the one who looks, lit as the round thread it stands for.
const THREAD = LIGHT + HAIR + /* wgsl */`
@group(1) @binding(0) var<uniform> hair: Hair;
@group(1) @binding(1) var<storage, read> strands: array<vec4f>;

struct Thread {
  @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) along: vec3f, @location(2) out: vec3f,
  @location(3) side: f32, @location(4) depth: f32, @location(5) @interpolate(flat) tone: f32,
}
fn chance(n: u32) -> f32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return f32((x >> 22u) ^ x) / 4294967295; }

fn ribbon(v: u32, s: u32, towards: vec3f, far: f32) -> Thread {
  let last = hair.points - 1u;
  let u = f32(v / 2u) / f32(hair.parts); let k = min(u32(u), last - 1u); let f = u - f32(k);
  let first = s * hair.points;
  let a = strands[first + max(k, 1u) - 1u].xyz; let b = strands[first + k]; let c = strands[first + k + 1u]; let d = strands[first + min(k + 2u, last)].xyz;
  // A smooth curve through the points.
  let m = (c.xyz - a) / 2; let n = (d - b.xyz) / 2; let g = f * f;
  var o: Thread;
  o.at = (2 * g * f - 3 * g + 1) * b.xyz + (g * f - 2 * g + f) * m + (3 * g - 2 * g * f) * c.xyz + (g * f - g) * n + scene.slide.xyz;
  o.along = normalize((6 * g - 6 * f) * (b.xyz - c.xyz) + (3 * g - 4 * f + 1) * m + (3 * g - 2 * f) * n + vec3f(0, 1e-9, 0));
  let look = select(normalize(towards - o.at), towards, far > 0);
  o.side = f32(v & 1u) * 2 - 1;
  o.tone = chance(s);
  let width = hair.width * (0.75 + 0.5 * chance(s + 90001u)) * (1 - 0.8 * smoothstep(0.55, 1.0, u / f32(last)));
  o.at += normalize(cross(o.along, look) + vec3f(1e-9)) * o.side * width / 2;
  let middle = hair.centre.xyz + scene.slide.xyz;
  o.out = o.at - vec3f(middle.x, min(o.at.y, middle.y), middle.z);
  o.depth = mix(b.w, c.w, f);
  return o;
}
@vertex fn thread(@builtin(vertex_index) v: u32, @builtin(instance_index) s: u32) -> Thread {
  var o = ribbon(v, s, scene.eye.xyz, 0);
  o.clip = scene.view * vec4f(o.at, 1);
  return o;
}
@vertex fn threadShadow(@builtin(vertex_index) v: u32, @builtin(instance_index) s: u32) -> @builtin(position) vec4f {
  return scene.light * vec4f(ribbon(v, s, scene.sun.xyz, 1).at, 1);
}

// Light slides along hair in two bands: a white one off its surface, and a tinted one that
// went through it, a little further down.
fn band(along: vec3f, out: vec3f, shift: f32, half: vec3f, sharp: f32) -> f32 {
  let t = normalize(along + out * shift); let c = dot(t, half);
  return pow(sqrt(max(1 - c * c, 0)), sharp) * smoothstep(-1.0, 0.0, c);
}
@fragment fn threadColour(i: Thread) -> @location(0) vec4f {
  let v = normalize(scene.eye.xyz - i.at); let t = normalize(i.along); let out = normalize(i.out);
  let l = scene.sun.xyz; let fill = scene.fill.xyz; let back = scene.back.xyz;
  let across = normalize(cross(t, v)); let front = cross(across, t);
  let n = normalize(mix(front * sqrt(max(0.0, 1 - i.side * i.side)) + across * i.side, out, 0.6));
  let open = 1 - 0.78 * i.depth;
  let sun = lightOn(i.at + l * 0.006, n) * mix(0.4, 1.0, open);
  let base = hair.colour.rgb * (0.65 + 0.7 * i.tone);
  let lit = sqrt(max(0.0, 1 - dot(t, l) * dot(t, l))) * (0.2 + 0.8 * clamp((dot(n, l) + 0.4) / 1.4, 0, 1));
  let sky = mix(vec3f(0.20, 0.17, 0.16), vec3f(0.44, 0.50, 0.56), n.y * 0.5 + 0.5) * open * 0.8;
  let light = lit * sun * vec3f(2.05, 1.92, 1.76) + sky + (max(dot(n, fill), 0) * vec3f(0.16, 0.20, 0.25) + max(dot(n, back), 0) * vec3f(0.42, 0.46, 0.50)) * open;
  let uneven = (i.tone - 0.5) * 0.16;
  let h = normalize(l + v); let k = normalize(back + v);
  let white = band(t, out, -0.07 + uneven, h, 110) * sun * 0.16 + band(t, out, -0.07 + uneven, k, 60) * open * 0.05;
  let tinted = band(t, out, 0.13 + uneven, h, 30) * sun + band(t, out, 0.13 + uneven, k, 24) * open * 0.35;
  return finish(base * light + white * smoothstep(-0.2, 0.4, dot(out, l)) + base * 2.0 * tinted);
}`;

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

const SAMPLES = 4, SHADE = 2048, SCENE_BYTES = 304;
const THICK = 0.00034;  // metres; as wide as four real hairs, as there are fewer of them

export async function createGpu(canvas, model, hair, lost) {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no adapter');
  const device = await adapter.requestDevice();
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
  const uv = store(model.uv, U.VERTEX), sides = store(model.soft_normals, U.VERTEX), marks = store(model.skin_marks, U.VERTEX);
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
  const surface = [attribute(0, 'float32x4', 16), attribute(1, 'float32x4', 16), attribute(2, 'float32x2', 8), attribute(3, 'float32x4', 16), attribute(4, 'unorm8x4', 4), attribute(5, 'float32x3', 12),
    { arrayStride: 8, attributes: [{ shaderLocation: 6, format: 'unorm8x4', offset: 0 }, { shaderLocation: 7, format: 'unorm8x4', offset: 4 }] }];
  const sceneLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } }] });
  // One picture per material, with its smaller copies.
  const lookLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} }, { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} }, { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
    { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: {} }, { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: {} }, { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: {} }, { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: {} }] });
  const evenly = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8, addressModeU: 'repeat', addressModeV: 'repeat' });
  const { TEXTURE_BINDING: BIND, COPY_DST: FILL, RENDER_ATTACHMENT: PAINT } = GPUTextureUsage;
  const depth = (w, h) => 1 + Math.floor(Math.log2(Math.max(w, h)));
  const painter = (code, fragment, format) => device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: device.createShaderModule({ code }), entryPoint: 'whole' }, fragment: { module: device.createShaderModule({ code }), entryPoint: fragment, targets: [{ format }] } });
  const onto = (encoder, pipeline, view, ...sources) => {
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
    pass.setPipeline(pipeline); pass.setBindGroup(0, group(pipeline, ...sources)); pass.draw(3); pass.end();
  };
  const smaller = async (texture) => {
    const pipeline = await painter(HALF, 'half', texture.format), encoder = device.createCommandEncoder(), level = (baseMipLevel) => texture.createView({ baseMipLevel, mipLevelCount: 1 });
    for (let i = 1; i < texture.mipLevelCount; i++) onto(encoder, pipeline, level(i), level(i - 1), evenly);
    device.queue.submit([encoder.finish()]);
  };
  const grain = device.createTexture({ size: [TILE, TILE], mipLevelCount: depth(TILE, TILE), format: 'rgba8unorm', usage: BIND | FILL });
  tile().forEach((bytes, mipLevel) => { const w = TILE >> mipLevel; device.queue.writeTexture({ texture: grain, mipLevel }, bytes, { bytesPerRow: 4 * w }, [w, w]); });
  const quickly = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 2, addressModeU: 'repeat', addressModeV: 'repeat' });
  const plain = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: BIND | FILL });
  device.queue.writeTexture({ texture: plain }, new Uint8Array([128, 128, 0, 0]), { bytesPerRow: 4 }, [1, 1]);
  // The skin comes as a picture file, larger than the others; its bumps are worked out from it.
  let skinColour = null, skinRelief = plain, skinMaps = plain;
  if (model.skin) {
    const from = (image, format, mipLevelCount) => {
      const texture = device.createTexture({ size: [image.width, image.height], mipLevelCount, format, usage: BIND | FILL | PAINT });
      device.queue.writeTexture({ texture }, image.data, { bytesPerRow: 4 * image.width }, [image.width, image.height]);
      return texture;
    };
    const { colour, maps, parts } = model.skin, levels = depth(colour.width, colour.height);
    skinColour = from(colour, 'rgba8unorm-srgb', levels);
    await smaller(skinColour);
    skinRelief = device.createTexture({ size: [colour.width, colour.height], mipLevelCount: levels, format: 'rgba8unorm', usage: BIND | PAINT });
    // Roughness and redness change slowly over the skin: half the size is enough for them.
    const whole = from(maps, 'rgba8unorm', 1), few = from(parts, 'rgba8unorm', 1);
    skinMaps = device.createTexture({ size: [maps.width / 2, maps.height / 2], mipLevelCount: levels - 1, format: 'rgba8unorm', usage: BIND | PAINT });
    const encoder = device.createCommandEncoder();
    onto(encoder, await painter(RELIEF, 'slopes', 'rgba8unorm'), skinRelief.createView({ mipLevelCount: 1 }), whole.createView(), evenly, few.createView());
    onto(encoder, await painter(HALF, 'half', 'rgba8unorm'), skinMaps.createView({ mipLevelCount: 1 }), whole.createView(), evenly);
    device.queue.submit([encoder.finish()]);
    await smaller(skinRelief); await smaller(skinMaps);
    whole.destroy(); few.destroy();
    model.skin = null;
  }
  const looks = model.meta.materials.map((m, i) => {
    const own = m.kind === 1 && skinColour;
    const texture = own || device.createTexture({ size: [m.width, m.height], mipLevelCount: m.levels, format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    if (!own) for (let level = 0, at = 0; level < m.levels; level++) {
      const w = Math.max(1, m.width >> level), h = Math.max(1, m.height >> level);
      device.queue.writeTexture({ texture, mipLevel: level }, model[`picture_${i}`].subarray(at, at + 4 * w * h), { bytesPerRow: 4 * w }, [w, h]);
      at += 4 * w * h;
    }
    return device.createBindGroup({ layout: lookLayout, entries: [{ binding: 0, resource: texture.createView() }, { binding: 1, resource: evenly }, { binding: 2, resource: { buffer: store(new Float32Array([m.gloss, m.cut ? 1 : 0, m.kind ?? 0, 0]), U.UNIFORM) } },
      { binding: 3, resource: (own ? skinRelief : plain).createView() }, { binding: 4, resource: grain.createView() }, { binding: 5, resource: quickly }, { binding: 6, resource: (own ? skinMaps : plain).createView() }] });
  });
  const under = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
  const draw = (vertex, fragment, { buffers = [], blend, write = true, compare = 'less', topology = 'triangle-list', body = false, cut = false, unseen = false }) => device.createRenderPipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: body ? [sceneLayout, lookLayout] : [sceneLayout] }),
    vertex: { module: drawModule, entryPoint: vertex, buffers }, fragment: { module: drawModule, entryPoint: fragment, targets: [{ format, blend, writeMask: unseen ? 0 : GPUColorWrite.ALL }] },
    primitive: { topology }, multisample: { count: SAMPLES, alphaToCoverageEnabled: cut }, depthStencil: { format: 'depth24plus', depthWriteEnabled: write, depthCompare: compare } });
  const pickModule = device.createShaderModule({ code: PICK });

  const castLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: {} }] });
  const [blend, poser, shaper, depths, skin, cutouts, ground, back, caster, picker] = await Promise.all([
    compute(BUILD, 'blend', device.createPipelineLayout({ bindGroupLayouts: [blendLayout] })), compute(POSE, 'pose'), compute(NORMALS, 'normal'),
    draw('body', 'nothing', { buffers: surface, unseen: true }),
    draw('body', 'skin', { buffers: surface, body: true, write: false, compare: 'less-equal' }),
    draw('body', 'skin', { buffers: surface, body: true, cut: true }),
    draw('ground', 'groundColour', { blend: under, write: false, topology: 'triangle-strip' }),
    draw('backdrop', 'backColour', { write: false, compare: 'always' }),
    device.createRenderPipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [castLayout, lookLayout] }), vertex: { module: drawModule, entryPoint: 'shadowOf', buffers: [surface[0], attribute(1, 'float32x2', 8), attribute(2, 'float32x4', 16)] }, fragment: { module: drawModule, entryPoint: 'shadowCut', targets: [] }, primitive: {}, depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 2 } }),
    device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: pickModule, entryPoint: 'point' }, fragment: { module: pickModule, entryPoint: 'found', targets: [{ format: 'rgba32float' }] }, primitive: {}, depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' } }),
  ]);

  // Hair: strands are worked out once per change and drawn twice, for the shadow and the picture.
  const threads = hair && await (async () => {
    const { strands: N, strand_points: P, guides, points: K, colour } = hair.meta, { ties, bunch, most } = hair.ties();
    const at = empty(guides * K * 16, U.STORAGE | U.COPY_DST), turns = empty(guides * K * 16, U.STORAGE | U.COPY_DST), out = empty(N * P * 16, U.STORAGE | U.COPY_SRC);
    const module = device.createShaderModule({ code: THREAD });
    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} }, { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }] });
    const shape = { primitive: { topology: 'triangle-strip' } };
    const [hang, drawn, cast] = await Promise.all([
      compute(HANG, 'hang'),
      device.createRenderPipelineAsync({ ...shape, layout: device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, layout] }), vertex: { module, entryPoint: 'thread' }, fragment: { module, entryPoint: 'threadColour', targets: [{ format }] },
        multisample: { count: SAMPLES }, depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' } }),
      device.createRenderPipelineAsync({ ...shape, layout: device.createPipelineLayout({ bindGroupLayouts: [castLayout, layout] }), vertex: { module, entryPoint: 'threadShadow' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 2 } })]);
    // Far away a strand is thinner than a pixel: fewer are drawn then, and wider, so that the
    // hair stays as dense. In the shadow the same counts for the pixels of the shadow.
    const uses = [0, 1].map(() => {
      const info = empty(64, U.UNIFORM | U.COPY_DST);
      return { info, group: device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: info } }, { binding: 1, resource: { buffer: out } }] }), strands: N, corners: 0 };
    });
    const hung = group(hang, uses[0].info, at, turns, store(ties), store(bunch), store(model.hair_depth), out);
    let middle = [0, 0, 0], late = false;
    return {
      put(points, turned, centre) { device.queue.writeBuffer(at, 0, points); device.queue.writeBuffer(turns, 0, turned); middle = centre; late = true; },
      ready(encoder, pixels) {
        uses.forEach((use, i) => {
          const part = Math.min(1, Math.max(0.05, THICK / (0.8 * pixels[i]))), parts = i === 0 && part > 0.35 ? 2 : 1;
          use.strands = Math.ceil(N * part); use.corners = 2 * ((P - 1) * parts + 1);
          const data = new ArrayBuffer(64);
          new Uint32Array(data, 0, 4).set([N, P, K, parts]);
          new Float32Array(data, 16).set([most, THICK / part, 0, 0, ...middle, 0, ...colour, 0]);
          device.queue.writeBuffer(use.info, 0, data);
        });
        if (!late) return;
        late = false;
        const pass = encoder.beginComputePass();
        pass.setPipeline(hang); pass.setBindGroup(0, hung); pass.dispatchWorkgroups(Math.ceil(N * P / 64)); pass.end();
      },
      draw(pass, i) { pass.setPipeline(i ? cast : drawn); pass.setBindGroup(1, uses[i].group); pass.draw(uses[i].corners, uses[i].strands); },
      read: () => points(out, N * P),
      get drawn() { return uses.map((u) => u.strands); },
    };
  })();

  const shadeMap = device.createTexture({ size: [SHADE, SHADE], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }).createView();
  const nearer = device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });
  const blendGroup = device.createBindGroup({ layout: blendLayout, entries: [{ binding: 0, resource: { buffer: blockInfo, size: 20 } }, ...[basis, lists, coefficients, rest].map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))] });
  const poseGroup = group(poser, rest, store(model.bones), store(model.strength), matrices, posed, lit, flesh, store(links), softness);
  const normalGroup = group(shaper, posed, triangles, store(model.fan), store(model.fan_starts), normals);
  const sceneGroup = device.createBindGroup({ layout: sceneLayout, entries: [{ binding: 0, resource: { buffer: scene } }, { binding: 1, resource: shadeMap }, { binding: 2, resource: nearer }] });
  const castGroup = device.createBindGroup({ layout: castLayout, entries: [{ binding: 0, resource: { buffer: scene } }] });
  const fine = new URLSearchParams(location.search).has('coarse') ? { points: posed, normals, uv, home: average, soft: softness, sides, marks, triangles, draws: model.meta.draws } : await makeFiner({ device, model, posed, normals });
  const everything = (pass, which = () => true) => { for (const d of fine.draws) if (which(model.meta.materials[d.material])) { pass.setBindGroup(1, looks[d.material]); pass.drawIndexed(d.count, 1, d.first); } };
  const pickGroup = group(picker, aim, posed, triangles);
  const pickColour = device.createTexture({ size: [1, 1], format: 'rgba32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const pickDepth = device.createTexture({ size: [1, 1], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT }).createView();
  const spare = [];

  let colourTarget, depthTarget;
  const gpu = { device, errors, threads, info: adapter.info, builds: 0 };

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
    fine.step?.(encoder);
    device.queue.submit([encoder.finish()]);
    gpu.builds++;
  };

  gpu.flesh = (points) => device.queue.writeBuffer(flesh, 0, points);
  gpu.lift = (metres) => device.queue.writeBuffer(flesh, model.soft_nodes.length * 16, metres);
  gpu.softness = (painted) => {
    for (let v = 0; v < V; v++) { softnessValues[4 * v] = painted[v]; softnessValues[4 * v + 1] = model.lids?.[v] ?? 0; }
    device.queue.writeBuffer(softness, 0, softnessValues); fine.softness?.(softnessValues);
  };

  // pixels: how many metres one pixel covers at the head, in the picture and in the shadow.
  gpu.draw = (view, { castShadow, pixels }) => {
    device.queue.writeBuffer(scene, 0, view);
    const encoder = device.createCommandEncoder();
    threads?.ready(encoder, pixels);
    if (castShadow) {
      const pass = encoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: shadeMap, depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store' } });
      pass.setPipeline(caster); pass.setBindGroup(0, castGroup); [fine.points, fine.uv, fine.home].forEach((b, i) => pass.setVertexBuffer(i, b)); pass.setIndexBuffer(fine.triangles, 'uint32'); everything(pass, (m) => m.kind !== 2);  // lashes are finer than the dots of the shadow
      threads?.draw(pass, 1);
      pass.end();
    }
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: colourTarget.createView(), resolveTarget: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 1] }],
      depthStencilAttachment: { view: depthTarget.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'discard' } });
    pass.setBindGroup(0, sceneGroup);
    pass.setPipeline(back); pass.draw(3);
    // Depth first, then hair, then skin: skin is costly, so only what is seen of it is worked out.
    [fine.points, fine.normals, fine.uv, fine.home, fine.soft, fine.sides, fine.marks].forEach((b, i) => pass.setVertexBuffer(i, b));
    pass.setIndexBuffer(fine.triangles, 'uint32');
    const solid = (m) => !m.cut;
    pass.setPipeline(depths); everything(pass, solid);
    threads?.draw(pass, 0);
    pass.setPipeline(skin); everything(pass, solid);
    pass.setPipeline(cutouts); everything(pass, (m) => m.cut);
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
  gpu.drawn = fine.plan && { ...fine.plan, read: () => points(fine.points, fine.plan.points), normals: () => points(fine.normals, fine.plan.points) };
  return gpu;
}
