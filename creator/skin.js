// What the body looks like: skin, eyes, lips and nails.
//
// Skin is not a painted surface. Light goes in, wanders about under it, red furthest, and comes
// out a little further on. Three things show that: the edge between light and shadow is soft and
// reddish, most where the body curves tightly; fine bumps show in the shine but hardly in the
// colour; and thin parts such as ears glow when the light is behind them. On top lies a thin film
// of oil with two kinds of shine, a broad one and a tight one, broken up by pores.

export const SKIN = /* wgsl */`
@group(1) @binding(0) var picture: texture_2d<f32>;
@group(1) @binding(1) var evenly: sampler;
@group(1) @binding(2) var<uniform> look: vec4f;   // gloss; 1 for hair and other cut-outs; kind: 1 skin
@group(1) @binding(3) var relief: texture_2d<f32>;       // slopes of the picture's own bumps, their spread, lips
@group(1) @binding(4) var grain: texture_2d<f32>;        // a small tile of skin. Slopes, their spread, blotches
@group(1) @binding(5) var quickly: sampler;
@group(1) @binding(6) var maps: texture_2d<f32>;         // bumps, roughness, redness

// A cosine that is dark behind the edge, blurred as far as light wanders.
fn soften(x: vec3f, s: vec3f) -> vec3f {
  let t = clamp(x / s, vec3f(-20), vec3f(20));
  return max(x / (1 + exp(-1.7 * t)) + s * 0.399 * exp(-0.5 * t * t), vec3f(0));
}
// How far it wanders, in parts of the way round: more where the body is tightly curved.
fn wander(curve: f32) -> vec3f { return clamp(vec3f(0.05, 0.022, 0.014) + max(curve, 0) * vec3f(0.0030, 0.0010, 0.0006), vec3f(0.01), vec3f(0.36, 0.18, 0.12)); }

// The lights: a warm key, a cool fill, one from behind, and the room. The shadow side gets about
// a fifth of the lit side, so that the shape reads.
const KEY = vec3f(1.90, 1.79, 1.65);
const FILL = vec3f(0.10, 0.12, 0.145);
const BEHIND = vec3f(0.30, 0.33, 0.36);
fn sky(up: f32) -> vec3f { return mix(vec3f(0.135, 0.112, 0.102), vec3f(0.25, 0.275, 0.30), up * 0.5 + 0.5); }

// Light that comes from behind through flesh, by how many millimetres it had to go.
fn through(at: vec3f, n: vec3f) -> vec3f {
  let p = scene.light * vec4f(at - n * 0.0012, 1);
  if (any(abs(p.xy) > vec2f(0.98))) { return vec3f(0); }
  let q = vec2i((p.xy * vec2f(0.5, -0.5) + 0.5) * vec2f(textureDimensions(shade)));
  var glow = vec3f(0);
  for (var i = 0; i < 4; i++) {
    let way = max(0.0, p.z - textureLoad(shade, q + vec2i(i % 2, i / 2) * 3 - 1, 0)) * 6000;
    glow += vec3f(1, 0.42, 0.26) * exp(-way * vec3f(0.30, 0.85, 1.30));
  }
  return glow / 4;
}

// Shadows with a soft edge: the lamp is wide, and skin blurs the edge further. A few millimetres,
// however near the camera is.
fn softShadow(at: vec3f, n: vec3f, pixel: vec2f) -> f32 {
  let p = scene.light * vec4f(at + n * 0.003, 1);
  if (any(abs(p.xy) > vec2f(0.98))) { return 1.0; }
  let uv = p.xy * vec2f(0.5, -0.5) + 0.5;
  let scale = length(vec3f(scene.light[0][0], scene.light[1][0], scene.light[2][0]));
  let reach = max(0.0024 * scale * 0.5, 1.6 / 2048);
  let turn = 6.2832 * fract(52.9829 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
  var sum = 0.0;
  for (var i = 0; i < 24; i++) {
    let a = turn + f32(i) * 2.39996; let r = sqrt((f32(i) + 0.5) / 24) * reach;
    sum += textureSampleCompareLevel(shade, nearer, uv + r * vec2f(cos(a), sin(a)), p.z - 0.0009);
  }
  return sum / 24;
}

// Shine of a rough film. a: roughness squared.
fn film(nh: f32, nv: f32, nl: f32, vh: f32, a: f32) -> f32 {
  let d = nh * nh * (a * a - 1) + 1;
  let see = 0.5 / max(mix(2 * nl * nv, nl + nv, a), 1e-3);
  return a * a / (3.1416 * d * d) * see * (0.028 + 0.972 * pow(1 - vh, 5)) * nl;
}
fn shineOf(n: vec3f, v: vec3f, l: vec3f, rough: f32, tight: f32) -> f32 {
  let h = normalize(v + l); let nl = clamp(dot(n, l), 0, 1);
  let nh = clamp(dot(n, h), 0, 1); let nv = clamp(dot(n, v), 0.03, 1); let vh = clamp(dot(v, h), 0, 1);
  return (1 - tight) * film(nh, nv, nl, vh, rough * rough) + tight * film(nh, nv, nl, vh, rough * rough * 0.3);
}
// The room as a mirror would show it: a wide lamp high up, one beside, one behind, and the wall.
fn lamp(r: vec3f, to: vec3f, wide: f32, soft: f32) -> f32 { return smoothstep(cos(min(wide + soft, 3.1)), cos(max(wide - soft, 0.0)), dot(r, to)); }
fn room(r: vec3f, rough: f32) -> vec3f {
  let soft = 0.05 + rough * 1.1; let less = 1 / (1 + 3 * rough);
  return mix(vec3f(0.16, 0.14, 0.13), vec3f(0.44, 0.50, 0.55), smoothstep(-0.6 - rough, 0.7 + rough, r.y))
    + lamp(r, normalize(vec3f(0, 1, 0) + scene.sun.xyz * 0.3), 0.55, soft) * vec3f(1.0, 1.02, 1.05) * less
    + lamp(r, scene.fill.xyz, 0.38, soft) * vec3f(0.75, 0.90, 1.05) * less
    + lamp(r, scene.back.xyz, 0.42, soft) * vec3f(1.5, 1.55, 1.6) * less;
}
fn mirror(n: vec3f, v: vec3f, rough: f32, f0: f32) -> f32 {  // how much of the room shows
  let nv = clamp(dot(n, v), 0, 1); let r = rough * vec4f(-1, -0.0275, -0.572, 0.022) + vec4f(1, 0.0425, 1.04, -0.04);
  let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y; let ab = vec2f(-1.04, 1.04) * a + r.zw;
  return f0 * ab.x + ab.y;
}

// Tiles laid on the body from its three sides, by the place on the body as it was made, so they
// neither swim when it moves nor stop at a seam. xyz: slopes, w: their spread.
fn tiles(home: vec3f, dx: vec3f, dy: vec3f, side: vec3f, size: f32) -> vec4f {
  var w = max(pow(abs(side), vec3f(5)) - 0.02, vec3f(0)); w /= max(w.x + w.y + w.z, 1e-6);
  var out = vec4f(0);
  if (w.x > 0) { let t = textureSampleGrad(grain, quickly, home.zy / size, dx.zy / size, dy.zy / size); out += w.x * vec4f(0, t.y * 2 - 1, t.x * 2 - 1, t.z); }
  if (w.y > 0) { let t = textureSampleGrad(grain, quickly, home.xz / size, dx.xz / size, dy.xz / size); out += w.y * vec4f(t.x * 2 - 1, 0, t.y * 2 - 1, t.z); }
  if (w.z > 0) { let t = textureSampleGrad(grain, quickly, home.xy / size, dx.xy / size, dy.xy / size); out += w.z * vec4f(t.x * 2 - 1, t.y * 2 - 1, 0, t.z); }
  return out;
}
fn blotch(home: vec3f, dx: vec3f, dy: vec3f, side: vec3f, size: f32) -> f32 {
  var w = max(pow(abs(side), vec3f(3)) - 0.05, vec3f(0)); w /= max(w.x + w.y + w.z, 1e-6);
  var sum = 0.0;
  if (w.x > 0) { sum += w.x * textureSampleGrad(grain, quickly, home.zy / size, dx.zy / size, dy.zy / size).a; }
  if (w.y > 0) { sum += w.y * textureSampleGrad(grain, quickly, home.xz / size, dx.xz / size, dy.xz / size).a; }
  if (w.z > 0) { sum += w.z * textureSampleGrad(grain, quickly, home.xy / size, dx.xy / size, dy.xy / size).a; }
  return sum * 2 - 1;
}
// Tilts the skin by a height that rises by rise.x and rise.y metres from one pixel to the next.
fn tilt(n: vec3f, px: vec3f, py: vec3f, rise: vec2f) -> vec3f {
  let a = cross(py, n); let b = cross(n, px); let whole = dot(px, a);
  if (abs(whole) < 1e-16) { return n; }
  var up = (rise.x * a + rise.y * b) / whole;
  up *= min(1.0, 0.9 / max(length(up), 1e-6));
  return normalize(n - up);
}

struct Paint {  // everything a pixel is made from
  at: vec3f, n: vec3f, v: vec3f, base: vec3f, home: vec3f, side: vec3f, curve: f32,
  open: f32, face: f32, eye: f32, wet: f32, nail: f32, lip: f32, thick: f32,
  pixel: vec2f, rough: f32, blood: f32,   // from the maps; ordinary skin is 0.59 and 0.35
  rise: vec2f, spread: f32,
}

// Eyes -----------------------------------------------------------------------
// A white ball with a clear bulge in front. The iris lies a few millimetres behind the bulge, so
// it shifts and swells as one looks round it, and the lamp shows in the wet front.
fn chance(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.547); }
fn ripple(p: vec2f, round: f32) -> f32 {  // smooth noise that closes after that many steps of x
  let i = floor(p); let f = fract(p); let s = f * f * (3 - 2 * f);
  let a = vec2f(i.x - round * floor(i.x / round), i.y); let b = vec2f(i.x + 1 - round * floor((i.x + 1) / round), i.y);
  return mix(mix(chance(a), chance(b), s.x), mix(chance(a + vec2f(0, 1)), chance(b + vec2f(0, 1)), s.x), s.y);
}
const BALL = 0.0161;   // metres
const IRIS = 0.0060;
const PUPIL = 0.0018;
fn eyeLight(p: Paint, px: vec3f, py: vec3f, dx: vec3f, dy: vec3f) -> vec3f {
  let side = sign(p.home.x);
  let q = normalize(p.home - vec3f(side * 0.0282, 1.5599, 0.0665));
  let ahead = normalize(vec3f(side * 0.087 + scene.gaze.x, scene.gaze.y, 1));
  // From the room to the head as it was made: how the pixel steps lie in both.
  let a = cross(py, p.n); let b = cross(p.n, px); let whole = dot(px, a);
  let k = select(1 / whole, 0.0, abs(whole) < 1e-18);
  let v = p.v; let l = scene.sun.xyz;
  let vh = normalize(dot(v, a) * k * dx + dot(v, b) * k * dy + dot(v, p.n) * q);
  let lh = normalize(dot(l, a) * k * dx + dot(l, b) * k * dy + dot(l, p.n) * q);

  let out = length(q - ahead * dot(q, ahead)) * BALL;  // metres from the middle of the pupil
  let clear = smoothstep(0.0066, 0.0052, out) * step(0, q.z);
  let bulge = normalize(q * BALL - ahead * (BALL - 0.0084));
  let nh = normalize(mix(q, bulge, clear));
  // The same tilt for the world: along the pixel steps.
  let tilted = nh - q; let ah = cross(dy, q); let bh = cross(q, dx); let wh = dot(dx, ah);
  let kh = select(1 / wh, 0.0, abs(wh) < 1e-18);
  let n = normalize(p.n + (dot(tilted, ah) * px + dot(tilted, bh) * py) * kh);

  // Through the clear front to the iris.
  let into = refract(-vh, nh, 1 / 1.336); let start = q * BALL;
  let far = (dot(start, ahead) - 0.0141) / max(-dot(into, ahead), 0.2);
  let hit = start + into * max(far, 0); let flat = hit - ahead * dot(hit, ahead);
  let r = length(flat); let t = clamp((r - PUPIL) / (IRIS - PUPIL), 0, 1);
  let angle = atan2(flat.y, dot(flat, normalize(cross(vec3f(0, 1, 0), ahead)))) / 6.2832 + 0.5;
  let bent = angle + 0.012 * (ripple(vec2f(angle * 24, t * 4), 24) - 0.5);  // no thread runs quite straight
  let fibre = 0.42 * ripple(vec2f(bent * 70, t * 2.6), 70) + 0.33 * ripple(vec2f(bent * 160, t * 4.5 + 3), 160) + 0.25 * ripple(vec2f(angle * 30, t * 7 + 11), 30);
  let cloud = ripple(vec2f(angle * 9, t * 2.5 + 7), 9);
  var iris = scene.iris.rgb * mix(0.40, 1.30, smoothstep(0.22, 0.80, fibre)) * mix(0.70, 1.15, cloud);
  iris *= 1 + 0.55 * smoothstep(0.18, 0.05, abs(t - 0.26));              // the ring round the pupil
  iris = mix(iris, iris * vec3f(1.15, 1.0, 0.85), smoothstep(0.45, 0.1, t));
  iris *= mix(1.0, 0.16, smoothstep(0.72, 1.0, t));                      // dark rim
  iris *= smoothstep(PUPIL - 0.00012, PUPIL + 0.00022, r);
  // The front gathers light on the side away from the lamp.
  let across = lh - ahead * dot(lh, ahead);
  let gather = 0.55 + 0.75 * smoothstep(-0.8, 1.0, -dot(flat / IRIS, across) * 1.6) * t;

  let open = clamp(p.open * 1.1, 0, 1); let shown = softShadow(p.at, p.n, p.pixel);
  let lit = smoothstep(0.0, 0.55, open);
  let around = (sky(p.n.y) * 1.25 + soften(vec3f(dot(p.n, scene.fill.xyz)), vec3f(0.2)) * FILL * 1.5) * mix(0.30, 1.0, lit);
  let direct = KEY * shown * mix(0.55, 1, lit);
  let white = p.base * vec3f(0.80, 0.765, 0.74) * (soften(vec3f(dot(p.n, l)), vec3f(0.30, 0.20, 0.17)) * direct * 0.75 + around);
  let coloured = iris * (max(dot(ahead, lh), 0.15) * direct * gather * 0.95 + around * 1.1);
  var colour = mix(white, coloured, smoothstep(0.0064, 0.0055, out) * step(0, q.z));

  // The wet front: the lamp as a soft square window, a weaker one beside it, and the room.
  let m = reflect(-v, n); let u = normalize(cross(vec3f(0, 1, 0), l)); let w = cross(l, u);
  let pane = vec2f(dot(m, u), dot(m, w)) / max(dot(m, l), 0.05);
  let window = smoothstep(0.24, 0.19, abs(pane.x)) * smoothstep(0.30, 0.25, abs(pane.y)) * step(0, dot(m, l));
  let free = smoothstep(0.04, 0.30, open);
  colour += window * mix(0.35, 1, shown) * vec3f(1.05, 1.03, 1.0) * free;
  colour += lamp(m, scene.fill.xyz, 0.16, 0.05) * vec3f(0.10, 0.12, 0.14) * free;
  colour += room(m, 0.08) * mirror(n, v, 0.08, 0.025) * 0.8 * free;
  return colour;
}

fn skinLight(p: Paint, px: vec3f, py: vec3f, dx: vec3f, dy: vec3f) -> vec3f {
  let l = scene.sun.xyz; let fill = scene.fill.xyz; let back = scene.back.xyz; let v = p.v;
  let tone = scene.tune.x; let blood = scene.tune.y; let shine = scene.tune.z; let pores = scene.tune.w;
  let bare = 1 - max(p.eye, max(p.wet, p.nail));
  let oil = 1 - smoothstep(0.36, 0.60, p.rough);

  // Pores and the fine net of lines, near and a size larger so something is left from afar.
  let near = tiles(p.home, dx, dy, p.side, 0.016); let wide = tiles(p.home, dx, dy, p.side, 0.0437);
  let much = pores * bare * mix(0.55, mix(0.55, 1.0, oil), p.face) * mix(1, 0.7, p.lip);
  let bumps = (near.xyz * 0.42 + wide.xyz * 0.30) * much;
  let rise = vec2f(dot(bumps, dx), dot(bumps, dy)) + p.rise * pores * max(bare, 0.4);
  let fine = tilt(p.n, px, py, rise);
  let spread = (near.w * 0.10 + wide.w * 0.05) * much * much + p.spread * pores * pores;

  // Colour: brown lies in the top layer, blood under it. Both take light away, each its own.
  let one = blotch(p.home, dx, dy, p.side, 0.23); let two = blotch(p.home, dx, dy, p.side, 0.071);
  let brown = tone + (0.10 * one + 0.07 * two) * bare;
  let red = blood * 0.8 + (0.16 * (p.blood - 0.35) * (1 + 2 * blood) + 0.06 * two - 0.04 * one) * bare;
  let base = p.base * exp(-brown * vec3f(0.42, 0.86, 1.45) * mix(0.25, 1, bare) - red * vec3f(0.06, 0.62, 0.50) * mix(0.25, 1, bare));

  let open = clamp(p.open * 1.06, 0, 1);
  let far = wander(p.curve) * mix(0.35, 0.8 + 0.6 * p.blood, bare);
  // Red light forgets the bumps, blue still shows them.
  let nr = normalize(mix(p.n, fine, 0.18)); let ng = normalize(mix(p.n, fine, 0.50)); let nb = normalize(mix(p.n, fine, 0.68));
  let raw = dot(p.n, l);
  let shown = softShadow(p.at, p.n, p.pixel);
  // The edge of a shadow bleeds red into the dark.
  let sun = max(pow(vec3f(shown), vec3f(0.80, 0.97, 1.03)), vec3f(smoothstep(0.12, -0.10, raw)) * vec3f(0.28, 0.13, 0.09));
  var light = soften(vec3f(dot(nr, l), dot(ng, l), dot(nb, l)), far) * sun * KEY * mix(0.8, 1, open);
  light += soften(vec3f(dot(nr, fill), dot(ng, fill), dot(nb, fill)), far * 1.5) * FILL * open;
  light += soften(vec3f(dot(nr, back), dot(ng, back), dot(nb, back)), far * 1.5) * BEHIND * open;
  // What is shaded by skin is lit by skin: warm, not grey.
  let around = sky(ng.y);
  light += around * pow(vec3f(open), vec3f(0.72, 1.12, 1.25));
  // Light that lit skin close by throws into the shadow.
  light += (1 - shown) * smoothstep(-0.5, 0.4, raw) * vec3f(0.085, 0.048, 0.036) * open;
  // Only what faces away from the lamp can be lit through; thick parts let nothing pass.
  if (raw < 0) { light += through(p.at, p.n) * min(-1.2 * raw, 1) * KEY * 0.6 * bare * smoothstep(0.05, 0.6, open) * (1 - p.thick); }
  // The upper lip throws light up under the nose.
  light += p.thick * smoothstep(0.45, 0.85, open) * smoothstep(0.35, -0.15, raw) * vec3f(0.150, 0.112, 0.094);
  var colour = base * light;

  // The film on top.
  var rough = clamp(p.rough * 0.92 - 0.03 * one, 0.22, 0.75);
  rough = mix(rough, 0.42, p.lip); rough = mix(rough, 0.27, p.nail); rough = mix(rough, 0.16, p.wet); rough = mix(rough, 0.09, p.eye);
  rough = mix(rough, rough / max(shine, 0.4), 0.35 * bare);
  let film0 = clamp(rough * rough, 0.004, 1);
  let r = sqrt(sqrt(clamp(film0 * film0 + min(spread, 0.14), 0.00004, 1)));
  let block = clamp(pow(clamp(dot(fine, v), 0, 1) + open, exp2(-16 * r - 1)) - 1 + open, 0, 1);
  let strength = mix(shine, 1, 1 - bare) * mix(mix(0.72, 1.0, oil), 0.9, p.lip) * mix(1, smoothstep(0.35, 0.8, p.open), p.thick);
  let tight = 0.18 * bare;
  colour += shineOf(fine, v, l, max(r, 0.16), tight) * shown * KEY * 3.1 * strength;
  colour += shineOf(fine, v, back, max(r, 0.2), tight) * open * vec3f(1.5, 1.6, 1.7) * strength;
  colour += room(reflect(-v, fine), r) * mirror(fine, v, r, 0.028) * block * strength * 0.9;
  // Down, the finest hairs, catches light where the body turns away.
  let rim = pow(1 - clamp(dot(p.n, v), 0, 1), 3.2) * bare * (1 - p.lip);
  colour += rim * 0.05 * (soften(vec3f(raw), vec3f(0.35)) * shown * KEY + around * open + soften(vec3f(dot(p.n, back)), vec3f(0.4)) * 0.6) * open;
  // Lips are moist: a second, thin and clear film, wetter towards the mouth.
  if (p.lip > 0.05) {
    let moist = p.lip * shine * (0.65 + 0.35 * smoothstep(0.75, 0.35, p.open));
    let smoother = normalize(mix(p.n, fine, 0.6));
    colour += moist * (shineOf(smoother, v, l, 0.24, 0) * shown * KEY * 1.5 + room(reflect(-v, smoother), 0.22) * mirror(smoother, v, 0.22, 0.03) * open * 0.7);
  }
  // Between closed lips it is dark.
  colour *= mix(1.0, mix(0.12, 1.0, smoothstep(0.0, 0.30, p.open)), p.wet);
  // Bright skin rolls off gently, as on film, rather than burning out.
  // Mostly all three colours together, so that it stays the colour of skin.
  let most = max(colour.r, max(colour.g, colour.b)); let over = max(most - 0.7, 0.0); let each = max(colour - 0.7, vec3f(0));
  return mix(min(colour, vec3f(0.7)) + each / (1 + 0.9 * each), colour * (min(most, 0.7) + over / (1 + 0.9 * over)) / max(most, 1e-4), 0.7);
}
`;

// The slopes of the bumps in the maps. Worked out once on the card.
export const RELIEF = /* wgsl */`
@group(0) @binding(0) var maps: texture_2d<f32>;
@group(0) @binding(1) var evenly: sampler;
@group(0) @binding(2) var parts: texture_2d<f32>;
@vertex fn whole(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i & 1u) * 4 - 1, f32(i >> 1u) * 4 - 1, 0, 1); }
fn high(uv: vec2f) -> f32 { return (textureSampleLevel(maps, evenly, uv, 0).r - 0.502) * 0.00055; }  // metres
@fragment fn slopes(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(maps)); let uv = at.xy / size; let d = 1 / size;
  let s = vec2f(high(uv + vec2f(d.x, 0)) - high(uv - vec2f(d.x, 0)), high(uv + vec2f(0, d.y)) - high(uv - vec2f(0, d.y))) / 2;
  let part = textureSampleLevel(parts, evenly, uv, 0);
  let steep = dot(s, s) * pow(part.g * 10000, 2);
  return vec4f(clamp(s / 1.6e-4 * 0.5 + 0.5, vec2f(0), vec2f(1)), clamp(steep, 0, 1), part.r);
}`;

// Halves a picture, for its smaller copies.
export const HALF = /* wgsl */`
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var evenly: sampler;
struct Out { @builtin(position) at: vec4f, @location(0) uv: vec2f }
@vertex fn whole(@builtin(vertex_index) i: u32) -> Out { let c = vec2f(f32(i & 1u) * 2, f32(i >> 1u) * 2); return Out(vec4f(c * vec2f(2, -2) + vec2f(-1, 1), 0, 1), c); }
@fragment fn half(i: Out) -> @location(0) vec4f { return textureSample(picture, evenly, i.uv); }`;

// The small tile of skin, 16 mm wide: the bytes of each level.
export const TILE = 512;
export function tile() {
  const n = TILE;
  let seed = 7;
  const chance = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  const wrap = (v) => ((v % n) + n) % n;
  // Skin: a net of fine lines between small cells, and pores where some of them meet.
  const cells = 30, side = n / cells, px = [], py = [];
  for (let i = 0; i < cells * cells; i++) { px.push((i % cells + .15 + .7 * chance()) * side); py.push((Math.floor(i / cells) + .15 + .7 * chance()) * side); }
  const skin = new Float32Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const cx = Math.floor(x / side), cy = Math.floor(y / side);
    let a = 1e9, b = 1e9;
    for (let j = -1; j < 2; j++) for (let i = -1; i < 2; i++) {
      const k = ((cy + j + cells) % cells) * cells + (cx + i + cells) % cells;
      let dx = Math.abs(px[k] - x), dy = Math.abs(py[k] - y);
      if (dx > n / 2) dx = n - dx; if (dy > n / 2) dy = n - dy;
      const d = Math.hypot(dx, dy);
      if (d < a) { b = a; a = d; } else if (d < b) b = d;
    }
    const line = Math.exp(-(((b - a) / 2.6) ** 2));
    skin[y * n + x] = -0.55 * line + 0.35 * (1 - (a / side) ** 2);
  }
  for (let i = 0; i < 420; i++) {
    const x0 = chance() * n, y0 = chance() * n, r = 3.2 + 3.4 * chance(), deep = .7 + .9 * chance(), long = 1 + .5 * chance(), turned = chance() * 3.14;
    for (let y = -16; y <= 16; y++) for (let x = -16; x <= 16; x++) {
      const u = (x * Math.cos(turned) + y * Math.sin(turned)) / long, v = -x * Math.sin(turned) + y * Math.cos(turned);
      skin[wrap(Math.round(y0) + y) * n + wrap(Math.round(x0) + x)] -= deep * Math.exp(-(u * u + v * v) / (r * r));
    }
  }
  // Blotches of all sizes, seamless.
  const blotch = new Float32Array(n * n);
  for (let grid = 4, part = 1; grid <= 64; grid *= 2, part *= .62) {
    const g = Float32Array.from({ length: grid * grid }, () => chance() * 2 - 1), s = (t) => t * t * (3 - 2 * t);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const u = x / n * grid, v = y / n * grid, i = Math.floor(u), j = Math.floor(v), a = s(u - i), b = s(v - j), q = (p, r) => g[(r % grid) * grid + p % grid];
      blotch[y * n + x] += part * ((q(i, j) * (1 - a) + q(i + 1, j) * a) * (1 - b) + (q(i, j + 1) * (1 - a) + q(i + 1, j + 1) * a) * b);
    }
  }
  const dot = 0.016 / n, deep = 0.00005, levels = [];
  let now = new Float32Array(4 * n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const o = 4 * (y * n + x), sx = deep * (skin[y * n + wrap(x + 1)] - skin[y * n + wrap(x - 1)]) / 2 / dot, sy = deep * (skin[wrap(y + 1) * n + x] - skin[wrap(y - 1) * n + x]) / 2 / dot;
    now[o] = Math.max(-1, Math.min(1, sx)); now[o + 1] = Math.max(-1, Math.min(1, sy)); now[o + 2] = Math.min(1, now[o] ** 2 + now[o + 1] ** 2); now[o + 3] = Math.max(-1, Math.min(1, blotch[y * n + x] * .8));
  }
  for (let size = n; ; size /= 2) {
    const bytes = new Uint8Array(4 * size * size);
    for (let i = 0; i < bytes.length; i++) bytes[i] = Math.round(255 * (i % 4 === 2 ? now[i] : now[i] * .5 + .5));
    levels.push(bytes);
    if (size === 1) return levels;
    const h = size / 2, next = new Float32Array(4 * h * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < h; x++) for (let c = 0; c < 4; c++) next[4 * (y * h + x) + c] = (now[4 * (2 * y * size + 2 * x) + c] + now[4 * (2 * y * size + 2 * x + 1) + c] + now[4 * ((2 * y + 1) * size + 2 * x) + c] + now[4 * ((2 * y + 1) * size + 2 * x + 1) + c]) / 4;
    now = next;
  }
}
