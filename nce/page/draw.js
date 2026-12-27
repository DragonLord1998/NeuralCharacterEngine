// draws the character, its shadow, the floor, and what somebody does to it. WebGL 2, no library
import { add, box, cross, lookAt, meet, multiply, perspective, unit } from './space.js';

const SHADOW = 1024;
const LIGHT = unit([0.45, 1, 0.55]);

const SKIN = `
  layout(location=0) in vec3 place; layout(location=1) in vec3 normal; layout(location=2) in vec2 uv;
  layout(location=3) in vec4 weights; layout(location=4) in uvec4 bones;
  uniform highp sampler2D turns;
  mat4x3 bone(uint b) {
    vec4 x = texelFetch(turns, ivec2(0, b), 0), y = texelFetch(turns, ivec2(1, b), 0), z = texelFetch(turns, ivec2(2, b), 0);
    return mat4x3(vec3(x.x, y.x, z.x), vec3(x.y, y.y, z.y), vec3(x.z, y.z, z.z), vec3(x.w, y.w, z.w));
  }
  mat4x3 moved() { return weights.x * bone(bones.x) + weights.y * bone(bones.y) + weights.z * bone(bones.z) + weights.w * bone(bones.w); }`;
const HAIR = 5; // the place of the first of its two attributes: the character has the ones before
const HEAD = '#version 300 es\nprecision highp float; precision highp int;\n';
const SHADE = `
  uniform highp sampler2DShadow shadow;
  float lit(vec3 s) {
    float sum = 0.0;
    for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) sum += texture(shadow, vec3(s.xy + vec2(x, y) * 1.4 / ${SHADOW}.0, s.z));
    return sum / 9.0;
  }
  vec3 seen(vec3 c) { return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)); }`;

const PROGRAMS = {
  body: [
    `${HEAD}${SKIN}
    uniform mat4 view, sun; uniform vec3 eyes[2]; uniform uint sight[2]; out vec3 at, n, s, ball; out vec2 t; out float hard;
    void main() {
      mat4x3 M = moved(); at = M * vec4(place, 1.0); n = mat3(M) * normal; t = uv;
      vec4 q = sun * vec4(at + normalize(n) * 0.012, 1.0); s = q.xyz * 0.5 + 0.5;
      hard = dot(weights, vec4(texelFetch(turns, ivec2(3, bones.x), 0).x, texelFetch(turns, ivec2(3, bones.y), 0).x,
                               texelFetch(turns, ivec2(3, bones.z), 0).x, texelFetch(turns, ivec2(3, bones.w), 0).x));
      ball = bones.x == sight[0] ? place - eyes[0] : bones.x == sight[1] ? place - eyes[1] : vec3(0.0);
      gl_Position = view * vec4(at, 1.0);
    }`,
    `${HEAD}${SHADE}
    in vec3 at, n, s, ball; in vec2 t; in float hard; out vec4 paper;
    uniform vec3 colour, eye, light; uniform vec3 ahead; uniform sampler2D picture; uniform float pictured, effort;
    void main() {
      vec3 N = normalize(n), V = normalize(eye - at), H = normalize(V + light);
      vec3 c = colour * mix(vec3(1.0), texture(picture, t).rgb, pictured);
      if (pictured < 0.5 && dot(ball, ball) > 1e-6) {               // eyes without a picture get an iris and a pupil
        float a = acos(clamp(dot(normalize(ball), ahead), -1.0, 1.0));
        c = mix(mix(vec3(0.01), vec3(0.12, 0.07, 0.04), smoothstep(0.19, 0.22, a)), c, smoothstep(0.46, 0.50, a));
      }
      vec3 calm = vec3(0.92, 1.0, 1.0) * dot(c, vec3(0.3, 0.6, 0.1));  // grey, but a suit stays darker than skin
      vec3 heat = mix(calm, vec3(0.66, 0.05, 0.02), smoothstep(0.02, 0.6, hard));
      c = mix(c, heat, effort);
      float d = max(0.0, (dot(N, light) + 0.18) / 1.18) * mix(0.25, 1.0, lit(s));
      vec3 around = mix(vec3(0.27, 0.26, 0.25), vec3(0.42, 0.46, 0.48), N.y * 0.5 + 0.5);
      float edge = pow(1.0 - max(0.0, dot(N, V)), 4.0);
      vec3 sum = c * (around + d * vec3(0.86, 0.82, 0.76)) + d * 0.08 * pow(max(0.0, dot(N, H)), 28.0) + edge * 0.05;
      paper = vec4(seen(sum), 1.0);
    }`,
  ],
  cast: [`${HEAD}${SKIN} uniform mat4 sun; void main() { gl_Position = sun * vec4(moved() * vec4(place, 1.0), 1.0); }`, `${HEAD} void main() {}`],
  // one line for every hair. It goes along with the head like a cap: how hair falls is the work of others
  hair: [
    `${HEAD}${SHADE}
    layout(location=${HAIR}) in vec3 place; layout(location=${HAIR + 1}) in vec3 along;
    uniform highp sampler2D turns; uniform mat4 view, sun; uniform vec3 eye, light, colour; uniform float size, effort; uniform int bone, points; out vec3 c;
    void main() {
      vec4 x = texelFetch(turns, ivec2(0, bone), 0), y = texelFetch(turns, ivec2(1, bone), 0), z = texelFetch(turns, ivec2(2, bone), 0), p = vec4(place * size, 1.0);
      vec3 at = vec3(dot(x, p), dot(y, p), dot(z, p)), t = normalize(vec3(dot(x.xyz, along), dot(y.xyz, along), dot(z.xyz, along)));
      vec4 q = sun * vec4(at + light * 0.02, 1.0);
      float day = mix(0.3, 1.0, lit(q.xyz * 0.5 + 0.5)), across = dot(t, light), glance = dot(t, normalize(light + normalize(eye - at)));
      float down = float(gl_VertexID % points) / float(points - 1), one = fract(sin(float(gl_VertexID / points) * 12.9898) * 43758.5453);
      vec3 own = colour * (0.7 + 0.9 * one) * mix(0.5, 1.0, min(1.0, 4.0 * down));   // no hair is quite like the next; dark at the roots
      own = mix(own, vec3(0.11), effort);
      c = own * (0.45 + 1.1 * day * sqrt(max(0.0, 1.0 - across * across))) + day * 0.045 * (0.4 + one) * pow(max(0.0, 1.0 - glance * glance), 40.0);
      gl_Position = view * vec4(at, 1.0);
    }`,
    `${HEAD} in vec3 c; out vec4 paper; void main() { paper = vec4(pow(c, vec3(1.0 / 2.2)), 1.0); }`,
  ],
  floor: [
    `${HEAD} layout(location=0) in vec3 place; uniform mat4 view, sun; uniform vec3 middle; out vec3 at, s;
    void main() { at = vec3(place.x * 14.0 + middle.x, 0.0, place.z * 14.0 + middle.z); vec4 q = sun * vec4(at, 1.0); s = q.xyz * 0.5 + 0.5; gl_Position = view * vec4(at, 1.0); }`,
    `${HEAD}${SHADE}
    in vec3 at, s; out vec4 paper; uniform vec3 middle, room; uniform vec4 goal;
    float line(float d, float w) { float f = fwidth(d); return 1.0 - smoothstep(w, w + f * 1.5, abs(d)); }
    void main() {
      vec2 m = abs(fract(at.xz + 0.5) - 0.5);                        // a small cross at every metre, like tape on a stage
      float mark = max(line(m.x, 0.006) * step(m.y, 0.05), line(m.y, 0.006) * step(m.x, 0.05)) * 0.35;
      float ring = line(length(at.xz - goal.xy) - 0.16, 0.009) * goal.z * 0.75;
      bool inside = all(greaterThan(s, vec3(0.0))) && all(lessThan(s, vec3(1.0)));
      float dark = inside ? 1.0 - lit(s) : 0.0;
      vec3 c = mix(room * 1.045, vec3(0.09, 0.15, 0.17), max(mark, ring));
      c *= 1.0 - 0.34 * dark;
      float far = smoothstep(3.0, 11.0, length(at.xz - middle.xz));
      paper = vec4(mix(c, room, far), 1.0);
    }`,
  ],
  plain: [
    `${HEAD} layout(location=0) in vec3 place; uniform mat4 view; uniform vec3 a, b; uniform vec2 thick; out vec3 n;
    void main() {
      vec3 d = b - a, z = normalize(d), x = normalize(abs(z.y) < 0.9 ? cross(z, vec3(0, 1, 0)) : cross(z, vec3(1, 0, 0))), y = cross(z, x);
      n = x * place.x + y * place.y; gl_Position = view * vec4(a + d * place.z + n * mix(thick.x, thick.y, place.z), 1.0);
    }`,
    `${HEAD} in vec3 n; out vec4 paper; uniform vec3 light; void main() { paper = vec4(vec3(0.78, 0.215, 0.12) * (0.86 + 0.2 * dot(normalize(n), light)), 1.0); }`,
  ],
};

export class Stage {
  constructor(canvas) {
    const gl = (this.gl = canvas.getContext('webgl2', { antialias: true, alpha: false }));
    if (!gl) throw Error('This browser cannot draw in 3D (WebGL 2 is missing or turned off).');
    this.canvas = canvas;
    this.use = {};
    for (const [name, both] of Object.entries(PROGRAMS)) this.use[name] = this.program(name, both);
    this.floor = this.shape(new Float32Array([-1, 0, -1, -1, 0, 1, 1, 0, -1, 1, 0, 1]), [0, 1, 2, 2, 1, 3]);
    const round = [],
      sides = [];
    for (let k = 0; k <= 24; k++) for (const z of [0, 1]) round.push(Math.cos((k / 12) * Math.PI), Math.sin((k / 12) * Math.PI), z);
    for (let k = 0; k < 24; k++) sides.push(2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 2, 2 * k + 1, 2 * k + 3);
    this.tube = this.shape(new Float32Array(round), sides);
    this.turns = gl.createTexture();
    this.depth = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.depth);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SHADOW, SHADOW);
    this.sampling(gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    this.target = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.depth, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.white = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.white);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
  }

  sampling(how) {
    const gl = this.gl;
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, how);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
  }

  program(name, both) {
    const gl = this.gl,
      p = gl.createProgram();
    both.forEach((text, k) => {
      const s = gl.createShader(k ? gl.FRAGMENT_SHADER : gl.VERTEX_SHADER);
      gl.shaderSource(s, text);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(`${name}: ${gl.getShaderInfoLog(s)}`);
      gl.attachShader(p, s);
    });
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(`${name}: ${gl.getProgramInfoLog(p)}`);
    const at = new Proxy({}, { get: (o, k) => (o[k] ??= gl.getUniformLocation(p, k)) });
    return { p, at };
  }

  shape(places, index) {
    const gl = this.gl,
      vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    this.numbers(0, places, 3);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(index), gl.STATIC_DRAW);
    return { vao, count: index.length };
  }

  numbers(slot, data, wide) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(slot);
    if (data instanceof Uint16Array) gl.vertexAttribIPointer(slot, wide, gl.UNSIGNED_SHORT, 0, 0);
    else if (data instanceof Int16Array) gl.vertexAttribPointer(slot, wide, gl.SHORT, true, 0, 0);
    else gl.vertexAttribPointer(slot, wide, gl.FLOAT, false, 0, 0);
  }

  /** the skin, as nce/demo.py packs it */
  load(buffer) {
    const gl = this.gl,
      n = new Uint32Array(buffer, 0, 1)[0],
      head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
    let at = 4 + n;
    const get = (Kind, count) => {
      const a = new Kind(buffer, at, count);
      at += a.byteLength;
      return a;
    };
    this.head = head;
    this.places = get(Float32Array, 3 * head.points);
    const uv = get(Float32Array, 2 * head.points);
    this.weights = get(Float32Array, 4 * head.points);
    this.faces = get(Uint32Array, 3 * head.faces);
    this.bones = get(Uint16Array, 4 * head.points);
    this.skin = gl.createVertexArray();
    gl.bindVertexArray(this.skin);
    [this.places, normals(this.places, this.faces), uv, this.weights, this.bones].forEach((a, k) => this.numbers(k, a, [3, 3, 2, 4, 4][k]));
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.faces, gl.STATIC_DRAW);
    if (head.hair) this.hair = this.lines(get(Int16Array, 3 * head.hair.count * head.hair.points), head.hair.points);
    gl.bindVertexArray(null);
    this.pictures = head.parts.map((p, k) => {
      if (p.picture) this.picture(k).catch(() => {}); // without it the part has its plain colour
      return null;
    });
  }

  /** hairs, one after the other, as lines that are drawn in one go */
  lines(places, points) {
    const gl = this.gl,
      n = places.length / 3,
      along = new Int16Array(places.length),
      index = [];
    for (let i = 0; i < n; i++) {
      const last = i % points == points - 1,
        a = 3 * (last ? i - 1 : i),
        d = unit([0, 1, 2].map((r) => places[a + 3 + r] - places[a + r]));
      d.forEach((v, r) => (along[3 * i + r] = 32767 * v));
      index.push(i);
      if (last) index.push(0xffffffff); // here ends a line
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    this.numbers(HAIR, places, 3);
    this.numbers(HAIR + 1, along, 3);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(index), gl.STATIC_DRAW);
    return { vao, count: index.length };
  }

  async picture(k) {
    const gl = this.gl,
      image = await createImageBitmap(await (await fetch(`picture/${k}`)).blob()),
      t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    this.pictures[k] = t;
  }

  /** matrices: bones x 12; work: how hard the joint of every bone works, 0 to 1 */
  pose(matrices, work) {
    this.matrices = matrices;
    const gl = this.gl,
      J = this.head.bones,
      data = new Float32Array(16 * J);
    data.set(matrices);
    // four texels in a row: the three rows of the matrix, then the effort
    for (let j = J - 1; j >= 0; j--) {
      data.copyWithin(16 * j, 12 * j, 12 * j + 12);
      data[16 * j + 12] = work[j];
    }
    gl.bindTexture(gl.TEXTURE_2D, this.turns);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4, J, 0, gl.RGBA, gl.FLOAT, data);
    this.sampling(gl.NEAREST);
  }

  /** a point of the skin of one bone, given in the room now -> its place in that bone, and back */
  keep(point, bone) {
    const m = this.matrices.subarray(12 * bone, 12 * bone + 12),
      d = [point[0] - m[3], point[1] - m[7], point[2] - m[11]];
    return [0, 1, 2].map((k) => m[k] * d[0] + m[4 + k] * d[1] + m[8 + k] * d[2]);
  }
  find(kept, bone) {
    const m = this.matrices.subarray(12 * bone, 12 * bone + 12);
    return [0, 1, 2].map((k) => m[4 * k] * kept[0] + m[4 * k + 1] * kept[1] + m[4 * k + 2] * kept[2] + m[4 * k + 3]);
  }

  /** the middle of the skin of one bone, in the room */
  middle(bone) {
    this.middles ??= {};
    if (!this.middles[bone]) {
      const sum = [0, 0, 0, 0];
      for (let i = 0; i < this.head.points; i++)
        for (let k = 0; k < 4; k++)
          if (this.bones[4 * i + k] == bone && this.weights[4 * i + k] > 0.5)
            [0, 1, 2, 3].forEach((r) => (sum[r] += r < 3 ? this.places[3 * i + r] : 1));
      this.middles[bone] = sum.slice(0, 3).map((v) => v / (sum[3] || 1));
    }
    return this.find(this.middles[bone], bone);
  }

  /** what a ray from the eye hits: { bone, at, far } or null */
  pick(from, way) {
    const { places: p, weights: w, bones: b, faces: f, matrices: m } = this,
      n = this.head.points,
      x = (this.moved ??= new Float32Array(3 * n));
    for (let i = 0; i < n; i++)
      for (let r = 0; r < 3; r++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) {
          const v = w[4 * i + k];
          if (!v) continue;
          const at = 12 * b[4 * i + k] + 4 * r;
          sum += v * (m[at] * p[3 * i] + m[at + 1] * p[3 * i + 1] + m[at + 2] * p[3 * i + 2] + m[at + 3]);
        }
        x[3 * i + r] = sum;
      }
    let far = Infinity,
      face = -1;
    const corner = (k) => [x[3 * f[k]], x[3 * f[k] + 1], x[3 * f[k] + 2]];
    for (let k = 0; k < f.length; k += 3) {
      const t = meet(from, way, corner(k), corner(k + 1), corner(k + 2));
      if (t < far) [far, face] = [t, k];
    }
    if (face < 0) return null;
    const i = f[face];
    let best = 0;
    for (let k = 1; k < 4; k++) if (w[4 * i + k] > w[4 * i + best]) best = k;
    return { bone: b[4 * i + best], at: add(from, way, far), far };
  }

  /** eye, to: the camera; lines: [{ from, to, thick }] in the colour of force; goal: x, z of where it walks to, how clear */
  draw({ eye, to, lines, goal, effort }) {
    const gl = this.gl,
      c = this.canvas,
      ratio = Math.min(2, devicePixelRatio || 1),
      w = Math.round(c.clientWidth * ratio),
      h = Math.round(c.clientHeight * ratio);
    if (c.width != w || c.height != h) [c.width, c.height] = [w, h];
    const view = (this.view = multiply(perspective(0.62, w / Math.max(1, h), 0.1, 60), lookAt(eye, to))),
      middle = [to[0], 0, to[2]],
      sun = multiply(box(1.9, 0.1, 9), lookAt(add([middle[0], 0.9, middle[2]], LIGHT, 4.5), [middle[0], 0.9, middle[2]])),
      room = [0xd5 / 255, 0xdd / 255, 0xdc / 255];
    gl.enable(gl.DEPTH_TEST);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.turns);
    // the shadow
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    gl.viewport(0, 0, SHADOW, SHADOW);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1.5, 3);
    let u = this.start('cast');
    gl.uniformMatrix4fv(u.sun, false, sun);
    gl.uniform1i(u.turns, 0);
    gl.bindVertexArray(this.skin);
    gl.drawElements(gl.TRIANGLES, this.faces.length, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.clearColor(...room, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.depth);
    // the character
    u = this.start('body');
    gl.uniformMatrix4fv(u.view, false, view);
    gl.uniformMatrix4fv(u.sun, false, sun);
    gl.uniform1i(u.turns, 0);
    gl.uniform1i(u.shadow, 1);
    gl.uniform1i(u.picture, 2);
    gl.uniform3fv(u.eye, eye);
    gl.uniform3fv(u.light, LIGHT);
    gl.uniform1f(u.effort, effort);
    gl.uniform3fv(
      u.eyes,
      this.head.eyes.flatMap((e) => e.at),
    );
    gl.uniform1uiv(
      u.sight,
      this.head.eyes.map((e) => e.bone),
    );
    gl.uniform3fv(u.ahead, this.head.ahead);
    gl.activeTexture(gl.TEXTURE2);
    this.head.parts.forEach((p, k) => {
      gl.bindTexture(gl.TEXTURE_2D, this.pictures[k] || this.white);
      gl.uniform1f(u.pictured, this.pictures[k] ? 1 : 0);
      gl.uniform3fv(u.colour, p.colour);
      gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_INT, 4 * p.start);
    });
    if (this.hair) {
      const { size, colour, bone, points } = this.head.hair;
      u = this.start('hair');
      gl.uniformMatrix4fv(u.view, false, view);
      gl.uniformMatrix4fv(u.sun, false, sun);
      gl.uniform1i(u.turns, 0);
      gl.uniform1i(u.shadow, 1);
      gl.uniform3fv(u.eye, eye);
      gl.uniform3fv(u.light, LIGHT);
      gl.uniform3fv(u.colour, colour);
      gl.uniform1f(u.size, size);
      gl.uniform1f(u.effort, effort);
      gl.uniform1i(u.bone, bone);
      gl.uniform1i(u.points, points);
      gl.bindVertexArray(this.hair.vao);
      gl.drawElements(gl.LINE_STRIP, this.hair.count, gl.UNSIGNED_INT, 0);
    }
    // the floor
    u = this.start('floor');
    gl.uniformMatrix4fv(u.view, false, view);
    gl.uniformMatrix4fv(u.sun, false, sun);
    gl.uniform1i(u.shadow, 1);
    gl.uniform3fv(u.middle, middle);
    gl.uniform3fv(u.room, room);
    gl.uniform4fv(u.goal, [...goal, 0]);
    gl.bindVertexArray(this.floor.vao);
    gl.drawElements(gl.TRIANGLES, this.floor.count, gl.UNSIGNED_SHORT, 0);
    // hands and pushes
    if (lines.length) {
      u = this.start('plain');
      gl.uniformMatrix4fv(u.view, false, view);
      gl.uniform3fv(u.light, LIGHT);
      gl.bindVertexArray(this.tube.vao);
      for (const l of lines) {
        gl.uniform3fv(u.a, l.from);
        gl.uniform3fv(u.b, l.to);
        gl.uniform2fv(u.thick, l.thick);
        gl.drawElements(gl.TRIANGLES, this.tube.count, gl.UNSIGNED_SHORT, 0);
      }
    }
    gl.bindVertexArray(null);
  }

  start(name) {
    this.gl.useProgram(this.use[name].p);
    return this.use[name].at;
  }
}

/** smooth normals; points at the same place count as one, or every seam would show */
function normals(p, f) {
  const same = new Map(),
    own = new Uint32Array(p.length / 3),
    out = new Float32Array(p.length);
  for (let i = 0; i < own.length; i++) {
    const key = `${Math.round(p[3 * i] * 1e5)},${Math.round(p[3 * i + 1] * 1e5)},${Math.round(p[3 * i + 2] * 1e5)}`;
    if (!same.has(key)) same.set(key, i);
    own[i] = same.get(key);
  }
  const at = (i) => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
  for (let k = 0; k < f.length; k += 3) {
    const a = at(f[k]),
      n = cross(add(at(f[k + 1]), a, -1), add(at(f[k + 2]), a, -1));
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) out[3 * own[f[k + c]] + r] += n[r];
  }
  for (let i = 0; i < own.length; i++) {
    const n = unit([0, 1, 2].map((r) => out[3 * own[i] + r]));
    if (own[i] == i) out.set(n, 3 * i);
  }
  for (let i = 0; i < own.length; i++) if (own[i] != i) out.copyWithin(3 * i, 3 * own[i], 3 * own[i] + 3);
  return out;
}
