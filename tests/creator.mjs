// The character creator as a visitor meets it: sizes, sliders, typed numbers, pulling, posing, a hop, and what lies under the suit.
//
//   PLAYWRIGHT=<folder of playwright> CHROME=<a Chromium with WebGPU> node tests/creator.mjs [a folder for pictures]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT || 'playwright');
const pictures = process.argv[2];
const kinds = { html: 'text/html', js: 'text/javascript', css: 'text/css', json: 'application/json', jpg: 'image/jpeg', png: 'image/png', woff2: 'font/woff2' };
const server = createServer(async (q, r) => {
  const name = decodeURIComponent(q.url.split('?')[0]).replace(/\/$/, '/index.html');
  try {
    const body = await readFile(path.join(root, path.normalize(name)));
    r.writeHead(200, { 'content-type': kinds[name.split('.').pop()] || 'application/octet-stream' }).end(body);
  } catch {
    r.writeHead(404).end();
  }
}).listen(0, '127.0.0.1');
await new Promise((go) => server.on('listening', go));

let bad = 0;
const say = (ok, text) => {
  if (!ok) bad++;
  console.log(`${ok ? 'ok ' : 'NOT'} ${text}`);
};
const browser = await chromium.launch({
  executablePath: process.env.CHROME,
  args: ['--headless=new', '--no-sandbox', '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan'],
});
try {
  const p = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const wrong = [];
  p.on('pageerror', (e) => wrong.push(e.message));
  p.on('console', (m) => m.type() === 'error' && wrong.push(m.text()));
  await p.goto(`http://127.0.0.1:${server.address().port}/creator/`);
  await p.waitForFunction(() => window.editor, null, { timeout: 30000 });
  await p.waitForTimeout(600);
  const sizes = () => p.evaluate(() => editor.model.measure(editor.state));
  const shot = async (name) => pictures && p.screenshot({ path: path.join(pictures, `${name}.png`) });
  const turn = (yaw) => p.evaluate((yaw) => { editor.camera.yaw = yaw; editor.ask('view'); }, yaw).then(() => p.waitForTimeout(400));
  const type = async (what, cm) => {
    await p.fill(`#size-${what}`, String(cm));
    await p.press(`#size-${what}`, 'Enter');
    await p.waitForTimeout(500);
    const got = await sizes();
    await p.click('#undo');
    await p.waitForTimeout(500);
    return got;
  };
  const first = await sizes();
  say(Math.abs(first.height - 165.8) < 0.3, `Alex is ${first.height.toFixed(1)} cm tall`);
  await turn(0.9);
  await shot('open');

  // ---- under the suit: no skin, no pictures of it ----
  const covered = await p.evaluate(async () => {
    const m = editor.model, of = (name) => m.meta.draws.filter((d) => m.meta.materials[d.material].name === name);
    const picture = await createImageBitmap(await (await fetch('data/alex_skin.jpg')).blob());
    const paper = new OffscreenCanvas(1024, 512).getContext('2d', { willReadFrequently: true });
    paper.drawImage(picture, 0, 0, 1024, 512);
    // the places in the picture that the faces of the skin use, with a rim
    const used = new OffscreenCanvas(1024, 512).getContext('2d', { willReadFrequently: true });
    used.fillStyle = used.strokeStyle = '#fff';
    used.lineWidth = 12;
    used.lineJoin = 'round';
    for (const d of of('Body')) for (let i = d.first; i < d.first + d.count; i += 3) {
      const q = [0, 1, 2].map((k) => [m.uv[2 * m.triangles[i + k]], m.uv[2 * m.triangles[i + k] + 1]]);
      const o = [0, 1].map((a) => Math.floor((q[0][a] + q[1][a] + q[2][a]) / 3));
      used.beginPath();
      q.forEach(([u, v], k) => used[k ? 'lineTo' : 'moveTo']((u - o[0]) * 1024, (v - o[1]) * 512));
      used.closePath(); used.fill(); used.stroke();
      used.fillRect((q[0][0] - o[0]) * 1024 - 6, (q[0][1] - o[1]) * 512 - 6, 12, 12); // faces of one colour lie on a single dot, and a path without width draws nothing
    }
    const a = paper.getImageData(0, 0, 1024, 512).data, b = used.getImageData(0, 0, 1024, 512).data;
    let empty = 0; const low = [255, 255, 255], high = [0, 0, 0];
    for (let i = 0; i < a.length; i += 4) if (!b[i + 3]) { empty++; for (let k = 0; k < 3; k++) { low[k] = Math.min(low[k], a[i + k]); high[k] = Math.max(high[k], a[i + k]); } }
    return { suit: of('Suit').length, names: Object.keys(m.meta.arrays), empty: empty / (1024 * 512), spread: Math.max(...high.map((v, k) => v - low[k])) };
  });
  say(covered.suit === 1 && !covered.names.some((n) => /inner|sculpt/.test(n)), 'the suit is part of the model, and nothing else is stored');
  say(covered.empty > 0.4 && covered.spread < 8, `where the skin does not show, its picture is one colour (${(100 * covered.empty).toFixed(0)} % of it, within ${covered.spread} of 255)`);

  // ---- sliders ----
  const folds = await p.evaluate(() => {
    const m = editor.model, s = editor.state, T = m.triangles, suit = m.meta.draws.find((d) => m.meta.materials[d.material].name === 'Suit'), start = m.standing(s), out = [];
    const way = (P, t) => {
      const [a, b, c] = [0, 1, 2].map((k) => 3 * T[t + k]), u = [0, 1, 2].map((k) => P[b + k] - P[a + k]), v = [0, 1, 2].map((k) => P[c + k] - P[a + k]);
      return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    };
    m.meta.sliders.forEach(({ name, low, high }, i) => {
      for (const v of [low, high]) {
        const identity = Float64Array.from(s.identity);
        identity[i] = v;
        const P = m.standing({ ...s, identity });
        let turned = 0;
        for (let t = suit.first; t < suit.first + suit.count; t += 3) { const a = way(start, t), b = way(P, t); if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < 0) turned++; }
        if (turned || !Object.values(m.measure({ ...s, identity })).every(Number.isFinite)) out.push(`${name} at ${v}: ${turned}`);
      }
    });
    return out;
  });
  say(!folds.length, `at both ends of all sliders the suit has no fold ${folds.join(', ')}`);
  const waist = await type('waist', 66), small = await type('height', 120), after = await sizes();
  say(Math.abs(waist.waist - 66) < 0.1, `66 cm typed for the waist gives ${waist.waist.toFixed(1)}`);
  say(small.height > 150, `120 cm typed for the height ends at ${small.height.toFixed(1)}`);
  say(Math.abs(after.waist - first.waist) + Math.abs(after.height - first.height) < 1e-6, 'undo brings the sizes back');

  // ---- the pointer ----
  const drag = async (from, by, steps = 10) => {
    await p.mouse.move(...from);
    await p.waitForTimeout(250);
    await p.mouse.down();
    await p.waitForTimeout(250);
    for (let i = 1; i <= steps; i++) { await p.mouse.move(from[0] + (by[0] * i) / steps, from[1] + (by[1] * i) / steps); await p.waitForTimeout(25); }
    await p.waitForTimeout(250);
    await p.mouse.up();
    await p.waitForTimeout(400);
  };
  const at = (joint, dx, dy) => p.evaluate(([joint, dx, dy]) => { const q = editor.model.skeleton(editor.state).places[editor.model.meta.joint_names.indexOf(joint)]; return editor.toScreen([q[0] + dx, q[1] + dy, q[2]]); }, [joint, dx, dy]);
  const suited = [['hips', 0, 0.05], ['spine_3', 0.08, -0.05], ['spine_1', 0, 0]];
  let still = true;
  for (const tool of ['shape', 'softness']) {
    await p.click(`[data-tool=${tool}]`);
    if (tool === 'softness') await p.click('input[value=grab]');
    for (const place of suited) {
      await turn(0);
      const before = await p.evaluate(() => editor.pack(editor.state));
      await drag(await at(...place), [70, 0]);
      const [now, yaw] = await p.evaluate(() => [editor.pack(editor.state), editor.camera.yaw]);
      still &&= now === before && Math.abs(yaw) > 0.1;
    }
  }
  say(still, 'a drag on the suit turns the figure and moves nothing');
  await turn(0);
  await p.click('[data-tool=pose]');
  await drag(await at('left_hand', 0.05, 0), [-60, 130]);
  await p.waitForTimeout(800);
  const bent = await p.evaluate(() => editor.state.rotations.filter((v) => Math.abs(v) > 1e-3).length);
  say(bent > 3, `a hand that is pulled takes the arm along (${bent} angles)`);
  await turn(0.9);
  await shot('pose');
  await p.click('[data-tool=softness]');
  await p.click('#hop');
  await p.waitForTimeout(3500);
  const off = await p.evaluate(() => { const o = editor.soft.out; let m = 0; for (let i = 0; i < 4 * editor.soft.count; i += 4) m = Math.max(m, Math.hypot(o[i], o[i + 1], o[i + 2])); return 1e3 * m; });
  say(off < 5, `after a hop everything is at rest again (${off.toFixed(1)} mm)`);
  say(await p.evaluate(() => { const t = editor.pack(editor.state); return editor.pack(editor.unpack(t)) === t; }), 'a saved figure opens as it was');
  say(!wrong.length && !(await p.evaluate(() => editor.gpu.errors.length)), `no errors ${wrong.join(' | ')}`);
} finally {
  await browser.close();
  server.close();
}
console.log(bad ? `${bad} NOT as it should be` : 'all as it should be');
process.exit(bad ? 1 : 0);
