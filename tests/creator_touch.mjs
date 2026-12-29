// The character creator on iPhone and iPad sizes, with fingers: the tape, two fingers, hold and pull, and turning the device.
//
//   PLAYWRIGHT=<folder of playwright> CHROME=<a Chromium with WebGPU> node tests/creator_touch.mjs [a folder for pictures]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

// The page takes skin and hair from NeuralShaders, which has to stand beside this folder.
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '../..');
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
  for (const [device, width, height] of [['iPhone', 402, 874], ['iPad', 1180, 820]]) {
    const context = await browser.newContext({ viewport: { width, height }, hasTouch: true, isMobile: true, deviceScaleFactor: 1 });
    const p = await context.newPage(), wrong = [];
    p.on('pageerror', (e) => wrong.push(e.message));
    p.on('console', (m) => m.type() === 'error' && wrong.push(m.text()));
    await p.goto(`http://127.0.0.1:${server.address().port}/NeuralCharacterEngine/creator/`);
    await p.waitForFunction(() => window.editor, null, { timeout: 60000 });
    await p.waitForTimeout(900);
    const wire = await context.newCDPSession(p);
    const touch = (type, ...points) => wire.send('Input.dispatchTouchEvent', { type, touchPoints: points.map(([x, y], id) => ({ x, y, id })) });
    // fingers: each a way of [x, y] from and to; rest: how long they lie still first
    const move = async (ways, { rest = 0, steps = 8 } = {}) => {
      await touch('touchStart', ...ways.map(([from]) => from));
      await p.waitForTimeout(rest);
      for (let i = 1; i <= steps; i++) {
        await touch('touchMove', ...ways.map(([a, b]) => [a[0] + ((b[0] - a[0]) * i) / steps, a[1] + ((b[1] - a[1]) * i) / steps]));
        await p.waitForTimeout(20);
      }
      await p.waitForTimeout(120);
      await touch('touchEnd');
      await p.waitForTimeout(700);
    };
    const now = () => p.evaluate(() => ({ figure: editor.pack(editor.state), size: editor.model.measure(editor.state), yaw: editor.camera.yaw, far: editor.camera.distance, middle: [...editor.camera.target], idle: !editor.action }));
    const at = (joint, dx = 0, dy = 0) => p.evaluate(([joint, dx, dy]) => { const q = editor.model.skeleton(editor.state).places[editor.model.meta.joint_names.indexOf(joint)]; return editor.toScreen([q[0] + dx, q[1] + dy, q[2]]); }, [joint, dx, dy]);
    const tap = (text) => p.locator('#deck button:visible, #menu button:visible, #near', { hasText: new RegExp(`^${text}$`) }).first().tap();
    const shot = async (name) => pictures && p.screenshot({ path: path.join(pictures, `${device}_${name}.png`) });
    await shot('open');

    const ui = await p.evaluate(() => {
      const box = (q) => q.getBoundingClientRect(), deck = box(document.querySelector('#deck'));
      const small = [...document.querySelectorAll('#deck button:not(#grip), #bar button, #bar a, #near')].filter((q) => q.offsetParent && box(q).height < 43.5).map((q) => q.textContent);
      const sticks = [...document.querySelectorAll('#deck, #bar, #near')].filter((q) => box(q).right > innerWidth + 1 || box(q).bottom > innerHeight + 1 || box(q).left < -1).map((q) => q.id);
      const hands = ['left_hand', 'right_hand', 'head', 'left_foot'].map((j) => editor.toScreen(editor.model.skeleton(editor.state).places[editor.model.meta.joint_names.indexOf(j)]));
      const hidden = hands.filter(([x, y]) => x < 14 || x > innerWidth - 14 || y < 40 || (x > deck.left && y > deck.top));
      return { kind: document.documentElement.dataset.ui, small, sticks, hidden: hidden.length };
    });
    say(ui.kind === (device === 'iPhone' ? 'phone' : 'tablet'), `${device}: it gets its own layout (${ui.kind})`);
    say(!ui.small.length && !ui.sticks.length, `${device}: every button is at least 44 high, and nothing sticks out ${[...ui.small, ...ui.sticks].join(', ')}`);
    say(!ui.hidden, `${device}: head, hands and feet stand beside the panel`);

    // ---- one finger, two fingers ----
    let before = await now();
    await move([[await at('hips', 0, 0.05), (await at('hips', 0, 0.05)).map((v, i) => v + (i ? 0 : 90))]]);
    let after = await now();
    say(Math.abs(after.yaw - before.yaw) > 0.3 && after.figure === before.figure, `${device}: a finger on the suit turns the figure and moves nothing`);
    await p.evaluate(() => { editor.camera.yaw = 0; editor.ask('view'); });
    await p.waitForTimeout(200);
    before = await now();
    const leg = await at('left_knee', 0, -0.15);
    await move([[leg, [leg[0] + 80, leg[1]]]]);
    after = await now();
    say(Math.abs(after.yaw - before.yaw) > 0.3 && after.figure === before.figure, `${device}: a swipe over the skin turns the figure as well`);
    before = after;
    const [cx, cy] = await at('spine_1');
    await move([[[cx - 40, cy], [cx - 95, cy]], [[cx + 40, cy], [cx + 95, cy]]]);
    after = await now();
    say(after.far < 0.6 * before.far && after.figure === before.figure && after.idle, `${device}: two fingers that spread bring the figure closer (${before.far.toFixed(1)} to ${after.far.toFixed(1)} m)`);
    before = after;
    await move([[[cx - 40, cy], [cx - 40, cy + 60]], [[cx + 40, cy], [cx + 40, cy + 60]]]);
    after = await now();
    say(after.middle[1] > before.middle[1] + 0.03 && Math.abs(after.far / before.far - 1) < 0.02, `${device}: two fingers side by side move the picture`);
    await tap('Face'); await p.waitForTimeout(700);
    await shot('face');
    await tap('Whole body'); await p.waitForTimeout(700);

    // ---- hold, then pull ----
    await p.evaluate(() => { editor.camera.yaw = 0; editor.ask('view'); });
    await p.waitForTimeout(300);
    before = await now();
    const calf = await at('left_knee', 0, -0.15);
    await move([[calf, [calf[0] + 30, calf[1]]]], { rest: 700 });
    after = await now();
    say(after.figure !== before.figure && after.yaw === before.yaw, `${device}: a finger that rests first pulls the skin`);
    await p.locator('#bar [aria-label=Undo]').tap(); await p.waitForTimeout(700);
    say((await now()).figure === before.figure, `${device}: Undo takes it back`);

    // ---- the controls ----
    if (device === 'iPhone') {
      await tap('Waist');
      const tape = await p.locator('#tape').boundingBox(), y = tape.y + 25, x = tape.x + tape.width / 2;
      before = await now();
      await move([[[x, y], [x - 90, y]]], { steps: 12 });
      await p.waitForTimeout(700);
      after = await now();
      const reads = +(await p.locator('#reading input').inputValue());
      say(after.size.waist > before.size.waist + 3 && Math.abs(reads - after.size.waist) < 0.06, `iPhone: the tape pulled to the left makes the waist wider (${before.size.waist.toFixed(1)} to ${after.size.waist.toFixed(1)} cm), and shows it`);
      await p.locator('#bar [aria-label=Undo]').tap(); await p.waitForTimeout(700);
      say((await now()).figure === before.figure, 'iPhone: one Undo for one pull of the tape');
      await p.locator('#reading input').fill('62'); await p.keyboard.press('Enter'); await p.waitForTimeout(500);
      say(Math.abs((await now()).size.waist - 62) < 0.1, `iPhone: 62 typed gives ${(await now()).size.waist.toFixed(1)} cm`);
      await p.locator('#bar [aria-label=Undo]').tap(); await p.waitForTimeout(500);
      const open = await p.locator('#deck').boundingBox();
      await p.locator('#grip').tap(); await p.waitForTimeout(500);
      const shut = await p.locator('#deck').boundingBox();
      say(shut.height < 0.4 * open.height, `iPhone: the panel folds away (${Math.round(open.height)} to ${Math.round(shut.height)})`);
      await tap('Look'); await p.waitForTimeout(300);
      await tap('Eyes'); await tap('Green'); await p.waitForTimeout(400);
      say(await p.evaluate(() => editor.state.eyes === '#54754f'), 'iPhone: green eyes with one tap');
      await shot('eyes');
    } else {
      await tap('Trunk'); await p.waitForTimeout(300);
      const bar = p.locator('#deck section:not([hidden]) .row', { hasText: 'Waist' }).locator('[type=range]'), box = await bar.boundingBox();
      before = await now();
      const from = [box.x + 14 + (box.width - 28) * await bar.evaluate((q) => (q.value - q.min) / (q.max - q.min)), box.y + box.height / 2];
      await move([[from, [from[0] + 30, from[1]]]]);
      after = await now();
      say(after.size.waist > before.size.waist + 0.5, `iPad: the slider makes the waist wider (${before.size.waist.toFixed(1)} to ${after.size.waist.toFixed(1)} cm)`);
      await shot('trunk');
    }
    await tap('Pose'); await p.waitForTimeout(400);
    before = await now();
    const hand = await at('left_hand', 0.05);
    await move([[hand, [hand[0] - 30, hand[1] + 90]]], { rest: 300 });
    after = await now();
    say(after.figure !== before.figure, `${device}: a hand follows the finger`);
    await shot('pose');
    await tap('Softness'); await p.waitForTimeout(300);
    await tap('Hop'); await p.waitForTimeout(1500);

    // ---- the other way round ----
    await tap('Shape');
    await p.setViewportSize({ width: height, height: width });
    await p.waitForTimeout(1200);
    const turned = await p.evaluate(() => { const b = document.querySelector('#deck').getBoundingClientRect(); return { side: document.documentElement.dataset.side, fits: b.right <= innerWidth + 1 && b.bottom <= innerHeight + 1 && b.top >= 0 && document.documentElement.scrollWidth <= innerWidth }; });
    say(turned.fits && turned.side === (device === 'iPhone' ? 'right' : 'bottom'), `${device}: turned round, the panel stands at the ${turned.side}`);
    await shot('turned');
    const menu = p.locator('#bar [aria-label=More]');
    await menu.tap();
    say(await p.locator('#menu button:visible').count() === 4, `${device}: open, save, export and reset in the menu`);
    await shot('menu');
    say(!wrong.length, `${device}: no errors ${wrong.slice(0, 3).join(' | ')}`);
    await context.close();
  }
} finally {
  await browser.close();
  server.close();
}
console.log(bad ? `${bad} checks failed` : 'all checks passed');
process.exit(bad ? 1 : 0);
