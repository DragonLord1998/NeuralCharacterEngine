// The layouts for iPhone and iPad.
//
// iPhone: one tape measure under the thumb, for one part at a time, and the figure above it.
// iPad: all sliders of a region at once, beside the figure, or below it when the iPad stands upright.
//
// Nothing here knows how a figure is made: every control moves the sliders of panel.js and index.html, which do the work on all devices.

const asked = new URLSearchParams(location.search).get('ui');  // ?ui=touch or ?ui=desk, to try a layout elsewhere
export const isTouch = asked ? asked === 'touch' : matchMedia('(pointer: coarse)').matches;

const $ = (selector) => document.querySelector(selector);
const make = (tag, set = {}, ...inside) => { const e = Object.assign(document.createElement(tag), set); e.append(...inside); return e; };
const icon = (paths) => `<svg viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
const ICONS = {
  back: icon('<path d="M14.5 5 8 12l6.5 7"/>'),
  undo: icon('<path d="M8.5 5 4 9.5 8.5 14M4.5 9.5H14a5.5 5.5 0 0 1 0 11h-3"/>'),
  redo: icon('<path d="M15.5 5 20 9.5 15.5 14M19.5 9.500H10a5.5 5.5 0 0 0 0 11h3"/>'),
  more: icon('<circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="19" cy="12" r="1.6"/>'),
};
const TABS = [['shape', 'Shape'], ['look', 'Look'], ['pose', 'Pose'], ['softness', 'Softness']];
const ABOUT = {
  shape: 'To shape by hand, hold a finger on the skin for a moment, then pull.',
  look: '',
  pose: 'Pull a hand, a foot, the head or the hips. Feet stay planted unless you pull them.',
  softness: 'Paint with one finger where the body is soft. Soft parts hang, lag behind and wobble.',
};
const EYES = [['Brown', '#5a3a22'], ['Hazel', '#7d6236'], ['Green', '#54754f'], ['Blue', '#4a7ba6'], ['Grey', '#7f8c94']];
const FACE = ['Face', 'Expression'];

// A tape that slides under a fixed mark. `of` is what it measures: { name, low, high, zero, unit, digits, value, set, done }
class Tape {
  constructor() {
    this.name = make('span', { className: 'what' });
    this.box = make('input', { type: 'text', inputMode: 'decimal', enterKeyHint: 'done', autocomplete: 'off' });
    this.unit = make('span', { className: 'unit' });
    this.paper = make('canvas');
    this.strip = make('div', { id: 'tape', tabIndex: 0 }, this.paper);
    this.strip.setAttribute('role', 'slider');
    this.head = make('div', { id: 'reading' }, this.name, make('label', {}, this.box, this.unit));
    const strip = this.strip;
    let hold = null, fling = 0;
    const stop = () => { cancelAnimationFrame(fling); fling = 0; };
    const settle = () => { stop(); this.of?.done(); };
    strip.onpointerdown = (e) => {
      if (!this.of) return;
      if (fling) settle();
      strip.setPointerCapture(e.pointerId);
      hold = { id: e.pointerId, x: e.clientX, value: this.of.value(), speed: 0, at: e.timeStamp, far: 0 };
    };
    strip.onpointermove = (e) => {
      if (hold?.id !== e.pointerId) return;
      const dx = e.clientX - hold.x, dt = Math.max(1, e.timeStamp - hold.at);
      if (!dx) return;
      hold.x = e.clientX; hold.at = e.timeStamp; hold.far += Math.abs(dx);
      hold.speed = 0.7 * (-dx / dt) + 0.3 * hold.speed;
      hold.value = this.within(hold.value - dx / this.dense);
      this.put(hold.value);
    };
    strip.onpointerup = strip.onpointercancel = (e) => {
      if (hold?.id !== e.pointerId) return;
      const h = hold; hold = null;
      if (h.far < 6) {  // a tap beside the mark goes there
        const box = strip.getBoundingClientRect(), way = e.clientX - box.left - box.width / 2;
        if (e.type === 'pointerup' && Math.abs(way) > 14) this.put(this.within(h.value + way / this.dense));
        return settle();
      }
      let speed = e.timeStamp - h.at > 60 || matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : h.speed, last = performance.now();
      const run = (now) => {
        const dt = Math.min(40, now - last); last = now;
        speed *= Math.exp(-dt / 160);
        const next = this.within(h.value + speed * dt / this.dense);
        if (Math.abs(speed) < 0.03 || next === h.value) return settle();
        h.value = next; this.put(next);
        fling = requestAnimationFrame(run);
      };
      fling = requestAnimationFrame(run);
    };
    strip.onkeydown = (e) => {
      const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
      if (!d || !this.of) return;
      e.preventDefault(); this.put(this.within(this.of.value() + d * this.step)); this.of.done();
    };
    this.box.onfocus = () => this.box.select();
    this.box.onkeydown = (e) => { if (e.key === 'Enter') this.box.blur(); };
    this.box.onblur = () => {
      const v = parseFloat(this.box.value.replace(',', '.'));
      if (this.of && Number.isFinite(v) && Math.abs(v - this.of.value()) >= 0.5 * 10 ** -this.of.digits) { this.put(this.within(v)); this.of.done(); }
      this.draw();
    };
    new ResizeObserver(() => this.draw()).observe(strip);
  }
  within(v) { return Math.min(this.of.high, Math.max(this.of.low, v)); }
  // near the usual value it holds on to it
  put(v) { const { zero, low, high } = this.of; this.of.set(zero > low && zero < high && Math.abs(v - zero) * this.dense < 5 ? zero : v); this.draw(); }
  show(of) {
    this.of = of;
    const span = of.high - of.low;
    this.step = [0.05, 0.1, 0.5, 1, 5, 10].find((s) => span / s <= 90) || 10;
    this.draw();
  }
  draw() {
    const { of, paper, strip } = this, w = strip.clientWidth, h = strip.clientHeight;
    if (!of || !w) return;
    const k = Math.min(devicePixelRatio, 3), g = paper.getContext('2d'), v = of.value(), ink = getComputedStyle(strip).color;
    this.dense = 9 / this.step;  // pixels for one of its units
    if (paper.width !== Math.round(w * k) || paper.height !== Math.round(h * k)) { paper.width = Math.round(w * k); paper.height = Math.round(h * k); }
    g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h);
    g.fillStyle = ink; g.textAlign = 'center'; g.font = '520 12px Hanken, system-ui, sans-serif';
    const first = Math.ceil((Math.max(of.low, v - w / 2 / this.dense) - 1e-6) / this.step), last = Math.floor((Math.min(of.high, v + w / 2 / this.dense) + 1e-6) / this.step);
    for (let i = first; i <= last; i++) {
      const x = w / 2 + (i * this.step - v) * this.dense, big = i % 10 === 0, half = i % 5 === 0;
      g.globalAlpha = Math.min(1, 2.6 * (1 - Math.abs(x - w / 2) / (w / 2))) * (big ? 1 : half ? 0.75 : 0.45);
      g.fillRect(x - 0.6, 0, 1.2, big ? 22 : half ? 16 : 10);
      if (big) g.fillText(`${+(i * this.step).toFixed(2)}`, x, 38);
    }
    const x = w / 2 + (of.zero - v) * this.dense;  // where it began
    if (of.zero !== null && x > 6 && x < w - 6 && Math.abs(x - w / 2) > 3) { g.globalAlpha = 1; g.beginPath(); g.arc(x, h - 6, 2.6, 0, 7); g.fill(); }
    this.name.textContent = of.name; this.unit.textContent = of.unit;
    if (document.activeElement !== this.box) this.box.value = v.toFixed(of.digits).replace(/^-(0(\.0+)?)$/, '$1');
    this.box.style.width = `${Math.max(3, this.box.value.length) + 0.4}ch`;
    this.box.setAttribute('aria-label', of.name);
    for (const [key, value] of [['label', of.name], ['valuemin', of.low], ['valuemax', of.high], ['valuenow', +v.toFixed(2)], ['valuetext', `${v.toFixed(of.digits)} ${of.unit}`]]) strip.setAttribute(`aria-${key}`, value);
  }
}

export class Touch {
  constructor(editor) {
    this.editor = editor;
    const { undo, redo, view } = editor;
    this.tab = 'shape'; this.region = 'Sizes'; this.chosen_dial = {}; this.close = false;
    const button = (html, label, does) => { const b = make('button', { innerHTML: html, onclick: does }); b.setAttribute('aria-label', label); return b; };

    // ---- the bar on top ----
    this.undo = button(ICONS.undo, 'Undo', undo); this.redo = button(ICONS.redo, 'Redo', redo);
    this.more = button(ICONS.more, 'More', () => this.menu(this.sheet.hidden));
    this.more.setAttribute('aria-haspopup', 'menu');
    const home = make('a', { href: '../../NeuralStudio/', innerHTML: `${ICONS.back}<span>Start</span>` });
    this.bar = make('header', { id: 'bar' }, home, make('div', {}, this.undo, this.redo, this.more));
    this.sheet = make('div', { id: 'menu', hidden: true });
    this.sheet.setAttribute('role', 'menu');
    for (const [id, text] of [['open', 'Open a figure'], ['save', 'Save the figure'], ['export', 'Export for 3D programs'], ['reset', '']]) {
      const b = $(`#${id}`); if (text) b.textContent = text;
      b.setAttribute('role', 'menuitem'); b.addEventListener('click', () => this.menu(false));
      this.sheet.append(b);
    }
    this.sheet.lastChild.className = 'last';
    $('#usual').textContent = 'Typical body';
    addEventListener('pointerdown', (e) => { if (!this.sheet.hidden && !this.sheet.contains(e.target) && !this.more.contains(e.target)) this.menu(false); }, true);
    addEventListener('keydown', (e) => { if (e.key === 'Escape') this.menu(false); });

    // ---- the panel ----
    this.tape = new Tape();
    this.names = make('div', { id: 'names' }); this.regions = make('div', { id: 'regions' });
    this.eyes = this.colours();
    this.list = $('#body'); this.list.classList.add('rows');
    this.extra = make('div', { id: 'extra' }, $('#about'), $('#soft'), $('#both'));
    this.poseless = make('button', { className: 'wide', textContent: 'Back to the first pose', onclick: () => $('#reset').click() });
    this.extra.append(this.poseless);
    this.tabs = make('nav', { id: 'tabs' });
    for (const [name, text] of TABS) this.tabs.append(make('button', { textContent: text, onclick: () => { if (this.deck.classList.contains('small')) this.fold(false); editor.choose(name); } }));
    this.grip = make('button', { id: 'grip', onclick: () => { if (!this.dragged) this.fold(!this.deck.classList.contains('small')); } });
    this.deck = make('section', { id: 'deck' }, this.grip, this.extra, this.tape.head, this.tape.strip, this.eyes, this.names, this.regions, this.list, this.tabs);
    this.deck.setAttribute('aria-label', 'Controls');
    this.look = make('button', { id: 'near', onclick: () => this.near(!this.close) });
    document.body.append(this.bar, this.sheet, this.look, this.deck);
    for (const id of ['#tools', '#file', '#look']) $(id).hidden = true;
    let from = null;
    this.grip.onpointerdown = (e) => { from = e.clientY; this.dragged = false; this.grip.setPointerCapture(e.pointerId); };
    this.grip.onpointermove = (e) => { if (from === null || Math.abs(e.clientY - from) < 22) return; this.dragged = true; this.fold(e.clientY > from); from = null; };
    this.grip.onpointerup = () => { from = null; };

    for (const part of this.list.querySelectorAll('section')) part.dataset.region = part.querySelector('h2').textContent.replace(' in cm', '');
    this.wide = this.pullSize();
    this.list.querySelector('[data-region="Whole body"]').after(this.wide);
    $('#soft').addEventListener('change', (e) => { if (e.target.name === 'does') this.fill(); });
    document.addEventListener('gesturestart', (e) => e.preventDefault());  // the page itself is not zoomed
    const place = () => this.arrange();
    addEventListener('resize', place);
    new ResizeObserver(() => this.clear()).observe(this.deck);
    this.arrange(true);
  }

  get phone() { return this.kind === 'phone'; }

  // Which device, and which way it is held.
  arrange(first) {
    const w = innerWidth, h = innerHeight, kind = Math.min(w, h) < 600 ? 'phone' : 'tablet', side = w > h ? 'right' : 'bottom';
    if (this.kind !== kind || this.side !== side) {
      this.kind = kind; this.side = side;
      Object.assign(document.documentElement.dataset, { ui: kind, side });
      if (this.set) this.fill();
    }
    this.clear(first);
    if (first) requestAnimationFrame(() => { this.clear(true); this.near(false, true); });
    else { clearTimeout(this.later); this.later = setTimeout(() => this.near(this.close), 250); }
  }
  // The figure gets the room that is left, and glides there.
  clear(now) {
    const deck = this.deck.getBoundingClientRect(), bar = this.bar.getBoundingClientRect(), { room, ask } = this.editor;
    const goal = { left: 0, top: this.side === 'right' ? bar.top + 12 : bar.bottom, right: this.side === 'right' ? Math.max(0, innerWidth - deck.left) : 0, bottom: this.side === 'bottom' ? Math.max(0, innerHeight - deck.top) : 14 };
    document.documentElement.style.setProperty('--below', `${goal.bottom}px`);
    document.documentElement.style.setProperty('--beside', `${goal.right}px`);
    cancelAnimationFrame(this.gliding);
    if (now || matchMedia('(prefers-reduced-motion: reduce)').matches) { Object.assign(room, goal); ask('view'); return; }
    const from = { ...room }, began = performance.now();
    const step = (time) => {
      const t = Math.min(1, Math.max(0, (time - began) / 260)), s = 1 - (1 - t) ** 3;
      for (const key in goal) room[key] = from[key] + (goal[key] - from[key]) * s;
      ask('view');
      if (t < 1) this.gliding = requestAnimationFrame(step);
    };
    this.gliding = requestAnimationFrame(step);
  }
  near(face) {
    this.close = face;
    this.look.textContent = face ? 'Whole body' : 'Face';
    this.editor.view(face ? 'face' : 'body');
  }
  menu(open) { this.sheet.hidden = !open; this.more.setAttribute('aria-expanded', open); }
  fold(small) { this.deck.classList.toggle('small', small); this.grip.setAttribute('aria-label', small ? 'Open the controls' : 'Close the controls'); if (!small) this.tape.draw(); }
  about(name) { return ABOUT[name]; }

  // ---- what the panel shows ----
  chosen(name) {
    this.tab = name; this.set = true;
    [...this.tabs.children].forEach((b, i) => b.setAttribute('aria-pressed', TABS[i][0] === name));
    if (name === 'look') this.region = 'Skin';
    else if (name === 'shape' && ['Skin', 'Hair'].includes(this.region)) this.region = 'Sizes';
    this.fill();
  }
  parts() {
    const all = [...this.list.querySelectorAll('section')].map((q) => q.dataset.region);
    return this.tab === 'look' ? ['Skin', 'Hair'] : all.filter((r) => !['Skin', 'Hair', 'Pull'].includes(r));
  }
  go(region) {
    this.region = region;
    this.fill();
    if (FACE.includes(region) !== this.close && this.tab === 'shape') this.near(FACE.includes(region));
    if (!this.phone) this.list.scrollTop = 0;
  }
  fill() {
    const { phone, tab } = this, shaping = tab === 'shape' || tab === 'look';
    const chip = (text, on, does) => { const b = make('button', { textContent: text, onclick: does }); b.setAttribute('aria-pressed', on); return b; };
    this.regions.replaceChildren(...(shaping && !(phone && tab === 'look') ? this.parts().map((r) => chip(r, r === this.region, () => this.go(r))) : []));
    this.dials = phone ? this.gauges() : [];
    const key = tab === 'shape' ? this.region : tab, found = this.dials.findIndex((d) => d.name === this.chosen_dial[key]), at = Math.max(0, found);
    this.dial = this.dials[at] || null;
    this.names.replaceChildren(...this.dials.map((d) => chip(d.name, d === this.dial, () => { this.chosen_dial[key] = d.name; this.fill(); })));
    this.names.hidden = this.dials.length < 2; this.regions.hidden = !this.regions.childElementCount;
    const eyes = !!this.dial?.eyes;
    this.tape.head.hidden = this.tape.strip.hidden = !this.dial || eyes;
    this.eyes.hidden = !eyes;
    if (this.dial && !eyes) this.tape.show(this.dial);
    // iPad: the rows of one region; the pull below the whole body
    this.list.hidden = phone || !shaping;
    for (const part of this.list.querySelectorAll('section')) part.hidden = part.dataset.region !== this.region && !(part.dataset.region === 'Pull' && this.region === 'Sizes');
    this.extra.hidden = phone && shaping;
    $('#about').hidden = phone ? tab !== 'pose' : !ABOUT[tab];
    $('#both').hidden = tab === 'look' || (phone && tab !== 'pose');
    this.poseless.hidden = tab !== 'pose';
    for (const row of [this.names, this.regions]) row.querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'nearest', inline: 'center' });
    this.draw();
  }
  // Everything the tape can measure in this tab.
  gauges() {
    const { editor, tab, region } = this, { model, panel } = editor;
    // one of the page's own sliders, moved as a hand would
    const bar = (name, input, digits, unit, zero, by = 1) => ({
      name, digits, unit, zero, low: input.min / by, high: input.max / by, value: () => input.value / by,
      set: (v) => { input.value = v * by; input.dispatchEvent(new Event('input', { bubbles: true })); },
      done: () => input.dispatchEvent(new Event('change', { bubbles: true })),
    });
    if (tab === 'softness') return [
      ...(brushing() ? [bar('Brush strength', $('#strength'), 0, '%', null)] : []),
      bar('All soft parts', $('#give'), 0, '%', 100), bar('Bust', $('#bust'), 0, '%', 100), bar('Weight', $('#weight'), 0, '%', 100), this.ring(),
    ];
    if (tab === 'look') return [...['Tan', 'Redness', 'Shine', 'Pores'].map((name, i) => bar(name, panel.skin[i].bar, 2, '', i < 2 ? 0 : 1)), { name: 'Eyes', eyes: true }, ...(panel.hair ? [bar('Hair stiffness', panel.hair.bar, 2, '', null)] : [])];
    if (tab !== 'shape') return [];
    if (region === 'Sizes') return [...model.meta.sizes.map(([key, name, slider]) => {
      const i = model.meta.sliders.findIndex((s) => s.name === slider), { low, high } = model.meta.sliders[i], at = (v) => { const identity = Float64Array.from(editor.state.identity); identity[i] = v; return model.measure({ ...editor.state, identity })[key]; };
      const ends = [at(low), at(high)], pull = panel.rows[i].bar;
      return {
        name, digits: 1, unit: 'cm', zero: null, low: Math.min(...ends), high: Math.max(...ends), value: () => model.measure(editor.state)[key],
        set: (v) => { const [, x] = model.reach(editor.state, key, slider, v); if (!Number.isFinite(x)) return; pull.value = Math.min(high, Math.max(low, x)); pull.dispatchEvent(new Event('input')); },
        done: () => pull.dispatchEvent(new Event('change')),
      };
    }), this.ring()];
    const names = model.meta.groups.find(([title]) => title === region)?.[1] || [];
    return names.map((name) => bar(name, panel.rows[model.meta.sliders.findIndex((s) => s.name === name)].bar, 2, '', 0));
  }
  // How far a pull or a stroke of the brush spreads. A mouse has its wheel for this.
  ring() { const { editor } = this; return { name: this.tab === 'softness' ? 'Brush size' : 'Pull size', digits: 0, unit: '', zero: null, low: 20, high: 200, value: () => Math.min(200, editor.radius), set: (v) => { editor.radius = v; }, done: () => {} }; }
  pullSize() {
    const bar = make('input', { type: 'range', min: 20, max: 200, step: 1, id: 'pull-size' });
    bar.oninput = () => { this.editor.radius = bar.valueAsNumber; this.draw(); };
    this.ringBar = bar;
    const part = make('section', {}, make('h2', { textContent: 'Shaping by hand' }), make('div', { className: 'row' }, make('label', { htmlFor: 'pull-size', textContent: 'Pull size' }), bar, make('output', { htmlFor: 'pull-size' })));
    part.dataset.region = 'Pull';
    return part;
  }
  colours() {
    const own = $('#skin-eyes'), row = make('div', { id: 'eyes' });
    const pick = (value) => { own.value = value; own.dispatchEvent(new Event('input')); own.dispatchEvent(new Event('change')); this.draw(); };
    this.irises = EYES.map(([name, value]) => { const b = make('button', { onclick: () => pick(value) }, make('i'), name); b.style.setProperty('--iris', value); b.value = value; return b; });
    row.append(...this.irises);
    return row;
  }
  // The figure has changed.
  draw() {
    if (!this.set) return;
    this.undo.disabled = $('#undo').disabled; this.redo.disabled = $('#redo').disabled;
    if (this.dial && !this.dial.eyes) this.tape.draw();
    const eyes = $('#skin-eyes')?.value;
    this.irises.forEach((b) => b.setAttribute('aria-pressed', b.value === eyes));
    this.ringBar.value = this.editor.radius; this.ringBar.closest('.row').querySelector('output').value = Math.round(this.editor.radius);
    if (!this.phone) for (const bar of document.querySelectorAll('#deck [type=range]')) {
      const from = +bar.min, span = bar.max - from, zero = from < 0 ? -from / span : 0, at = (bar.value - from) / span;
      bar.style.setProperty('--a', Math.min(zero, at)); bar.style.setProperty('--b', Math.max(zero, at));
    }
  }
}
const brushing = () => $('#soft [name=does]:checked')?.value === 'paint';
