// The "Body" panel: sizes in cm, and one slider per body part.
// A typed number stays within its slider.

const make = (tag, set = {}, ...inside) => { const e = Object.assign(document.createElement(tag), set); e.append(...inside); return e; };

export class Panel {
  // on.slide(index, value) while a slider moves, on.done() when it is let go,
  // on.skin(which, value) for the skin, on.stiffen(value) for the hair, on.stiffened() when that is let go,
  // on.reach(size, cm) for a typed size, on.reset() for all sliders back to 0.
  constructor(place, model, on) {
    this.model = model;
    const { sizes, groups, sliders } = model.meta;
    this.sizes = {}; this.rows = [];
    const tape = make('section', {}, make('h2', { textContent: 'Sizes in cm' }));
    for (const [name, label, slider] of sizes) {
      const box = this.sizes[name] = make('input', { type: 'number', step: .5, id: `size-${name}`, title: `Type a size in cm. Moves the slider "${slider}"` });
      box.onchange = () => { if (Number.isFinite(box.valueAsNumber) && box.valueAsNumber > 0) on.reach(name, box.valueAsNumber); else this.show(this.last); };
      tape.append(make('div', { className: 'row size' }, make('label', { htmlFor: box.id, textContent: label }), box));
    }
    place.append(tape);
    for (const [title, names] of groups) {
      const part = make('section', {}, make('h2', { textContent: title }));
      for (const name of names) {
        const i = sliders.findIndex((s) => s.name === name), { low, high } = sliders[i];
        const bar = make('input', { type: 'range', min: low, max: high, step: .01, id: `slider-${i}` });
        const box = make('input', { type: 'number', step: .1 });
        box.setAttribute('aria-label', `${name}, as a number`);
        bar.oninput = () => on.slide(i, bar.valueAsNumber);
        bar.onchange = on.done;
        bar.ondblclick = () => { on.slide(i, 0); on.done(); };
        box.onchange = () => { if (Number.isFinite(box.valueAsNumber)) { on.slide(i, Math.min(high, Math.max(low, box.valueAsNumber))); on.done(); } else this.show(this.last); };
        this.rows[i] = { bar, box };
        part.append(make('div', { className: 'row' }, make('label', { htmlFor: bar.id, textContent: name }), bar, box));
      }
      place.append(part);
    }
    this.skin = [];
    if (model.meta.skin) {
      const part = make('section', {}, make('h2', { textContent: 'Skin' }));
      [['Tan', -1, 2, 'Browner to the right, paler to the left'], ['Redness', -1, 1, 'How much blood shows through'], ['Shine', 0, 2, 'From powdered to oily'], ['Pores', 0, 2, 'How clearly pores and fine lines show']].forEach(([name, low, high, title], i) => {
        const bar = make('input', { type: 'range', min: low, max: high, step: .01, id: `skin-${name.toLowerCase()}`, title }), box = make('input', { type: 'number', step: .1 });
        box.setAttribute('aria-label', `${name}, as a number`);
        bar.oninput = () => on.skin(i, bar.valueAsNumber);
        bar.onchange = on.done;
        bar.ondblclick = () => { on.skin(i, i < 2 ? 0 : 1); on.done(); };
        box.onchange = () => { if (Number.isFinite(box.valueAsNumber)) { on.skin(i, box.valueAsNumber); on.done(); } else this.show(this.last); };
        this.skin.push({ bar, box, low, high });
        part.append(make('div', { className: 'row' }, make('label', { htmlFor: bar.id, textContent: name }), bar, box));
      });
      this.eyes = make('input', { type: 'color', id: 'skin-eyes', title: 'The colour of the eyes' });
      this.eyes.oninput = () => on.skin(4, this.eyes.value);
      this.eyes.onchange = on.done;
      part.append(make('div', { className: 'row' }, make('label', { htmlFor: 'skin-eyes', textContent: 'Eyes' }), this.eyes));
      place.append(part);
    }
    if (model.meta.hair) {
      const bar = make('input', { type: 'range', min: 0, max: 1, step: .01, id: 'hair-stiffness', title: 'How firmly hair keeps its style when Alex moves' }), box = make('input', { type: 'number', step: .05 });
      box.setAttribute('aria-label', 'Hair stiffness, as a number');
      bar.oninput = () => on.stiffen(bar.valueAsNumber);
      bar.onchange = on.stiffened;
      box.onchange = () => { if (box.valueAsNumber >= 0) { on.stiffen(box.valueAsNumber); on.stiffened(); } else this.show(this.last); };
      this.hair = { bar, box };
      place.append(make('section', {}, make('h2', { textContent: 'Hair' }), make('div', { className: 'row' }, make('label', { htmlFor: bar.id, textContent: 'Stiffness' }), bar, box)));
    }
    this.zero = make('button', { textContent: 'Reset sliders', title: 'Every slider back to 0. Your sculpting stays' });
    this.zero.onclick = on.reset;
    place.append(this.zero);
    for (const box of place.querySelectorAll('[type=number]')) box.addEventListener('keydown', (e) => { if (e.key === 'Enter') box.blur(); });
  }

  show(state) {
    this.last = state;
    const write = (box, text) => { if (document.activeElement !== box) box.value = text; };
    this.rows.forEach(({ bar, box }, i) => {
      const value = state.identity[i], { low, high } = this.model.meta.sliders[i];
      bar.min = Math.min(low, value); bar.max = Math.max(high, value);
      bar.value = value;
      write(box, value.toFixed(2));
    });
    if (this.eyes) this.eyes.value = state.eyes;
    this.skin.forEach(({ bar, box, low, high }, i) => { const v = state.skin[i]; bar.min = Math.min(low, v); bar.max = Math.max(high, v); bar.value = v; write(box, v.toFixed(2)); });
    if (this.hair) { this.hair.bar.max = Math.max(1, state.hair); this.hair.bar.value = state.hair; write(this.hair.box, state.hair.toFixed(2)); }
    const now = this.model.measure(state);
    for (const [name, box] of Object.entries(this.sizes)) write(box, now[name].toFixed(1));
    this.zero.disabled = !state.identity.some((v) => v);
  }
}
