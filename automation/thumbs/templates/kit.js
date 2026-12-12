/* Drawing kit shared by the cover templates: seeded shapes, torn paper, brush strokes, halftone, title fitting.
   Own code only. Everything is a pure function of COVER (no Math.random, no clock), so a render is repeatable.
   A template defines draw(K, C) -> the title object from K.title (or null when the text does not fit). */
const K = (() => {
  const W = 1080, H = 1920, rad = Math.PI / 180;
  const n = v => Math.round(v * 10) / 10;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const rng = seed => () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const range = (count, fn) => Array.from({length: count}, (_, i) => fn(i));
  const path = (pts, attrs) => `<path d="M${pts.map(p => n(p[0]) + ' ' + n(p[1])).join('L')}Z" ${attrs}/>`;
  const set = (id, svg) => { document.getElementById(id).innerHTML = svg; };

  // ── shapes ──────────────────────────────────────────────────────────────
  const edge = (x1, y1, x2, y2, amp, r) => {                     // ragged line: slow wave plus fine teeth
    const len = Math.hypot(x2 - x1, y2 - y1), count = Math.max(2, Math.round(len / 13));
    let slow = 0;
    return range(count + 1, i => { slow = clamp(slow + (r() - .5) * amp * .9, -amp, amp);
      const t = i / count, off = slow + (r() - .5) * amp * .8;
      return [x1 + (x2 - x1) * t - (y2 - y1) / len * off, y1 + (y2 - y1) * t + (x2 - x1) / len * off]; }); };
  const torn = (x, y, w, h, amp, seed) => { const r = rng(seed);
    return [...edge(x, y, x + w, y, amp, r), ...edge(x + w, y, x + w, y + h, amp * .7, r),
            ...edge(x + w, y + h, x, y + h, amp, r), ...edge(x, y + h, x, y, amp * .7, r)]; };
  const paper = (x, y, w, h, fill, seed, {amp = 9, rim = '#fff', extra = ''} = {}) =>      // white fibre rim + sheet
    path(torn(x - 9, y - 9, w + 18, h + 18, amp * 1.25, seed + 1), `fill="${rim}" filter="url(#lift)"`)
    + path(torn(x, y, w, h, amp, seed), `fill="${fill}" ${extra}`);
  const brush = (x, y, w, h, fill, seed) => {                    // dry brush: many bristles with ragged ends
    const r = rng(seed), rows = 18, bh = h / rows;
    return `<g fill="${fill}">` + range(rows, i => { const mid = 1 - Math.abs(i / (rows - 1) - .5) * 1.5;
      const a = x - r() * 46 * mid + r() * 26, b = x + w + r() * 60 * mid - r() * 34, yy = y + i * bh;
      const j = () => (r() - .5) * 5;
      return path([[a, yy + j()], [(a + b) / 2, yy + j()], [b, yy + j()], [b - r() * 30, yy + bh * 1.5], [(a + b) / 2, yy + bh * 1.45 + j()],
                   [a + r() * 24, yy + bh * 1.5]], ''); }).join('') + '</g>'; };
  const swoosh = (x, y, w, thick, fill) =>                       // underline: one tapered stroke and a thin echo
    `<path fill="${fill}" d="M${n(x)} ${n(y + thick)}C${n(x + w * .3)} ${n(y - thick * .4)} ${n(x + w * .7)} ${n(y - thick * .5)} ${n(x + w)} ${n(y - thick * .2)}`
    + `C${n(x + w * .7)} ${n(y + thick * .4)} ${n(x + w * .3)} ${n(y + thick * .7)} ${n(x)} ${n(y + thick)}Z"/>`
    + `<path fill="${fill}" d="M${n(x + w * .24)} ${n(y + thick * 1.6)}C${n(x + w * .45)} ${n(y + thick * .9)} ${n(x + w * .7)} ${n(y + thick * .7)} ${n(x + w * .9)} ${n(y + thick * .7)}`
    + `C${n(x + w * .7)} ${n(y + thick * 1.1)} ${n(x + w * .45)} ${n(y + thick * 1.4)} ${n(x + w * .24)} ${n(y + thick * 1.6)}Z"/>`;
  const burst = (cx, cy, rx, ry, spikes, depth, seed) => { const r = rng(seed);
    return range(spikes * 2, i => { const a = Math.PI * i / spikes + (r() - .5) * .07;
      const k = i % 2 ? 1 - depth * (.75 + r() * .5) : 1 + (r() - .5) * .14;
      return [cx + Math.cos(a) * rx * k, cy + Math.sin(a) * ry * k]; }); };
  const puff = (x, y, s, seed) => { const r = rng(seed);          // small comic cloud
    const c = range(6, i => [x + (i - 2.5) * s * .42, y + (r() - .5) * s * .3, s * (.34 + r() * .16 + (i > 0 && i < 5 ? .12 : 0))]);
    const all = grow => c.map(q => `<circle cx="${n(q[0])}" cy="${n(q[1])}" r="${n(q[2] + grow)}"/>`).join('');
    return `<g fill="#111">${all(7)}</g><g fill="#fff">${all(0)}</g>`; };
  const halftone = (fill, size) => {                             // size(x, y) -> dot radius
    const step = 34, out = [];
    for (let j = 0; j * step * .5 < H + step; j++) for (let i = 0; i * step < W + step; i++) {
      const x = i * step + (j % 2) * step / 2, y = j * step / 2, r = size(x, y);
      if (r > .8) out.push(`<circle cx="${x}" cy="${y}" r="${n(r)}"/>`); }
    return `<g fill="${fill}">${out.join('')}</g>`; };
  const sheet = (x, y, w, h, angle, head, seed, tone = '#e9e6dd') => {       // newsprint: invented headline, grey bars
    const r = rng(seed), ink = '#3b3a38', fs = Math.min(150, w * .92 / width(head)), cols = Math.max(2, Math.round(w / 210));
    const cw = (w * .92 - (cols - 1) * 18) / cols, top = y + fs * 1.05 + 46, photo = Math.floor(r() * cols);
    const bars = range(cols, c => { const bx = x + w * .04 + c * (cw + 18), start = c === photo ? top + cw * .9 : top;
      const pic = c === photo ? `<rect x="${n(bx)}" y="${n(top)}" width="${n(cw)}" height="${n(cw * .78)}" fill="#9b9890"/>` : '';
      return pic + range(Math.max(0, Math.floor((y + h - start - 14) / 17)), i => (i % 9 === 8 ? '' :
        `<rect x="${n(bx)}" y="${n(start + i * 17)}" width="${n(cw * (i % 9 === 7 ? .35 + r() * .4 : .94 + r() * .06))}" height="7" fill="#8f8c85"/>`)).join(''); }).join('');
    return `<g transform="rotate(${angle} ${n(x + w / 2)} ${n(y + h / 2)})">`
      + path(torn(x, y, w, h, 5, seed + 7), `fill="${tone}" filter="url(#lift)"`)
      + `<text x="${n(x + w / 2)}" y="${n(y + fs * .98)}" font-family="Anton" font-size="${n(fs)}" text-anchor="middle" fill="${ink}">${head}</text>`
      + `<rect x="${n(x + w * .04)}" y="${n(y + fs * 1.05 + 14)}" width="${n(w * .92)}" height="6" fill="${ink}"/>${bars}</g>`; };

  // ── title ───────────────────────────────────────────────────────────────
  const ctx = document.createElement('canvas').getContext('2d');
  const width = text => { ctx.font = '1000px Anton'; return ctx.measureText(text).width / 1000; };
  const capHeight = () => { ctx.font = '1000px Anton'; return ctx.measureText('H').actualBoundingBoxAscent / 1000; };
  /* Biggest size for one line inside maxw x maxh; letters may be squeezed to 80 % or widened to 118 % of the font. */
  const fit = (text, maxw, maxh) => { const cap = capHeight(), slant = Math.tan(9 * rad), unit = width(text);
    let fs = maxh / cap, room = maxw - maxh * slant;
    let sx = clamp(room / (unit * fs), .8, 1.18);
    if (unit * fs * sx > room + .5) { fs *= room / (unit * fs * sx); }
    return fs < COVER.min_font ? null : {text, fs, sx, w: unit * fs * sx, h: fs * cap}; };
  /* Stack the lines in [top, bottom] around x = 540, turned by `tilt` degrees. `pad` is the room one line needs above and
     below its letters (strip, box), `share` the height share of line 1. Returns null when a line cannot stay legible. */
  const title = ({top, bottom, maxw = 960, pad = 24, gap = 10, share = .45, tilt = -4, lines = COVER.lines}) => {
    const drop = Math.tan(Math.abs(tilt) * rad) * maxw / 2;
    const free = Math.min(bottom, COVER.safe) - drop - top - gap * (lines.length - 1) - 2 * pad * lines.length;
    const got = lines.map((t, i) => fit(t, maxw, Math.min(340, lines.length === 1 ? free : free * (i ? 1 - share : share))));
    if (free <= 0 || got.some(l => !l)) return null;
    const used = got.reduce((s, l) => s + l.h + 2 * pad, 0) + gap * (got.length - 1);
    let y = top + Math.max(0, (Math.min(bottom, COVER.safe) - drop - top - used) * .5);
    for (const l of got) { l.top = y + pad; l.base = l.top + l.h; l.pad = pad; y += l.h + 2 * pad + gap; }
    const cy = (got[0].top + got[got.length - 1].base) / 2;
    return finish(got, `rotate(${tilt} 540 ${n(cy)})`, tilt, cy); };
  const finish = (lines, turn, tilt, cy) => { const c = Math.cos(tilt * rad), s = Math.sin(tilt * rad), slant = Math.tan(9 * rad);
    const boxes = lines.map(l => { const p = [];
      for (const side of [-1, 1]) for (const [y, dx] of [[l.top, l.h * slant / 2], [l.base, -l.h * slant / 2]]) {
        const X = side * l.w / 2 + dx, Y = y - cy; p.push([540 + X * c - Y * s, cy + X * s + Y * c]); }
      const xs = p.map(q => q[0]), ys = p.map(q => q[1]), x = Math.floor(Math.min(...xs)), y = Math.floor(Math.min(...ys));
      return [x, y, Math.ceil(Math.max(...xs)) - x, Math.ceil(Math.max(...ys)) - y]; });
    const ok = boxes.every(b => b[0] >= 0 && b[0] + b[2] <= W && b[1] >= 0 && b[1] + b[3] <= COVER.safe);
    return ok ? {lines, turn, boxes} : null; };
  const esc = t => t.replace(/&/g, '&amp;').replace(/</g, '&lt;');
  const text = (l, attrs, dx = 0, dy = 0) =>
    `<g transform="translate(${n(540 + dx)} ${n(l.base + dy)}) skewX(-9) scale(${l.sx.toFixed(4)} 1)">`
    + `<text font-family="Anton" font-size="${n(l.fs)}" text-anchor="middle" x="${n(-l.h * Math.tan(9 * rad) / 2 / l.sx)}" ${attrs}>${esc(l.text)}</text></g>`;
  const outlined = (l, fill, stroke, width, depth = 0) =>        // solid outline, optional hard shadow to the lower right
    range(depth ? Math.ceil(depth / 3) : 0, i => text(l, `fill="${stroke}" stroke="${stroke}" stroke-width="${width}" stroke-linejoin="round"`, (i + 1) * 2, (i + 1) * 3)).join('')
    + text(l, `fill="${stroke}" stroke="${stroke}" stroke-width="${width}" stroke-linejoin="round"`) + text(l, `fill="${fill}"`);

  // ── filters ─────────────────────────────────────────────────────────────
  const rim = (id, colour, size, power) =>                       // coloured light on the host's own outline
    `<filter id="${id}" x="0" y="0" width="1" height="1" color-interpolation-filters="sRGB"><feComponentTransfer in="SourceAlpha" result="o"><feFuncA type="table" tableValues="1 0"/></feComponentTransfer>`
    + `<feGaussianBlur in="o" stdDeviation="${size}" result="b"/><feFlood flood-color="${colour}"/><feComposite in2="b" operator="in"/><feComponentTransfer><feFuncA type="linear" slope="${power}"/></feComponentTransfer>`
    + `<feComposite in2="SourceAlpha" operator="in" result="l"/><feBlend in="l" in2="SourceGraphic" mode="screen"/></filter>`;
  const defs = `<filter id="lift" x="-10%" y="-20%" width="120%" height="140%"><feDropShadow dx="0" dy="7" stdDeviation="9" flood-color="#000" flood-opacity=".5"/></filter>`
    + `<filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="14"/></filter>`;
  const run = draw => { const t = draw(K, COVER);
    return t && {font_size: Math.round(Math.min(...t.lines.map(l => l.fs))), line_sizes: t.lines.map(l => Math.round(l.fs)),
                 lines: t.lines.length, boxes: t.boxes}; };
  return {W, H, n, rng, range, path, set, torn, paper, brush, swoosh, burst, puff, halftone, sheet, fit, title, finish,
          text, outlined, rim, defs, run};
})();
