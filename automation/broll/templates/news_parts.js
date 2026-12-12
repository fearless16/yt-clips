// Drawing helpers shared by news.html (landscape card) and page.html (full-screen page).
// Own code only; everything is a pure function of its seed, so a render is repeatable.
const rng = seed => () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = t + Math.imul(t ^ (t >>> 7), 61 | t) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
// Filler copy: plain statements about the game. No names, teams, scores or claims.
const COPY = ('The morning began with a little grass on the pitch and a light wind across the ground. The new ball moved early, ' +
  'and the slips stood one step closer than usual. Patience was the first skill of the day. The older ball grew soft and ' +
  'the spinners came on from both ends. Fielders walked in with the bowler and the crowd clapped in time. A straight bat, a ' +
  'still head and quick feet remain the oldest advice in the game. Groundstaff watched the clouds and kept the covers near. ' +
  'In the nets the bowlers worked on length, again and again, until the light began to fade. ').repeat(9);
const torn = (w, h, amp, s) => { const r = rng(s), pts = []; let slow = 0;
  const side = (n, at) => { for (let i = 0; i < n; i++) { slow = Math.max(-amp, Math.min(amp, slow + (r() - .5) * amp)); pts.push(at(i / n, amp + slow * .6 + r() * amp * .4)); } };
  side(Math.round(w / 13), (t, d) => [amp + t * (w - 2 * amp), d]); side(Math.round(h / 13), (t, d) => [w - d, amp + t * (h - 2 * amp)]);
  side(Math.round(w / 13), (t, d) => [w - amp - t * (w - 2 * amp), h - d]); side(Math.round(h / 13), (t, d) => [d, h - amp - t * (h - 2 * amp)]);
  return `polygon(${pts.map(p => p[0].toFixed(1) + 'px ' + p[1].toFixed(1) + 'px').join(',')})`; };
const grain = s => `<svg class="grain"><filter id="g${s}" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency=".011 .019" numOctaves="5" seed="${s % 997}"/><feColorMatrix values="0 0 0 0 .42  0 0 0 0 .28  0 0 0 0 .11  .9 .5 0 0 -.42"/></filter><rect width="100%" height="100%" filter="url(#g${s})"/></svg>`;
const copy = (w, h, cols, from) => `<div class="cols" style="width:${w}px;height:${h}px;column-count:${cols};column-fill:auto">${COPY.slice(from)}</div>`;

// ── Drawn parts ─────────────────────────────────────────────────────────────
const bust = (cx, top, s, id, cap = true) => `<g transform="translate(${cx} ${top}) scale(${s})">` +
  `<path d="M-150 900V330C-150 218-112 196-42 178L-38 138C-62 116-70 84-68 50C-64-8-34-34 0-34S64-8 68 50C70 84 62 116 38 138L42 178C112 196 150 218 150 330V900Z" fill="url(#${id})" stroke="#f2c98a" stroke-opacity=".75" stroke-width="3"/>` +
  (cap ? `<path d="M-72 26C-70-30-38-58 2-58S70-34 72 10L118 22C124 25 122 33 115 34L-70 34Z" fill="#050505" stroke="#f2c98a" stroke-opacity=".75" stroke-width="3"/>` : '') + '</g>';
const dark = id => `<linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b0a0a"/><stop offset="1" stop-color="#1b1512"/></linearGradient>`;
const disc = (cx, cy, r, inner) => `<circle cx="${cx}" cy="${cy}" r="${r + 9}" fill="#f6efdf"/><circle cx="${cx}" cy="${cy}" r="${r}" fill="#c1150f"/>${inner}`;
const glyph = (text, cx, cy, size, fill = '#fff') => `<text x="${cx}" y="${cy}" font-family="Anton" font-size="${size}" text-anchor="middle" dominant-baseline="central" fill="${fill}">${text}</text>`;
const tick = (cx, cy) => `<circle cx="${cx}" cy="${cy}" r="40" fill="#f6efdf"/><circle cx="${cx}" cy="${cy}" r="33" fill="#1d8a35"/><path d="M${cx - 16} ${cy + 1}L${cx - 4} ${cy + 14}L${cx + 18} ${cy - 13}" fill="none" stroke="#fff" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>`;
const arrow = (x1, x2, y, fill) => { const d = Math.sign(x2 - x1); return `<path d="M${x1} ${y - 17}H${x2 - d * 46}V${y - 46}L${x2} ${y}L${x2 - d * 46} ${y + 46}V${y + 17}H${x1}Z" fill="${fill}" stroke="#f6efdf" stroke-width="7" stroke-linejoin="round"/>`; };
const ART = {   // each draws inside the photo box (w x h)
  none: () => '',
  question: (w, h) => disc(w - 130, 130, 84, glyph('?', w - 130, 130, 130)),
  quote: (w, h) => disc(w - 130, 130, 84, glyph('\u201C', w - 130, 168, 210)),
  star: (w, h) => disc(w - 130, h - 130, 84, glyph('★', w - 130, h - 136, 120)),
  squad: (w, h) => dark('d') + bust(w * .2, h * .34, 1.0, 'd') + bust(w * .8, h * .34, 1.0, 'd') + bust(w * .5, h * .22, 1.42, 'd') +
    tick(w * .2, h - 70) + tick(w * .5, h - 70) + tick(w * .8, h - 70),
  injury: (w, h) => dark('d') + bust(w * .42, h * .2, 1.75, 'd') + disc(w - 150, h - 150, 98, `<path d="M${w - 150} ${h - 212}V${h - 88}M${w - 212} ${h - 150}H${w - 88}" stroke="#fff" stroke-width="40"/>`),
  trade: (w, h) => dark('d') + bust(w * .23, h * .3, 1.25, 'd') + bust(w * .77, h * .3, 1.25, 'd', false) +
    arrow(w * .34, w * .66, h * .34, '#1d8a35') + arrow(w * .66, w * .34, h * .54, '#c1150f'),
  versus: (w, h) => `<path d="M${w * .56} 0L${w * .44} ${h}" stroke="#f6efdf" stroke-width="16"/>` + disc(w / 2, h / 2, 112, glyph('VS', w / 2, h / 2, 130)),
  // Blank days on purpose: a number here would be an invented date.
  calendar: (w, h) => { const cw = w * .62, ch = h * .66, x = w * .19, y = h * .19, c = cw / 7, r = (ch - 96) / 5; let s =
    `<g transform="rotate(-4 ${w / 2} ${h / 2})"><rect x="${x}" y="${y}" width="${cw}" height="${ch}" rx="12" fill="#f7f1e3" stroke="#2a2119" stroke-width="4"/><path d="M${x} ${y + 84}V${y + 12}q0-12 12-12H${x + cw - 12}q12 0 12 12V${y + 84}Z" fill="#b5130e"/>` + glyph('MATCH DAY', x + cw / 2, y + 45, 52);
    for (let i = 0; i < 35; i++) s += `<rect x="${x + (i % 7) * c + 7}" y="${y + 92 + Math.floor(i / 7) * r + 5}" width="${c - 14}" height="${r - 10}" rx="5" fill="#d9ccb0"/>`;
    const cx = x + 4.5 * c, cy = y + 92 + 2.5 * r; return s + `<path d="M${cx - c * .8} ${cy}c0-${r} ${c * 1.7}-${r * 1.05} ${c * 1.66} ${r * .05}s-${c * 1.75} ${r * .95}-${c * 1.55}-${r * .28}" fill="none" stroke="#d4120f" stroke-width="11" stroke-linecap="round"/></g>`; },
};
