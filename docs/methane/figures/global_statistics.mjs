// The figures of 'ftm_global_statistics.md': written by geobench's reports/ftm-planet-plumes/draw.py.
const DATA = JSON.parse(`{"sizes":{"planes":{"count":14753,"middle":0.25,"edges":[0.003162,0.004217,0.005623,0.007499,0.01,0.01333,0.01778,0.02371,0.03162,0.04217,0.05623,0.07499,0.1,0.1333,0.1778,0.2371,0.3162,0.4217,0.5623,0.7499,1.0,1.333,1.778,2.371,3.162,4.217,5.623,7.499,10.0,13.34,17.78,23.71,31.62,42.17,56.23,74.99,100.0,133.3,177.8,237.1,316.2,421.7,562.3,749.9,1000.0],"number":[0.0,0.0005423,0.0005423,0.003254,0.006507,0.01573,0.03525,0.0629,0.1383,0.2218,0.3454,0.5406,0.6963,0.86,0.9002,0.9495,0.8107,0.6572,0.5423,0.391,0.2901,0.2039,0.141,0.09381,0.05097,0.03254,0.005965,0.002169,0.001084,0.0005423,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"mass":[0.0,6.284e-06,7.042e-06,6.196e-05,0.00017,0.0005456,0.001596,0.00382,0.01127,0.02388,0.04959,0.1038,0.1771,0.291,0.4054,0.5692,0.6468,0.6969,0.7662,0.7405,0.7244,0.6815,0.63,0.554,0.4052,0.345,0.08136,0.0425,0.02825,0.01989,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"most":0.6494,"top":0.4329,"tails":[{"low":0.2738,"count":6827,"exponent":2.204,"range":[2.187,2.225],"bell":[0.1607,1.255],"bell_ahead":201.8},{"low":0.5477,"count":3339,"exponent":2.486,"range":[2.453,2.519],"bell":[0.2868,1.091],"bell_ahead":81.36},{"low":1.095,"count":1310,"exponent":2.845,"range":[2.78,2.92],"bell":[0.7853,0.8137],"bell_ahead":39.42},{"low":2.191,"count":414,"exponent":3.648,"range":[3.476,3.826],"bell":[1.072,0.7179],"bell_ahead":6.416}]},"tanager":{"count":16497,"middle":0.7471,"edges":[0.003162,0.004217,0.005623,0.007499,0.01,0.01333,0.01778,0.02371,0.03162,0.04217,0.05623,0.07499,0.1,0.1333,0.1778,0.2371,0.3162,0.4217,0.5623,0.7499,1.0,1.333,1.778,2.371,3.162,4.217,5.623,7.499,10.0,13.34,17.78,23.71,31.62,42.17,56.23,74.99,100.0,133.3,177.8,237.1,316.2,421.7,562.3,749.9,1000.0],"number":[0.0,0.0,0.0,0.0,0.0,0.0,0.001455,0.001455,0.00388,0.01358,0.0291,0.06692,0.1251,0.2294,0.3826,0.53,0.7638,0.9156,0.9495,0.9573,0.8656,0.6983,0.5247,0.403,0.2357,0.1435,0.07808,0.04074,0.02134,0.009699,0.006789,0.001455,0.0004849,0.0004849,0.0004849,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"mass":[0.0,0.0,0.0,0.0,0.0,0.0,2.467e-05,3.477e-05,0.0001219,0.0005543,0.001579,0.004842,0.01198,0.02939,0.06549,0.1201,0.2312,0.3683,0.5075,0.6809,0.819,0.884,0.8812,0.8996,0.701,0.5648,0.4174,0.2873,0.2,0.1219,0.1118,0.03032,0.01544,0.01978,0.02466,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"most":2.738,"top":0.388,"tails":[{"low":0.866,"count":7219,"exponent":2.379,"range":[2.358,2.403],"bell":[0.6071,1.055],"bell_ahead":236.2},{"low":1.732,"count":3153,"exponent":2.816,"range":[2.772,2.862],"bell":[0.4299,1.139],"bell_ahead":38.09},{"low":3.464,"count":930,"exponent":3.202,"range":[3.102,3.33],"bell":[0.1431,1.352],"bell_ahead":3.591},{"low":6.928,"count":210,"exponent":3.565,"range":[3.3,3.879],"bell":[0.02363,1.583],"bell_ahead":0.2833}]},"emit":{"count":3608,"middle":1.821,"edges":[0.003162,0.004217,0.005623,0.007499,0.01,0.01333,0.01778,0.02371,0.03162,0.04217,0.05623,0.07499,0.1,0.1333,0.1778,0.2371,0.3162,0.4217,0.5623,0.7499,1.0,1.333,1.778,2.371,3.162,4.217,5.623,7.499,10.0,13.34,17.78,23.71,31.62,42.17,56.23,74.99,100.0,133.3,177.8,237.1,316.2,421.7,562.3,749.9,1000.0],"number":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.002217,0.002217,0.004435,0.04213,0.09091,0.1353,0.3082,0.4834,0.7849,0.9357,1.1,1.186,0.9933,0.847,0.5166,0.2639,0.1419,0.09313,0.02661,0.01774,0.006652,0.01109,0.006652,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"mass":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,7.313e-05,0.0001148,0.0002695,0.003513,0.009721,0.01979,0.05968,0.1238,0.2703,0.4285,0.6679,0.9563,1.061,1.208,0.983,0.662,0.483,0.4132,0.1546,0.1386,0.06812,0.1599,0.1286,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"most":3.652,"top":0.3352,"tails":[{"low":2.054,"count":1582,"exponent":2.691,"range":[2.633,2.745],"bell":[1.053,0.991],"bell_ahead":35.15},{"low":4.107,"count":522,"exponent":3.235,"range":[3.089,3.385],"bell":[1.042e-06,2.681],"bell_ahead":0.1724},{"low":8.214,"count":121,"exponent":3.516,"range":[3.152,3.926],"bell":[0.0,333.1],"bell_ahead":-1.014e-05}]},"tropomi":{"count":2974,"middle":32.0,"edges":[0.003162,0.004217,0.005623,0.007499,0.01,0.01333,0.01778,0.02371,0.03162,0.04217,0.05623,0.07499,0.1,0.1333,0.1778,0.2371,0.3162,0.4217,0.5623,0.7499,1.0,1.333,1.778,2.371,3.162,4.217,5.623,7.499,10.0,13.34,17.78,23.71,31.62,42.17,56.23,74.99,100.0,133.3,177.8,237.1,316.2,421.7,562.3,749.9,1000.0],"number":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.01076,0.02421,0.02959,0.05918,0.2152,0.2286,0.6402,0.6295,1.028,1.036,1.122,0.9227,0.8151,0.6079,0.3497,0.191,0.04842,0.02959,0.00807,0.00538,0.0,0.0],"mass":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.000486,0.00164,0.002673,0.006683,0.03238,0.04386,0.1659,0.219,0.4738,0.6407,0.9311,1.019,1.198,1.179,0.9123,0.6492,0.2155,0.1882,0.06452,0.05583,0.0,0.0],"most":64.94,"top":0.3054,"tails":[{"low":36.52,"count":1318,"exponent":2.656,"range":[2.603,2.712],"bell":[41.17,0.6991],"bell_ahead":77.95},{"low":73.03,"count":472,"exponent":3.52,"range":[3.365,3.677],"bell":[48.46,0.6528],"bell_ahead":11.04}]}},"year":{"total":11.44,"range":[9.556,13.58],"squares":604,"most":0.06139,"half":40,"rarely":0.0,"kinds":{"Coal":2.685,"Gas":2.547,"Landfill/Urban":3.945,"Oil":2.083,"Unclassified":0.1805},"above":{"0":11.44,"10":11.32,"25":9.962,"50":7.005,"100":2.985},"caught":[0.01136,0.0836,0.1937,0.3328,0.4725,0.6107,0.7075,0.6504],"full":{"0":20.76,"10":19.49,"25":15.53,"50":10.29,"100":4.59}},"shares":{"giants":15.53,"small":{"1.6":6.138,"1.8":12.92,"2.0":29.09,"2.2":70.32,"2.4":181.7},"least":0.1,"cut":25,"most":477},"known":{"human":321.0,"spots":169.0}}`);
const COLOURS = `html { --paper: #ffffff; --panel: #E4ECEF; --ink: #0E1E28; --muted: #4E616C; --rule: #C6D3D9; --f1: #eb6834; --f2: #8a5cd0; --f3: #1baa7a; --f4: #2a78d6; }
html.dark { --paper: #1c1917; --panel: #12212A; --ink: #DAE5EA; --muted: #8DA1AB; --rule: #23353F; --f1: #e76624; --f2: #9887ef; --f3: #00a888; --f4: #338ced; }`;
// ---- small tools
const make = (tag, parent, name = "", text = "") => { const e = document.createElement(tag); e.className = name; e.textContent = text; parent.append(e); return e; };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const num = (v, d = 1) => v.toFixed(d).replace(/^-(?=[0.]*$)/, "").replace("-", "−");
const count = (v) => (Math.round(v) || 0).toLocaleString("en-US").replace("-", "−");
const ink = (name) => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function say(node, ...parts) {   // strings, and [value] in bold
  node.replaceChildren();
  for (const p of parts) Array.isArray(p) ? make("b", node, "", p[0]) : node.append(p);
}
function slider(parent, words, low, high, step, value, show) {
  const label = make("label", parent), text = make("span", label), input = make("input", label);
  Object.assign(input, { type: "range", min: low, max: high, step }); input.value = value;
  const put = () => say(text, words + " ", [show(+input.value)]);
  input.setAttribute("aria-label", words); put();
  return { input, get value() { return +input.value; }, set value(v) { input.value = v; put(); }, put };
}
const button = (parent, words, act) => { const b = make("button", parent, "", words); b.type = "button"; b.onclick = act; return b; };
function key(parent, entries) {   // [colour, words, "dot" | "band"]
  const row = make("div", parent, "key");
  for (const [colour, words, kind] of entries) { const s = make("span", row, kind === "dot" ? "dot" : "", words); s.style.setProperty("--k", `var(--${colour})`); if (kind === "band") { s.style.setProperty("--h", "9px"); s.style.setProperty("--o", "0.25"); } }
  return row;
}
// an SVG that is drawn again when its width changes; `draw(W)` returns [height, markup]
function plot(parent, alt, draw) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); parent.append(svg);
  svg.setAttribute("role", "img"); svg.setAttribute("aria-label", alt);
  let width = 0;
  const redraw = () => { const W = svg.clientWidth || svg.parentNode.clientWidth; if (!W) return; width = W; const [H, inside] = draw(W); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = H + "px"; svg.innerHTML = inside; };
  new ResizeObserver(() => { if (svg.clientWidth !== width) redraw(); }).observe(svg);
  return { svg, redraw };
}
const at = (svg, e) => { const b = svg.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
function hover(svg, move, leave) { svg.style.touchAction = "pan-y"; const go = (e) => move(...at(svg, e)); svg.addEventListener("pointermove", go); svg.addEventListener("pointerdown", go); svg.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") leave(); }); }
const path = (xs, ys) => { let s = "M"; for (let i = 0; i < xs.length; i++) s += (i ? "L" : "") + xs[i].toFixed(1) + "," + ys[i].toFixed(1); return s; };
const area = (xs, lo, hi) => path([...xs, ...[...xs].reverse()], [...hi, ...[...lo].reverse()]) + "Z";
const line = (d, colour, w = 2, more = "") => `<path d="${d}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linejoin="round" ${more}/>`;
const fill = (d, colour, o = 0.18) => `<path d="${d}" fill="var(--${colour})" opacity="${o}"/>`;
const dot = (x, y, colour = "ink", r = 3.2) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="var(--${colour})" stroke="var(--paper)" stroke-width="1"/>`;
const text = (x, y, s, anchor = "middle", name = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}" class="${name}">${s}</text>`;

// axes for a height (cm) against a distance (km); returns the two scales and the markup
function frame(W, H, [x0, x1], [y0, y1], o = {}) {
  const L = o.left ?? 36, R = 6, T = o.top ?? 18, B = o.bottom ?? 34;
  const X = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R), Y = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
  let s = "";
  for (const v of o.yticks || [-20, 0, 20]) if (v >= y0 && v <= y1) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(L - 6, Y(v) + 4, num(v, o.digits || 0), "end");
  const span = x1 - x0, step = [50, 100, 200, 250, 500, 1000, 2000, 5000].find((k) => span / k <= Math.max(3, W / 95)) || 5000;
  for (let v = Math.ceil(x0 / step - 1e-9) * step; !o.xticks && v <= x1 + 1e-9; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${H - B}" y2="${H - B + 4}" stroke="var(--muted)"/>` + (X(v) < W - 12 ? text(X(v), H - B + 16, count(v)) : "");
  for (const [v, w] of o.xticks || []) s += text(X(v), H - B + 16, w);
  s += text((L + W) / 2, H - 2, o.x || "distance along the ring, km") + text(0, 11, o.y || "sea level, cm from the mean", "start");
  return { X, Y, s, L, R, T, B, back: (px) => x0 + ((px - L) / (W - L - R)) * (x1 - x0), up: (py) => y1 - ((py - T) / (H - T - B)) * (y1 - y0) };
}


const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
const rules = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const upright = (f, H, x, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--${colour})" stroke-width="1.5" ${more}/>`;
const arrows = (svg, move) => { svg.setAttribute("tabindex", "0"); svg.addEventListener("keydown", (e) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); move(d); } }); };
// ---- what the figures of chapter 8 share: a curve read from its table, axes in powers of ten, and a map of pixels
const lg = Math.log10, pc = (v, d = 1) => `${num(100 * v, d)} %`;
const between = (xs, ys, x) => { if (x <= xs[0]) return ys[0]; let a = 0, b = xs.length - 1; if (x >= xs[b]) return ys[b]; while (b - a > 1) { const m = (a + b) >> 1; xs[m] <= x ? (a = m) : (b = m); } return ys[a] + ((ys[b] - ys[a]) * (x - xs[a])) / (xs[b] - xs[a]); };
const short = (v) => (v >= 1000 ? count(v) : v >= 100 ? num(v, 0) : v >= 1 ? num(v, 1).replace(/\.0$/, "") : num(v, 2 + (v < 0.1)).replace(/0+$/, ""));
const about = (v) => count(Number(v.toPrecision(3)));
const tens = (a, b) => range(a, b, 1).map((e) => [e, short(10 ** e)]);
const boxed = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const nearest = (xs, x) => xs.reduce((b, v, i) => (Math.abs(v - x) < Math.abs(xs[b] - x) ? i : b), 0);
const pick = (box, words, first, act) => choose(box, words.map((w, i) => [i, w]), first, act)();
// a map of pixels, rows from the bottom up; `shade(i)` gives a colour of the palette and its share, `point(i)` is told the pixel under the pointer
function pixelMap(parent, alt, columns, rows, shade, point) {
  const canvas = make("canvas", parent), k = 4; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.style.imageRendering = "pixelated"; canvas.style.cursor = "crosshair"; canvas.width = columns * k; canvas.height = rows * k; canvas.style.height = "auto"; canvas.style.aspectRatio = `${columns} / ${rows}`;
  const go = () => { const g = canvas.getContext("2d"); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, columns * k, rows * k); for (let i = 0; i < columns * rows; i++) { const [c, a] = shade(i); if (a < 0.004) continue; g.globalAlpha = clamp(a, 0, 1); g.fillStyle = ink(c); g.fillRect((i % columns) * k, (rows - 1 - Math.floor(i / columns)) * k, k, k); } };
  const on = (e) => { const b = canvas.getBoundingClientRect(), c = clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1), r = clamp(rows - 1 - Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1); point(r * columns + c); };
  canvas.style.touchAction = "pan-y"; canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on);
  new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return go;
}

// ---- what the maps of chapter 12 share: pixels of about 39 m, the first row on top, orange for gas and blue for less than none
const signed = (s, scale = 1) => Float32Array.from(unpack(s, Int16Array), (v) => v / scale);
function scene(parent, alt, rows, columns, value, full, marks, point) {
  const wrap = make("div", parent), k = 6; wrap.style.position = "relative"; const canvas = make("canvas", wrap); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.width = columns * k; canvas.height = rows * k;
  Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", aspectRatio: `${columns} / ${rows}`, imageRendering: "pixelated", cursor: "crosshair", touchAction: "pan-y" });
  const go = () => { const g = canvas.getContext("2d"), top = full(); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, columns * k, rows * k); for (const [colour, sign] of [["f1", 1], ["f4", -1]]) { g.fillStyle = ink(colour); for (let i = 0; i < rows * columns; i++) { const a = (sign * value(i)) / top; if (a < 0.02) continue; g.globalAlpha = Math.min(a, 1); g.fillRect((i % columns) * k, Math.floor(i / columns) * k, k, k); } }
    g.globalAlpha = 1; g.strokeStyle = g.fillStyle = ink("ink"); g.lineWidth = 3; g.font = `600 ${5 * k}px system-ui, sans-serif`; g.textAlign = "center"; for (const m of marks()) { g.beginPath(); g.arc((m.column + 0.5) * k, (m.row + 0.5) * k, (m.size || 4) * k, 0, 7); g.stroke(); if (m.name) g.fillText(m.name, (m.column + 0.5) * k, (m.row - 5) * k); } };
  const on = (e) => { const b = canvas.getBoundingClientRect(); point(clamp(Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1), clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1)); };
  canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on); new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return go;
}

// ---- what the figures of chapter 13 share: curves with a pointer, rows with a likely range, and pictures of the ground
const opened = (m) => signed(m.values, m.scale);
const shown = (e) => e.map(([v, w]) => [lg(v), w ?? short(v)]);
// curves over one axis. o: x, log, ticks, xlab, ylab, y: [low, high], rows: [[value, words]], lines: () => [{y, colour, lo, hi, dash, dots}], tell: (i) => [...], first, more: (f, W, H) => svg
function curves(box, alt, o) {
  const X = o.log ? o.x.map(lg) : o.x, id = "c" + Math.random().toString(36).slice(2, 8); let i = o.first ?? 0, f; const pad = (X.at(-1) - X[0]) * 0.02;
  const p = plot(box, alt, (W) => { const H = o.height || 270; f = frame(W, H, [X[0] - pad, X.at(-1) + pad], o.y, { yticks: [], left: o.left || 44, xticks: o.log ? shown(o.ticks) : o.ticks, x: o.xlab, y: o.ylab }); const px = X.map(f.X);
    const one = (l) => { const at = X.map((_, k) => k).filter((k) => l.y[k] != null && isFinite(l.y[k])), xs = at.map((k) => px[k]), q = (v) => at.map((k) => f.Y(v[k])); return (l.lo ? fill(area(xs, q(l.lo), q(l.hi)), l.colour, 0.14) : "") + line(path(xs, q(l.y)), l.colour, l.width || 2.3, l.dash ? 'stroke-dasharray="5 4"' : "") + (l.dots ? at.map((k) => dot(px[k], f.Y(l.y[k]), l.colour, 3)).join("") : ""); };
    return [H, f.s + rules(f, W, o.rows) + upright(f, H, px[i], "muted") + boxed(id, f, W, H, o.lines().map(one).join("") + (o.more ? o.more(f, W, H) : ""))]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(i)); };
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); }); go(); return go;
}
// a row for each method: the leak that it finds half of the time, and 8 of 10 tries of it
function rowsOf(box, alt, rows, o) {
  let i = o.first ?? 0, f; const high = 40, p = plot(box, alt, (W) => { const H = rows.length * high + 46; f = frame(W, H, o.x, [0, rows.length], { yticks: [], left: 8, top: 6, xticks: o.ticks, x: o.xlab, y: " " });
    return [H, f.s + o.ticks.map(([v]) => `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`).join("") + rows.map((r, k) => { const y = 6 + k * high + 28, none = r.half == null, c = r.colour || "f4"; return (k === i ? `<rect x="0" width="${W}" y="${y - 25}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y - 11, r.words, "start", "ink") + (none ? text(W - 8, y + 4, o.none || "", "end") : `<line x1="${f.X(r.likely[0])}" x2="${f.X(r.likely[1])}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="7" opacity="0.3" stroke-linecap="round"/>` + dot(f.X(r.half), y, c, 5)); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(rows[i], i)); }; p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 6) / high), 0, rows.length - 1); go(); };
  p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}
const leaks = (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": half of the leaks of ", [`${about(r.half)} kg/h`], ` are found. 8 of 10 redraws of the leaks give ${about(r.likely[0])} to ${about(r.likely[1])}.`];
// a picture with the first row on top; `tint(i)` is [red, green, blue]
function picture(parent, alt, rows, columns, tint, point) {
  const canvas = make("canvas", parent); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.width = columns; canvas.height = rows; Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", aspectRatio: `${columns} / ${rows}`, imageRendering: "pixelated", cursor: "crosshair", touchAction: "pan-y" });
  const go = () => { const g = canvas.getContext("2d"), d = g.createImageData(columns, rows); for (let i = 0; i < rows * columns; i++) { const c = tint(i); d.data.set([c[0], c[1], c[2], 255], 4 * i); } g.putImageData(d, 0, 0); };
  const on = (e) => { const b = canvas.getBoundingClientRect(); point(clamp(Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1) * columns + clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1)); };
  canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on); new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] }); return go;
}
const grey = (v) => { const g = 30 + 2.1 * clamp(v, 0, 100); return [g, g, g]; };
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16)); };
// maps of readings with buttons between them, orange for gas and blue for less than none
function mapsOf(box, alt, maps, names, o) {
  const tools = make("div", box, "tools"), V = Object.fromEntries(names.map(([n]) => [n, opened(maps[n])])), { rows, columns } = maps[names[0][0]]; let w = names[0][0], hit = null;
  const go = scene(box, alt, rows, columns, (i) => V[w][i], () => o.full, () => o.marks || [], (r, c) => { hit = r * columns + c; tell(); }); key(box, [["f1", `gas, full colour at ${o.fullWords}`, "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const tell = () => { say(out, ...o.tell(w)); if (hit != null) out.append(" " + o.pixel(V[w][hit], hit)); };
  pick(tools, names.map(([, t]) => t), o.first || 0, (k) => { w = names[k][0]; go(); tell(); }); return go;
}
// one figure, several views of it: a button for each, drawn when it is first asked for
function views(box, words, first, draws) { const tools = make("div", box, "tools"), hosts = draws.map(() => null); pick(tools, words, first, (k) => { hosts.forEach((h) => h && (h.style.display = "none")); if (!hosts[k]) draws[k]((hosts[k] = make("div", box))); else { hosts[k].style.display = ""; window.dispatchEvent(new Event("resize")); } }); }
const shareRows = [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]);

// ---- what the figures of chapter 34 share: shares on an axis, and ticks for classes
const tenths = (a, b, step = 0.2) => range(a, b, step).map((v) => [v, pc(v, 0)]);
const named = (words) => words.map((w, k) => [k, w]);
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));

// ---- tutorial 34.5: giants, small leaks, and no leak at all
const D = DATA, WHO = { planes: ["planes", "f2"], tanager: ["Tanager-1", "f1"], emit: ["EMIT", "f4"], tropomi: ["TROPOMI", "f3"] }, SIZES = [0.01, 0.1, 1, 10, 100];
const mid = D.sizes.planes.edges.slice(1).map((v, k) => Math.sqrt(v * D.sizes.planes.edges[k])), perHour = (v) => (v < 1 ? `${count(Number((1000 * v).toPrecision(2)))} kg/h` : `${short(Number(v.toPrecision(2)))} t/h`);

// ---- where the gas is, by the size of the leak
function sizes(box, alt) {
  const from = mid.findIndex((v) => v > 0.01), x = mid.slice(from), bin = lg(D.sizes.planes.edges[1] / D.sizes.planes.edges[0]), part = (k) => D.sizes[k].mass.map((v) => v * bin);
  curves(box, alt, { x, log: true, first: nearest(x.map(lg), lg(2)), ticks: SIZES.map((v) => [v, v < 1 ? `${1000 * v} kg` : `${v} t`]), xlab: "leak per hour", ylab: "share of its methane", y: [0, 0.165], rows: tenths(0, 0.15, 0.05), lines: () => Object.entries(WHO).map(([k, [, colour]]) => ({ y: part(k).slice(from), colour })), keys: Object.values(WHO).map(([w, c]) => [c, w]), tell: (i) => [`Leaks of about ${perHour(x[i])}, a bin a third wider than the last. They hold `, [Object.entries(WHO).map(([k, [w]]) => `${pc(part(k)[from + i], 0)} (${w})`).join(", ")], " of what each has seen."] });
}

// ---- the exponent, by where the tail begins
function tail(box, alt) {
  const rows = Object.entries(WHO).flatMap(([k, [w, colour]]) => D.sizes[k].tails.map((t) => ({ words: `${w}, above ${perHour(t.low)}`, half: t.exponent, likely: t.range, colour, t })));
  rowsOf(box, alt, rows, { first: 0, x: [1.4, 4.4], ticks: [1.5, 2, 2.5, 3, 3.5, 4].map((v) => [v, num(v, 1)]), xlab: "exponent of a power law", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [`exponent ${num(r.half, 2)}`], ` from ${count(r.t.count)} plumes. ${r.t.bell_ahead > 2 ? `A bell in log size fits better, by ${num(r.t.bell_ahead, 0)} in log-likelihood.` : "A bell in log size fits no better."}`] });
}

// ---- all leaks together, for an exponent that the reader picks
function budget(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), out = quiet(box), B = D.shares; let p;
  const A = slider(tools, "small leaks: exponent", 1.5, 2.5, 0.05, 2, (v) => num(v, 2)), part = (a, x, y) => (Math.abs(a - 2) < 1e-6 ? Math.log(y / x) : (y ** (2 - a) - x ** (2 - a)) / (2 - a));
  const small = () => (B.giants * part(A.value, B.least, B.cut)) / part(A.value, B.cut, B.most);
  p = plot(host, alt, (W) => { const H = 236, s = small(), rows = [["giants above 25 t/h", B.giants, "f1"], ["leaks from 0.1 to 25 t/h, if the law holds", s, "f3"], ["all from coal, oil, gas and waste", D.known.spots, "f2"], ["all that people let go", D.known.human, "f4"]], f = frame(W, H, [0, 380], [0, 4], { yticks: [], left: 8, top: 6, xticks: [0, 100, 200, 300].map((v) => [v, String(v)]), x: "Tg a year", y: " " });
    return [H, f.s + rows.map(([w, v, c], k) => { const y = 8 + k * 46; return text(8, y + 13, w, "start", "ink") + `<rect x="${f.X(0)}" y="${y + 19}" width="${Math.max(1, f.X(Math.min(v, 340)) - f.X(0))}" height="15" fill="var(--${c})"/>` + text(Math.min(f.X(Math.min(v, 340)) + 6, W - 30), y + 31, short(Number(v.toPrecision(k > 1 ? 3 : 2))), "start", "ink"); }).join("")]; });
  const go = () => { p.redraw(); const s = small(); say(out, `With an exponent of ${num(A.value, 2)}, leaks from 0.1 to 25 t/h carry `, [`${short(Number(s.toPrecision(2)))} Tg a year`], `, ${num(s / B.giants, 1)} times the giants. ${s + B.giants > D.known.spots ? "Together that's more than coal, oil, gas and waste let go at all. So it can't be." : `Together that's ${pc((s + B.giants) / D.known.spots, 0)} of what coal, oil, gas and waste let go.`}`); }; sliding([A], go); go();
}

const FIGURES = { sizes, tail, budget };

export default {
  async render({ model, el }) {
    if (!document.getElementById("gp-colours")) document.head.append(Object.assign(document.createElement("style"), { id: "gp-colours", textContent: COLOURS }));
    const style = el.querySelector("link");   // the plots measure themselves, so wait for their styles
    if (style && !style.sheet) await new Promise((go) => { style.onload = style.onerror = go; });
    const box = make("div", el, "fig"), alt = model.get("alt") || "";
    box.setAttribute("role", "group"); box.setAttribute("aria-label", alt);
    box.style.minHeight = "22rem";   // hold the place until the figure is drawn
    new IntersectionObserver((list, me) => { if (list.some((e) => e.isIntersecting)) { me.disconnect(); box.style.minHeight = ""; FIGURES[model.get("figure")](box, alt, model.get("solved")); } }, { rootMargin: "900px" }).observe(box);
  },
};
