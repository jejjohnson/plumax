// The figures of 'ftm_one_site.md': written by geobench's reports/ftm-site-map/draw.py.
const DATA = JSON.parse(`{"shot":{"src":"data:image/jpeg;base64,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","rows":100,"columns":100},"finds":[[-2.963,68.14,5.963,74.86,0.734,0],[94.65,51.43,102.4,57.57,0.582,0],[79.59,-1.948,85.41,4.948,0.581,0],[19.02,89.32,23.98,93.68,0.575,0],[38.62,68.99,44.38,74.01,0.565,0],[96.4,10.74,102.6,22.26,0.542,0],[58.93,48.01,64.07,54.99,0.508,0],[59.67,7.447,65.33,11.55,0.46,0],[58.12,89.5,62.88,95.5,0.377,0],[16.06,7.67,22.94,11.33,0.358,0],[0.1794,28.2,4.821,32.8,0.35,0],[39.1,28.72,43.9,34.28,0.343,0],[-3.134,67.96,6.134,75.04,0.737,1],[78.2,-2.675,84.8,5.675,0.606,1],[94.75,51.47,102.2,57.53,0.591,1],[96.5,10.9,102.5,22.1,0.572,1],[18.15,89.04,22.85,93.96,0.55,1],[38.06,69.19,42.94,73.81,0.535,1],[59.13,48.44,63.87,54.56,0.531,1],[58.44,7.625,64.56,11.38,0.429,1],[58.14,89.62,62.86,95.38,0.4,1],[16.18,7.77,22.82,11.23,0.381,1],[39.05,28.55,43.95,34.45,0.369,1],[0.09705,28.17,4.903,32.83,0.346,1],[-2.805,68.36,5.805,74.64,0.745,2],[78.25,-2.569,84.75,5.569,0.572,2],[96.12,11.02,102.9,19.98,0.57,2],[94.51,51.21,102.5,57.79,0.564,2],[38.07,69.25,42.93,73.75,0.538,2],[18.16,89.05,22.84,93.95,0.538,2],[59.13,48.45,63.87,54.55,0.522,2],[59.65,7.423,65.35,11.58,0.427,2],[39.15,28.91,43.85,34.09,0.354,2],[16.31,7.671,22.69,11.33,0.351,2],[58.13,89.64,62.87,95.36,0.348,2],[0.1142,28.21,4.886,32.79,0.296,2],[-2.914,68.21,5.914,74.79,0.764,3],[78.29,-2.48,84.71,5.48,0.611,3],[18.14,89.03,22.86,93.97,0.575,3],[94.69,51.37,102.3,57.63,0.574,3],[96.58,11.03,102.4,21.97,0.565,3],[38.12,69.28,42.88,73.72,0.559,3],[59.28,48.72,63.72,54.28,0.533,3],[58.41,7.711,64.59,11.29,0.445,3],[58.17,89.68,62.83,95.32,0.399,3],[39.18,28.79,43.82,34.21,0.389,3],[16.3,7.715,22.7,11.28,0.383,3],[0.1656,28.21,4.834,32.79,0.321,3],[-2.786,68.34,5.786,74.66,0.764,4],[78.22,-2.55,84.78,5.55,0.601,4],[96.17,11.2,102.8,19.8,0.574,4],[94.62,51.28,102.4,57.72,0.566,4],[38.08,69.27,42.92,73.73,0.561,4],[18.14,89.02,22.86,93.98,0.559,4],[59.2,48.51,63.8,54.49,0.544,4],[59.71,7.461,65.29,11.54,0.428,4],[58.18,89.71,62.82,95.29,0.397,4],[16.34,7.742,22.66,11.26,0.376,4],[39.18,28.89,43.82,34.11,0.374,4],[0.2079,28.28,4.792,32.72,0.301,4],[-3.291,67.74,6.291,75.26,0.743,5],[18.27,89.1,22.73,93.9,0.629,5],[78.04,-2.672,84.96,5.672,0.595,5],[59.11,48.37,63.89,54.63,0.583,5],[96.17,11.18,102.8,19.82,0.58,5],[94.49,51.22,102.5,57.78,0.576,5],[38.39,69.36,42.61,73.64,0.531,5],[59.99,7.477,65.01,11.52,0.497,5],[39.23,28.69,43.77,34.31,0.441,5],[58.25,89.7,62.75,95.3,0.39,5],[0.05389,28.19,4.946,32.81,0.366,5],[17.74,6.621,23.26,10.38,0.344,5],[77.44,70.61,83.56,76.39,0.3,5],[17.95,48.13,23.05,52.87,0.297,5],[-3.5,67.5,6.5,75.5,0.688,6],[78.1,-2.608,84.9,5.608,0.6,6],[96.66,11.27,102.3,21.73,0.594,6],[18.26,89.22,22.74,93.78,0.588,6],[59.04,48.53,63.96,54.47,0.568,6],[94.6,51.27,102.4,57.73,0.551,6],[60.12,7.484,64.88,11.52,0.495,6],[39.17,69.36,43.83,73.64,0.464,6],[39.24,28.63,43.76,34.37,0.422,6],[16.15,8.016,22.85,10.98,0.343,6],[58.25,89.67,62.75,95.33,0.342,6],[-3.744,67.37,6.744,75.63,0.728,7],[18.46,89.3,22.54,93.7,0.626,7],[58.92,48.34,64.08,54.66,0.605,7],[96.14,11.44,102.9,19.56,0.593,7],[78.05,-2.614,84.95,5.614,0.59,7],[92.65,50.66,102.3,58.34,0.556,7],[38.61,69.58,42.39,73.42,0.526,7],[58.21,7.751,64.79,11.25,0.524,7],[39.31,28.8,43.69,34.2,0.476,7],[58.26,89.71,62.74,95.29,0.403,7],[-0.01147,28.16,5.011,32.84,0.387,7],[16.61,6.784,22.39,10.22,0.358,7]],"days":["20260817","20260819","20260901","20260908","20260911","20260928","20261001","20261011"],"each":[776,804,738,784,770,808,765,794],"metre":10.0,"near":50,"most":0.95,"years":["2025","2026"],"slider":[5,400],"total":6239,"distances":{"same":[11796,9,3476,0,64,2,8,0,0,0,0,0,3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,22,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"other":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,49,0,48,28,114,14,128,8,72,20,340,140,145,127,354,109,408,50,318,97,366,154,369,226,585,459,620,197,503,158,591,464,1002,728,570,644,1272,275,1409,641,1135,323,1081,420,441,522,517,255,599,225,687,249,712,78,1150,360,1173,347,1557,977],"typical":0.0,"most":10.0},"step":5,"radii":[{"near":10,"chained":{"pads":606,"split":38,"sites":992,"lumped":0,"in_lumps":0},"gathered":{"pads":606,"split":315,"sites":1502,"lumped":0,"in_lumps":0}},{"near":20,"chained":{"pads":606,"split":7,"sites":936,"lumped":0,"in_lumps":0},"gathered":{"pads":606,"split":12,"sites":945,"lumped":0,"in_lumps":0}},{"near":30,"chained":{"pads":606,"split":3,"sites":928,"lumped":0,"in_lumps":0},"gathered":{"pads":606,"split":4,"sites":932,"lumped":0,"in_lumps":0}},{"near":40,"chained":{"pads":606,"split":3,"sites":926,"lumped":0,"in_lumps":0},"gathered":{"pads":606,"split":3,"sites":929,"lumped":0,"in_lumps":0}},{"near":50,"chained":{"pads":606,"split":3,"sites":926,"lumped":0,"in_lumps":0},"gathered":{"pads":606,"split":3,"sites":927,"lumped":0,"in_lumps":0}},{"near":60,"chained":{"pads":606,"split":3,"sites":925,"lumped":0,"in_lumps":0},"gathered":{"pads":606,"split":3,"sites":925,"lumped":0,"in_lumps":0}},{"near":80,"chained":{"pads":606,"split":2,"sites":924,"lumped":0,"in_lumps":0},"gathered":{"pads":606,"split":2,"sites":924,"lumped":0,"in_lumps":0}},{"near":100,"chained":{"pads":606,"split":2,"sites":920,"lumped":0,"in_lumps":0},"gathered":{"pads":606,"split":2,"sites":923,"lumped":0,"in_lumps":0}},{"near":120,"chained":{"pads":606,"split":2,"sites":912,"lumped":5,"in_lumps":10},"gathered":{"pads":606,"split":2,"sites":923,"lumped":0,"in_lumps":0}},{"near":150,"chained":{"pads":606,"split":1,"sites":877,"lumped":20,"in_lumps":39},"gathered":{"pads":606,"split":4,"sites":923,"lumped":2,"in_lumps":2}},{"near":200,"chained":{"pads":606,"split":0,"sites":781,"lumped":55,"in_lumps":123},"gathered":{"pads":606,"split":20,"sites":922,"lumped":15,"in_lumps":18}},{"near":300,"chained":{"pads":606,"split":0,"sites":509,"lumped":93,"in_lumps":369},"gathered":{"pads":606,"split":79,"sites":926,"lumped":60,"in_lumps":68}},{"near":400,"chained":{"pads":606,"split":0,"sites":363,"lumped":85,"in_lumps":464},"gathered":{"pads":606,"split":121,"sites":921,"lumped":100,"in_lumps":107}},{"near":600,"chained":{"pads":606,"split":0,"sites":203,"lumped":69,"in_lumps":549},"gathered":{"pads":606,"split":224,"sites":919,"lumped":190,"in_lumps":201}},{"near":1000,"chained":{"pads":606,"split":0,"sites":77,"lumped":35,"in_lumps":588},"gathered":{"pads":606,"split":339,"sites":900,"lumped":304,"in_lumps":314}}],"plumes":{"plumes":1422,"days":13,"passes":222,"pairs":[482,669,409,253,146,126,81,82,67,65,69,41,44,36,33,20,31,33,32,22,30,28,25,23,14,12,15,28,41,73,32,7,4,3,6,7,7,6,1,1,2,1,1,8,3,5,4,4,7,6,6,9,10,2,3,3,12,5,9,28,21,13,16,9,11,7,8,4,1,7,7,9,6,8,15,12,10,2,2,8],"sites":[945,755,682,652,630,617,598,586,583,579,577,573,560,546,517]},"lists":{"S2C_13SFR_20260817_0_L2A":{"line":0.2957,"mean":0.7516,"finds":589,"right":439,"pads":583,"precision":0.7453,"recall":0.753,"f1":0.7491},"S2A_13SFR_20260819_0_L2A":{"line":0.3003,"mean":0.7522,"finds":601,"right":445,"pads":583,"precision":0.7404,"recall":0.7633,"f1":0.7517},"S2B_13SFR_20260901_0_L2A":{"line":0.3116,"mean":0.7502,"finds":539,"right":424,"pads":583,"precision":0.7866,"recall":0.7273,"f1":0.7558},"S2A_13SFR_20260908_0_L2A":{"line":0.2996,"mean":0.7516,"finds":582,"right":439,"pads":583,"precision":0.7543,"recall":0.753,"f1":0.7536},"S2B_13SFR_20260911_0_L2A":{"line":0.2908,"mean":0.753,"finds":591,"right":442,"pads":583,"precision":0.7479,"recall":0.7581,"f1":0.753},"S2A_13SFR_20260928_0_L2A":{"line":0.2955,"mean":0.7579,"finds":622,"right":453,"pads":583,"precision":0.7283,"recall":0.777,"f1":0.7519},"S2B_13SFR_20261001_0_L2A":{"line":0.2494,"mean":0.7419,"finds":713,"right":462,"pads":583,"precision":0.648,"recall":0.7925,"f1":0.713},"S2B_13SFR_20261011_0_L2A":{"line":0.2439,"mean":0.7517,"finds":728,"right":474,"pads":583,"precision":0.6511,"recall":0.813,"f1":0.7231},"merged":{"line":0.2693,"mean":0.767,"finds":637,"right":458,"pads":583,"precision":0.719,"recall":0.7856,"f1":0.7508},"votes":{"line":8.269,"mean":0.7653,"finds":637,"right":458,"pads":583,"precision":0.719,"recall":0.7856,"f1":0.7508},"best":{"line":0.3153,"mean":0.7528,"finds":653,"right":461,"pads":583,"precision":0.706,"recall":0.7907,"f1":0.746},"mean map":{"line":0.2681,"mean":0.7645,"finds":634,"right":457,"pads":583,"precision":0.7208,"recall":0.7839,"f1":0.751}},"by_days":[{"days":1,"sites":42,"on_map":9},{"days":2,"sites":24,"on_map":7},{"days":3,"sites":36,"on_map":9},{"days":4,"sites":17,"on_map":4},{"days":5,"sites":23,"on_map":7},{"days":6,"sites":34,"on_map":14},{"days":7,"sites":35,"on_map":19},{"days":8,"sites":502,"on_map":406}],"names":{"before":740,"after":673,"pairs":623,"same_name":603,"moved":0.0952}}`);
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

// ---- what the figures of chapter 22 share: a satellite picture with outlines, boxes and points on it
// `look()` gives {shot: {src, rows, columns}, rings: [{at: [[x, y], …], colour, wide, dash, fill}], boxes: [{at: [top, left, bottom, right], …}], dots: [{at: [row, column], …}], scale}; `act(row, column)` is told where the pointer is
const ringed = (q, k) => `<path d="M${q.at.map(([x, y]) => `${(x * k).toFixed(1)},${(y * k).toFixed(1)}`).join("L")}Z" fill="${q.fill ? `var(--${q.colour})` : "none"}" fill-opacity="${q.fill || 0}" stroke="var(--${q.colour})" stroke-width="${q.wide || 2}" ${q.dash ? 'stroke-dasharray="5 3"' : ""}/>`;
const framed = (q, k) => { const [t, l, b, r] = q.at; return ringed({ ...q, at: [[l, t], [r, t], [r, b], [l, b]] }, k); };
function photo(parent, alt, look, act) {
  const p = plot(parent, alt, (W) => {
    const o = look(), k = W / o.shot.columns, H = o.shot.rows * k, metres = o.metres || 10, long = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000].find((m) => (m / metres) * k > 48) || 50000, wide = (long / metres) * k;
    const bar = `<g><rect x="8" y="${H - 30}" width="${wide + 12}" height="23" rx="3" fill="#000" opacity="0.55"/><path d="M14,${H - 13}h${wide}" stroke="#fff" stroke-width="3"/><text x="${14 + wide / 2}" y="${H - 18}" text-anchor="middle" style="fill:#fff">${long >= 1000 ? long / 1000 + " km" : long + " m"}</text></g>`;
    return [H, `<image href="${o.shot.src}" width="${W}" height="${H}" preserveAspectRatio="none" style="image-rendering:pixelated"/>` + (o.rings || []).map((q) => ringed(q, k)).join("") + (o.boxes || []).map((q) => framed(q, k)).join("") + (o.dots || []).map((q) => `<circle cx="${(q.at[1] * k).toFixed(1)}" cy="${(q.at[0] * k).toFixed(1)}" r="${q.size || 4}" fill="var(--${q.colour})" stroke="#fff" stroke-width="1"/>`).join("") + (o.more ? o.more(k, W, H) : "") + bar];
  });
  p.svg.style.display = "block"; p.svg.style.overflow = "hidden";
  if (act) { const go = (x, y) => { const o = look(), k = p.svg.clientWidth / o.shot.columns; act(clamp(y / k, 0, o.shot.rows), clamp(x / k, 0, o.shot.columns)); }; p.svg.style.cursor = "crosshair"; hover(p.svg, go, () => {}); }
  return p;
}
const common = ([t, l, b, r], [T, L, B, R]) => { const h = Math.min(b, B) - Math.max(t, T), w = Math.min(r, R) - Math.max(l, L), both = h > 0 && w > 0 ? h * w : 0; return both / ((b - t) * (r - l) + (B - T) * (R - L) - both); };
const some = (n, one, many = one + "s") => `${count(n)} ${n === 1 ? one : many}`;
const metresOf = (m) => (m >= 1000 ? `${num(m / 1000, 1).replace(/\.0$/, "")} km` : `${num(m, m < 10 ? 1 : 0)} m`);

// ---- tutorial 23.1: many finds of one place
const D = DATA, MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAYS = D.days.map((d) => `${+d.slice(6)} ${MONTHS[+d.slice(4, 6) - 1]}`), ALL = D.days.length, MID = D.finds.map(([t, l, b, r]) => [(t + b) / 2, (l + r) / 2]), HUES = ["f1", "f4", "f3", "f2"];

// the finds of one picture, or of all of them
function days(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "Picture of", 0, ALL, 1, ALL, (v) => (v === ALL ? "all eight days" : DAYS[v])), on = () => D.finds.filter((f) => s.value === ALL || f[5] === s.value);
  const p = photo(box, alt, () => ({ shot: D.shot, boxes: on().map((f) => ({ at: f, colour: "f1", wide: s.value === ALL ? 1 : 2.4 })) })); key(box, [["f1", "a find of the network"]]); const out = quiet(box);
  const go = () => { p.redraw(); s.value === ALL ? say(out, "Eight pictures have ", [some(on().length, "find")], " on this square kilometre.") : say(out, `${DAYS[s.value]}: `, [some(on().length, "find")], ` here, of ${count(D.each[s.value])} on the whole ground. Move the slider: most boxes stay, some come and go.`); }; s.input.addEventListener("input", () => { s.put(); go(); }); go();
}

const metres = (a, b) => D.metre * Math.hypot(a[0] - b[0], a[1] - b[1]);
function chain(near) { const site = MID.map((_, k) => k), root = (k) => (site[k] === k ? k : (site[k] = root(site[k]))); MID.forEach((a, i) => { for (let j = 0; j < i; j++) if (metres(a, MID[j]) <= near) site[root(i)] = root(j); }); return MID.map((_, k) => root(k)); }
function strongest(near) {
  const site = MID.map(() => -1), S = []; for (const k of [...MID.keys()].sort((a, b) => D.finds[b][4] - D.finds[a][4])) { let best = -1, far = near; S.forEach((s, j) => { const d = metres(MID[k], [s.r / s.n, s.c / s.n]); if (!s.seen.has(D.finds[k][5]) && d < far) { best = j; far = d; } }); if (best < 0) best = S.push({ r: 0, c: 0, n: 0, seen: new Set() }) - 1; const s = S[best]; s.r += MID[k][0]; s.c += MID[k][1]; s.n++; s.seen.add(D.finds[k][5]); site[k] = best; } return site;
}
// the same finds, joined for the radius you choose
function radius(box, alt) {
  const top = make("div", box, "tools"), tools = make("div", box, "tools"), s = slider(tools, "Radius", D.slider[0], D.slider[1], 5, D.near, (v) => `${v} m`), host = make("div", box), ways = [strongest, chain]; let w = 0, site = [];
  const p = photo(host, alt, () => { const ids = [...new Set(site)], of = new Map(ids.map((v) => { const at = site.map((q, k) => (q === v ? k : -1)).filter((k) => k >= 0); return [v, at]; })); return { shot: D.shot, more: (k) => ids.map((v, j) => { const at = of.get(v), r = at.map((q) => MID[q][0]), c = at.map((q) => MID[q][1]), R = r.reduce((a, b) => a + b, 0) / r.length, C = c.reduce((a, b) => a + b, 0) / c.length, hue = HUES[j % 4]; return at.map((q) => `<path d="M${C * k},${R * k}L${MID[q][1] * k},${MID[q][0] * k}" stroke="var(--${hue})" stroke-width="3"/>` + dot(MID[q][1] * k, MID[q][0] * k, hue, 4)).join("") + `<circle cx="${C * k}" cy="${R * k}" r="${Math.max(7, ((s.value / D.metre) * k) / 2)}" fill="none" stroke="var(--${hue})" stroke-width="1.5"/>`; }).join("") }; });
  const out = quiet(box), go = () => { site = ways[w](s.value); p.redraw(); const n = new Set(site).size; say(out, `${count(D.finds.length)} finds make `, [some(n, "site")], ` at ${s.value} m.`); }; s.input.addEventListener("input", () => { s.put(); go(); }); pick(top, ["strongest first", "chains"], 0, (k) => { w = k; go(); });
}

// how far apart pairs of finds are, and pairs of plumes
function apart(box, alt) {
  const E = D.distances, bars = (h, sets, tell, keys) => { const n = sets[0][0].length, X = range(0, n - 1, 1), top = Math.max(...X.map((k) => sets.reduce((t, [v]) => t + v[k], 0))), L = (v) => lg(1 + v), high = L(top); let i = 0, f; const p = plot(h, alt, (W) => { const H = 260; f = frame(W, H, [0, n * D.step], [0, high * 1.05], { yticks: [], left: 48, xticks: [0, 100, 200, 300, 400].map((v) => [v, String(v)]), x: "distance between the two, m", y: "pairs (steps of ten)" }); return [H, f.s + rules(f, W, [0, 10, 100, 1000].filter((v) => v <= top).map((v) => [L(v), count(v)])) + X.map((k) => { let y = 0; return sets.map(([v, c]) => { const a = L(y), b = L(y + v[k]); y += v[k]; return `<rect x="${f.X(k * D.step)}" width="${Math.max(f.X(D.step) - f.X(0) - 0.6, 1)}" y="${f.Y(b)}" height="${f.Y(a) - f.Y(b)}" fill="var(--${c})" opacity="${k === i ? 1 : 0.7}"/>`; }).join(""); }).join("")]; }); key(h, keys); const out = quiet(h), go = () => { p.redraw(); say(out, `${i * D.step} to ${(i + 1) * D.step} m: `, ...tell(i)); }; hover(p.svg, (x) => { i = clamp(Math.floor(f.back(x) / D.step), 0, n - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, n - 1); go(); }); go(); };
  views(box, ["finds of pads", "methane plumes"], 0, [(h) => { bars(h, [[E.same, "f3"], [E.other, "f2"]], (i) => [[count(E.same[i])], " pairs of the same pad, and ", [count(E.other[i])], " of two pads."], [["f3", "the same pad, in two pictures", "dot"], ["f2", "two pads", "dot"]]); say(quiet(h), "Two finds of one pad are typically ", [`${num(E.typical, 0)} m`], ` apart, and ${pc(D.most, 0)} of them within `, [`${num(E.most, 0)} m`], `. From the list of ${D.years[0]} to that of ${D.years[1]}, ${count(D.names.pairs)} sites match, typically ${num(D.names.moved, 1)} m apart, and ${D.names.pairs - D.names.same_name} of them get another name from rounded coordinates.`); }, (h) => { bars(h, [[D.plumes.pairs, "f1"]], (i) => [[count(D.plumes.pairs[i])], " pairs of plumes."], [["f1", "two plumes seen on different passes", "dot"]]); say(quiet(h), `${count(D.plumes.plumes)} plumes from ${count(D.plumes.passes)} passes of an aircraft on ${D.plumes.days} days of 2024.`); }]);
}

// splits and lumps against the radius; and how many sites each radius gives
function mistakes(box, alt) {
  const X = D.radii.map((r) => r.near), ticks = [10, 30, 100, 300, 1000].map((v) => [v, String(v)]), pads = D.radii[0].gathered.pads, worst = (w) => D.radii.map((r) => r[w]);
  const one = (w) => (h) => { const R = worst(w); curves(h, alt, { x: X, log: true, first: X.indexOf(D.near), ticks, xlab: "radius, m", ylab: `of ${pads} pads`, y: [0, 1.02], rows: shareRows, lines: () => [{ y: R.map((r) => r.split / r.pads), colour: "f4", dots: true }, { y: R.map((r) => r.in_lumps / r.pads), colour: "f1", dots: true }], keys: [["f4", "pads split into several sites"], ["f1", "pads that share a site with another"]], tell: (i) => [`${X[i]} m: `, [some(R[i].split, "pad")], " split, and ", [R[i].in_lumps ? String(R[i].in_lumps) : "none"], R[i].in_lumps ? ` in ${some(R[i].lumped, "shared site")}.` : " shares a site."] }); };
  views(box, ["strongest first", "chains", "how many sites"], 0, [one("gathered"), one("chained"), (h) => { const A = D.radii.map((r) => r.gathered.sites), B = D.plumes.sites; curves(h, alt, { x: X, log: true, first: X.indexOf(D.near), ticks, xlab: "radius, m", ylab: "sites", left: 50, y: [0, 1600], rows: [0, 500, 1000, 1500].map((v) => [v, count(v)]), lines: () => [{ y: A, colour: "f3", dots: true }, { y: B, colour: "f1", dots: true }], keys: [["f3", "finds of pads"], ["f1", "methane plumes"]], tell: (i) => [`${X[i]} m: `, [count(A[i])], ` sites from ${count(D.total)} finds of pads, and `, [count(B[i])], ` from ${count(D.plumes.plumes)} plumes.`] }); }]);
}

const LISTS = [["merged", "merged, mean score of eight days", "f1"], ["mean map", "one list from the mean of eight maps", "f3"], ["best", "merged, best score of the eight", "f2"], ["votes", "merged, number of days", "f2"]];
function worth(box, alt) {
  const one = Object.keys(D.lists).filter((k) => !LISTS.some(([n]) => n === k)), rows = [...one.map((k, j) => ({ words: `${DAYS[j]} alone`, colour: "f4", ...D.lists[k] })), ...LISTS.map(([k, words, colour]) => ({ words, colour, ...D.lists[k] }))].map((r) => ({ ...r, half: r.mean, likely: [r.mean, r.mean] }));
  rowsOf(box, alt, rows, { first: one.length, x: [0.69, 0.78], ticks: [0.7, 0.72, 0.74, 0.76].map((v) => [v, pc(v, 0)]), xlab: "average precision on the test ground", tell: (r) => [`${r.words}: average precision `, [pc(r.mean)], `. With the line at ${num(r.line, 2)} that is best on the practice ground it has ${r.right} of ${r.pads} pads (${pc(r.recall, 0)}), and ${pc(r.precision, 0)} of its ${r.finds} finds are on the map.`] });
}

function votes(box, alt) {
  const B = D.by_days; let i = ALL - 1, f; const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [0.4, ALL + 0.6], [0, 1.03], { yticks: [], left: 44, xticks: B.map((b) => [b.days, String(b.days)]), x: "in how many of the eight pictures", y: "sites that are on the map" }); return [H, f.s + rules(f, W, shareRows) + B.map((b, k) => `<rect x="${f.X(b.days - 0.38)}" width="${f.X(0.76) - f.X(0)}" y="${f.Y(b.on_map / b.sites)}" height="${f.Y(0) - f.Y(b.on_map / b.sites)}" fill="var(--${k === i ? "f1" : "f4"})"/>` + text(f.X(b.days), f.Y(b.on_map / b.sites) - 5, String(b.sites))).join("")]; }), out = quiet(box), go = () => { p.redraw(); const b = B[i]; say(out, `Seen in ${b.days} of 8: `, [some(b.sites, "site")], ", of which ", [String(b.on_map)], ` (${pc(b.on_map / b.sites, 0)}) are on the map. The number over a bar is how many sites it has.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)) - 1, 0, ALL - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, ALL - 1); go(); }); go();
}

const FIGURES = { days, radius, apart, mistakes, worth, votes };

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
