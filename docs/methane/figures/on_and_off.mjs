// The figures of 'ftm_on_and_off.md': written by geobench's reports/ftm-memory/draw.py.
const DATA = JSON.parse(`{"switch":{"share":0.3897,"hours":[0.0167,0.25,0.5,1.0,2.0,4.0,6.0,8.0,12.0,18.0,24.0,36.0,48.0,72.0],"again":[0.9923,0.8847,0.7829,0.6787,0.6235,0.5397,0.4962,0.4779,0.434,0.4343,0.5219,0.3951,0.4688,0.4577],"ends":[[0.9912,0.8681,0.7529,0.6339,0.5651,0.4842,0.4385,0.4184,0.367,0.3664,0.4635,0.3214,0.3857,0.3803],[0.9935,0.9025,0.8154,0.7262,0.6802,0.5972,0.556,0.541,0.509,0.5153,0.6078,0.4843,0.5536,0.5369]],"pace":0.5225,"forgets":1.914,"switch":{"on":0.2036,"off":0.3188},"model":[0.9947,0.9253,0.8597,0.7517,0.6044,0.4652,0.4163,0.3991,0.3909,0.3898,0.3897,0.3897,0.3897,0.3897],"on":{"count":307,"mean":2.168,"middle":1.033,"ends":[0.3,8.023],"longest":18.17},"off":{"count":306,"mean":3.379,"middle":1.617,"ends":[0.55,11.28],"longest":40.25}},"worth":{"looks":20,"gaps":[0.1,0.25,0.5,1.0,2.0,4.0,8.0,16.0,24.0,48.0],"worth":[1.375,2.018,3.2,5.623,9.993,15.8,19.43,19.99,20.0,20.0]},"plans":{"once":{"plan":[20,1,0.0],"counted":{"width":0.3357,"holds":0.765,"scatter":0.1379,"mean":0.4415},"switch":{"width":0.3484,"holds":0.785,"mean":0.4348},"shown":{"at":[25.0,50.0,75.0,100.0,125.0,150.0,175.0,200.0,225.0,250.0,275.0,300.0,325.0,350.0,375.0,400.0,425.0,450.0,475.0,500.0],"seen":[[1,1,0,0,1,1,1,0,1,1,0,0,0,0,1,0,0,1,1,0],[0,0,0,0,0,0,1,0,0,1,0,0,1,0,0,0,0,0,1,0],[1,1,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1],[1,1,1,0,1,0,1,0,1,1,1,0,1,1,0,0,0,0,0,1],[1,1,1,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0,0,1],[0,0,0,0,1,1,1,1,1,1,1,1,1,1,0,0,1,0,1,1]],"found":[29109,23418,61159,61018,60800,43325],"counted":[[0.3242,0.6758],[0.08734,0.3727],[0.1215,0.4286],[0.37,0.7199],[0.2376,0.5824],[0.4668,0.803]],"switch":[[0.3184,0.651],[0.09506,0.3576],[0.1259,0.4393],[0.4009,0.7062],[0.2316,0.6143],[0.4471,0.7902]]}},"four":{"plan":[5,4,2.0],"counted":{"width":0.3112,"holds":0.555,"scatter":0.2151,"mean":0.4322},"switch":{"width":0.4053,"holds":0.75,"mean":0.4269},"shown":{"at":[25.0,27.0,29.0,31.0,50.0,52.0,54.0,56.0,75.0,77.0,79.0,81.0,100.0,102.0,104.0,106.0,125.0,127.0,129.0,131.0],"seen":[[1,1,1,0,1,0,0,0,0,1,0,0,1,0,1,0,1,0,0,0],[0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0],[0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1],[1,0,0,1,0,0,1,0,0,1,1,0,0,0,0,1,1,1,0,0],[1,1,1,1,0,1,0,0,0,1,1,0,0,0,0,1,0,1,1,1],[0,1,0,0,0,1,1,1,0,1,0,1,0,0,0,0,0,0,0,0]],"found":[19528,6315,43508,63938,63476,67753],"counted":[[0.2376,0.5824],[0.02933,0.2502],[0.1582,0.482],[0.2376,0.5824],[0.37,0.7199],[0.1582,0.482]],"switch":[[0.2216,0.5759],[0.03288,0.3423],[0.09149,0.52],[0.2327,0.598],[0.2771,0.7392],[0.1137,0.5003]]}},"crowd":{"plan":[5,4,0.15],"counted":{"width":0.2996,"holds":0.43,"scatter":0.2434,"mean":0.4495},"switch":{"width":0.5249,"holds":0.855,"mean":0.4335},"shown":{"at":[25.0,25.15,25.3,25.45,50.0,50.15,50.3,50.45,75.0,75.15,75.3,75.45,100.0,100.2,100.3,100.5,125.0,125.2,125.3,125.5],"seen":[[1,1,1,1,0,0,0,0,0,0,0,0,1,1,1,1,0,0,0,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0,1,0],[1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1],[0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0]],"found":[30559,56465,65531,54770,63864,52900],"counted":[[0.2801,0.63],[0.9095,1.0],[0.2801,0.63],[0.8204,0.9911],[0.4176,0.7624],[0.05625,0.3137]],"switch":[[0.1791,0.7813],[0.5526,0.9835],[0.1266,0.6512],[0.5629,0.9756],[0.2317,0.849],[0.04625,0.4325]]}}}}`);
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

// ---- what the figures of chapter 26 share: days of a record, chances of counts, and bars
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const dated = (d) => `${+d.slice(6)} ${MONTHS[+d.slice(4, 6) - 1]} ${d.slice(0, 4)}`;
const since = (d) => Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6)) / 864e5;
const some = (n, one, many = one + "s") => `${count(n)} ${n === 1 ? one : many}`;
const monthTicks = (a, b, every) => { const out = [], d = new Date(a * 864e5); d.setUTCDate(1); while (d.getTime() / 864e5 <= b) { const v = d.getTime() / 864e5; if (v >= a) out.push([v, MONTHS[d.getUTCMonth()]]); d.setUTCMonth(d.getUTCMonth() + every); } return out; };
const logFact = (() => { const t = [0]; return (n) => { for (let k = t.length; k <= n; k++) t.push(t[k - 1] + Math.log(k)); return t[n]; }; })();
const binomial = (k, n, p) => (p <= 0 ? +(k === 0) : p >= 1 ? +(k === n) : Math.exp(logFact(n) - logFact(k) - logFact(n - k) + k * Math.log(p) + (n - k) * Math.log1p(-p)));
const poissonOf = (k, m) => Math.exp(k * Math.log(m) - m - logFact(k));
// bars over the numbers 0, 1, 2 …: sets of [values, colour], side by side. o: x ticks, xlab, ylab, top, rows, tell, first, more, wide
function barsOf(box, alt, sets, o) {
  let i = o.first ?? 0, f; const n = sets()[0][0].length, p = plot(box, alt, (W) => { const H = o.height || 250, S = sets(), top = o.top ?? Math.max(...S.flatMap(([v]) => v)) * 1.06, w = 0.86 / S.length; f = frame(W, H, [-0.6, n - 0.4], [0, top], { yticks: [], left: o.left || 44, xticks: o.ticks, x: o.xlab, y: o.ylab });
    return [H, f.s + rules(f, W, o.rows) + S.map(([v, c], s) => v.map((q, k) => `<rect x="${f.X(k - 0.43 + s * w).toFixed(1)}" width="${Math.max(f.X(w) - f.X(0) - 0.5, 0.8).toFixed(1)}" y="${f.Y(Math.min(q, top)).toFixed(1)}" height="${Math.max(f.Y(0) - f.Y(Math.min(q, top)), 0).toFixed(1)}" fill="var(--${typeof c === "function" ? c(k) : c})" opacity="${k === i ? 1 : 0.65}"/>`).join("")).join("") + (o.more ? o.more(f, W, H) : "")]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(i)); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, n - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, n - 1); go(); }); go(); return go;
}
// Wilson's range for k of n
const wilsonOf = (k, n, z) => { const p = k / n, h = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n)), c = p + (z * z) / (2 * n), s = 1 + (z * z) / n; return [Math.max(0, (c - h) / s), Math.min(1, (c + h) / s)]; };

// ---- tutorial 27.3: a hidden switch
const D = DATA, S = D.switch, hoursOf = (h) => (h < 0.9 ? `${num(h * 60, 0)} minutes` : h === 1 ? "1 hour" : `${short(h)} hours`), PLANS = { once: "once a day", four: "4 a day, 2 h apart", crowd: "4 a day, 9 min apart" };

// on now: on again later?
function again(box, alt) {
  curves(box, alt, { x: S.hours, log: true, first: 3, ticks: [[1 / 60, "1 min"], [0.25, "15 min"], [2, "2 h"], [24, "1 day"]], xlab: "time after a look that saw the site on", ylab: "on again", y: [0, 1.04], rows: shareRows, lines: () => [{ y: S.again, lo: S.ends[0], hi: S.ends[1], colour: "f4", dots: true }, { y: S.model, colour: "f1" }, { y: S.hours.map(() => S.share), colour: "muted", dash: true }], keys: [["f4", "the record, and its range"], ["f1", "a switch"], ["muted", "share of all time"]], tell: (i) => [`${hoursOf(S.hours[i])} later the site is on in `, [pc(S.again[i], 0)], ` of the cases (${pc(S.ends[0][i], 0)} to ${pc(S.ends[1][i], 0)}). The switch says ${pc(S.model[i], 0)}, and a look that knows nothing ${pc(S.share, 0)}.`] });
}

// twenty looks, and what they are worth
function worth(box, alt) {
  const W2 = D.worth; curves(box, alt, { x: W2.gaps, log: true, first: 1, ticks: [[0.1, "6 min"], [1, "1 h"], [8, "8 h"], [48, "2 days"]], xlab: "time between two looks", ylab: "worth so many separate looks", y: [0, 21.5], rows: [0, 5, 10, 15, 20].map((v) => [v, String(v)]), lines: () => [{ y: W2.worth, colour: "f4", dots: true }], tell: (i) => [`${W2.looks} looks, ${hoursOf(W2.gaps[i])} apart, say as much about the share as `, [`${num(W2.worth[i], W2.worth[i] < 10 ? 1 : 0)} looks`], " that know nothing of each other."] });
}

// six records of each plan
function plans(box, alt) {
  views(box, Object.values(PLANS), 2, Object.keys(PLANS).map((name) => (host) => { const P = D.plans[name].shown, n = P.at.length; let i = 0, g; const high = 44, p = plot(host, alt, (W) => { const half = Math.min(W * 0.5, 230), cell = (half - 8) / n, H = 6 * high + 44; g = { high }; const X = (v) => half + 14 + v * (W - half - 24); return [H, text(0, 11, "twenty looks: filled is on", "start") + text(half + 14, 11, "share, two ranges", "start") + `<line x1="${X(S.share)}" x2="${X(S.share)}" y1="18" y2="${H - 24}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + [0, 0.5, 1].map((v) => text(X(v), H - 6, pc(v, 0))).join("") + P.seen.map((s, k) => { const y = 24 + k * high, c = P.counted[k], w = P.switch[k], bar = (r, dy, colour) => `<line x1="${X(r[0])}" x2="${X(r[1])}" y1="${y + dy}" y2="${y + dy}" stroke="var(--${colour})" stroke-width="6" opacity="0.75"/>`; return (k === i ? `<rect x="0" width="${W}" y="${y - 4}" height="${high - 6}" fill="var(--panel)" opacity="0.8"/>` : "") + s.map((v, j) => `<rect x="${(4 + j * cell).toFixed(1)}" y="${y + 6}" width="${(cell - 1.5).toFixed(1)}" height="18" fill="var(--${v ? "f4" : "rule"})"/>`).join("") + bar(c, 9, "f2") + bar(w, 21, "f1"); }).join("")]; });
    key(host, [["f2", "counting"], ["f1", "with a switch"], ["ink", "the truth"]]); const out = quiet(host), go = () => { p.redraw(); const c = P.counted[i], w = P.switch[i]; say(out, `Record ${i + 1}: on in `, [`${P.seen[i].reduce((a, b) => a + b)} of ${n}`], ` looks. Counting says ${pc(c[0], 0)} to ${pc(c[1], 0)}, the switch `, [`${pc(w[0], 0)} to ${pc(w[1], 0)}`], `. The truth is ${pc(S.share, 0)}.`); };
    p.svg.style.touchAction = "pan-y"; for (const e of ["pointermove", "pointerdown"]) p.svg.addEventListener(e, (v) => { i = clamp(Math.floor((v.clientY - p.svg.getBoundingClientRect().top - 20) / g.high), 0, 5); go(); }); arrows(p.svg, (d) => { i = clamp(i + d, 0, 5); go(); }); go(); }));
}

// how often the range is right
function holds(box, alt) {
  const P = Object.keys(PLANS).map((k) => D.plans[k]); barsOf(box, alt, () => [[P.map((p) => p.counted.holds), "f2"], [P.map((p) => p.switch.holds), "f1"]], { ticks: ["once a day", "2 h apart", "9 min apart"].map((w, k) => [k, w]), xlab: "twenty looks at the real site, 200 times each", ylab: "the range holds the truth", top: 1.04, rows: shareRows, first: 2, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0.9)}" y2="${f.Y(0.9)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`, keys: [["f2", "counting", "dot"], ["f1", "with a switch", "dot"], ["ink", "what it should be"]], tell: (i) => [`${Object.values(PLANS)[i]}: the 90 % range from counting holds the truth in `, [pc(P[i].counted.holds, 0)], ` of the records, with a switch in `, [pc(P[i].switch.holds, 0)], `. The ranges are ${num(100 * P[i].counted.width, 0)} and ${num(100 * P[i].switch.width, 0)} points wide.`] });
}

const FIGURES = { again, worth, plans, holds };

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
