// The figures of 'ftm_one_puff.md': written by geobench's reports/ftm-gaussian-puff/draw.py.
const DATA = JSON.parse(`{"station":{"rate":1500.0,"wind":3.0},"rule":2.0,"reach":[100.0,5000.0],"tried":[[1.5,0.02868,"B",100.0],[2.0,0.1149,"B",100.0],[2.5,0.2538,"B",100.0],[3.0,0.4209,"B",100.0],[1.5,0.02732,"B",300.0],[2.0,0.1119,"B",300.0],[2.5,0.2487,"B",300.0],[3.0,0.4125,"B",300.0],[1.5,0.02338,"B",1000.0],[2.0,0.1009,"B",1000.0],[2.5,0.234,"B",1000.0],[3.0,0.3989,"B",1000.0],[1.5,0.0039,"D",100.0],[2.0,0.03955,"D",100.0],[2.5,0.1351,"D",100.0],[3.0,0.2837,"D",100.0],[1.5,0.003665,"D",300.0],[2.0,0.03802,"D",300.0],[2.5,0.1333,"D",300.0],[3.0,0.2807,"D",300.0],[1.5,0.003063,"D",1000.0],[2.0,0.03502,"D",1000.0],[2.5,0.1273,"D",1000.0],[3.0,0.2721,"D",1000.0],[1.5,0.0008687,"F",100.0],[2.0,0.02064,"F",100.0],[2.5,0.09822,"F",100.0],[3.0,0.2399,"F",100.0],[1.5,0.0008416,"F",300.0],[2.0,0.02036,"F",300.0],[2.5,0.0984,"F",300.0],[3.0,0.239,"F",300.0],[1.5,0.0007573,"F",1000.0],[2.0,0.01945,"F",1000.0],[2.5,0.09637,"F",1000.0],[3.0,0.2369,"F",1000.0]],"many":{"A":{"gap":43.78,"seconds":14.59,"even":114.2,"growing":11.7},"B":{"gap":31.84,"seconds":10.61,"even":157.0,"growing":16.09},"C":{"gap":21.89,"seconds":7.297,"even":228.4,"growing":23.4},"D":{"gap":15.92,"seconds":5.307,"even":314.1,"growing":32.18},"E":{"gap":11.94,"seconds":3.98,"even":418.7,"growing":42.9},"F":{"gap":7.96,"seconds":2.653,"even":628.1,"growing":64.36}},"bins":[75.0,225.0,375.0,525.0,675.0,825.0,975.0,1125.0],"clocks":["18:36:29","18:36:43","18:36:58"],"masked":[[6.174,12.51,20.22,29.7,35.5,46.7,55.18,26.78],[6.189,14.16,13.41,27.9,31.49,44.99,53.79,50.65],[6.133,14.15,17.14,27.95,21.97,43.16,52.58,54.36]],"ribbon":[[[1.9,7.067,11.47],[3.764,13.95,20.13],[12.34,16.98,19.34],[22.44,27.6,33.11],[23.11,31.98,68.17],[28.64,61.8,70.9],[52.52,65.44,74.53],[9.446,31.56,43.92]],[[2.608,4.624,8.851],[12.05,14.93,20.71],[5.151,8.918,24.49],[14.69,27.15,40.93],[8.291,39.09,57.38],[28.69,37.97,55.26],[35.79,50.74,63.99],[10.84,47.89,55.44]],[[2.384,6.53,9.784],[9.897,11.47,17.95],[15.4,17.6,19.19],[15.06,21.31,32.64],[8.132,13.09,25.86],[29.31,35.72,41.46],[46.68,52.83,68.43],[43.02,48.64,52.97]]],"rural":{"A":[0.2199999988079071,9.999999747378752e-05,-0.5,0.20000000298023224,0.0,0.0],"B":[0.1599999964237213,9.999999747378752e-05,-0.5,0.11999999731779099,0.0,0.0],"C":[0.10999999940395355,9.999999747378752e-05,-0.5,0.07999999821186066,0.00019999999494757503,-0.5],"D":[0.07999999821186066,9.999999747378752e-05,-0.5,0.05999999865889549,0.001500000013038516,-0.5],"E":[0.05999999865889549,9.999999747378752e-05,-0.5,0.029999999329447746,0.00029999998514540493,-1.0],"F":[0.03999999910593033,9.999999747378752e-05,-0.5,0.01600000075995922,0.00029999998514540493,-1.0]}}`);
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

// ---- what the figures of chapter 2 share: curves against height, and the law of the wind
const ms = (v, d = 1) => `${num(v, d)} m/s`, LN = Math.log;
const clockOf = (h) => `${String(h).padStart(2, "0")}:00`, hoursOf = range(0, 23, 1), hourTicks = [0, 6, 12, 18].map((h) => [h, clockOf(h)]);
// the integral of the correction for heat, as geophysix has it
const psi = (s) => { if (s >= 0) return -5 * s; const q = (1 - 16 * s) ** 0.25; return 2 * LN((1 + q) / 2) + LN((1 + q * q) / 2) - 2 * Math.atan(q) + Math.PI / 2; };
// curves against height, which goes up. o: z, zrows [[height, words]], x: [low, high], xticks, xlab, ylab, log, lines: () => [{v, colour, dash, lo, hi}], tell: (i) => [...], keys, first, more: (f, W, H) => svg
function tower(box, alt, o) {
  const a = o.log ? lg : (v) => v, Z = o.z.map(a), id = "t" + Math.random().toString(36).slice(2, 8); let i = o.first ?? 0, f;
  const p = plot(box, alt, (W) => { const H = o.height || 300; f = frame(W, H, o.x, o.y ? o.y.map(a) : [Z[0], Z.at(-1)], { yticks: [], left: o.left || 46, top: 26, xticks: o.xticks, x: o.xlab, y: o.ylab || "height, m" }); const py = Z.map(f.Y);
    const one = (l) => { const at = Z.map((_, k) => k).filter((k) => l.v[k] != null), ys = at.map((k) => py[k]), q = (v) => at.map((k) => f.X(v[k])); return (l.lo ? `<path d="${path([...q(l.lo), ...q(l.hi).reverse()], [...ys, ...[...ys].reverse()])}Z" fill="var(--${l.colour})" opacity="0.14"/>` : "") + line(path(q(l.v), ys), l.colour, 2.3, l.dash ? 'stroke-dasharray="5 4"' : "") + (l.v[i] == null ? "" : dot(f.X(l.v[i]), py[i], l.colour, 4)); };
    return [H, f.s + rules(f, W, o.zrows.map(([v, w]) => [a(v), w])) + `<line x1="${f.L}" x2="${W - f.R}" y1="${py[i]}" y2="${py[i]}" stroke="var(--muted)" stroke-dasharray="4 3"/>` + boxed(id, f, W, H, (o.more ? o.more(f, W, H) : "") + o.lines().map(one).join(""))]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(i)); };
  hover(p.svg, (_, y) => { i = nearest(Z, f.up(y)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, Z.length - 1); go(); }); go(); return go;
}
// points over two axes in powers of ten, with a pointer. o: points [[x, y]], range: [low, high], ticks, colour, xlab, ylab, tell
function cloud(box, alt, o) {
  let i = o.first || 0, f; const P = o.points, [a, b] = o.range.map(lg);
  const p = plot(box, alt, (W) => { const H = 310; f = frame(W, H, [a, b], [a, b], { yticks: [], left: 46, xticks: shown(o.ticks), x: o.xlab, y: o.ylab }); const edge = [1, -1].map((s) => line(path([f.X(a), f.X(b)], [f.Y(a + s * lg(o.times)), f.Y(b + s * lg(o.times))]), "muted", 1, 'stroke-dasharray="3 4"')).join(""), id = "q" + Math.random().toString(36).slice(2, 8), xy = ([x, y]) => [f.X(lg(x)), f.Y(lg(y))];
    return [H, f.s + rules(f, W, shown(o.ticks)) + boxed(id, f, W, H, line(path([f.X(a), f.X(b)], [f.Y(a), f.Y(b)]), "ink", 1.6, 'stroke-dasharray="5 4"') + edge + P.map((q) => { const [x, y] = xy(q); return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.6" fill="var(--${o.colour})" opacity="0.5"/>`; }).join("") + dot(...xy(P[i]), "ink", 4.5))]; });
  key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(P[i])); };
  hover(p.svg, (x, y) => { let best = Infinity; P.forEach((q, k) => { const d = Math.hypot(f.X(lg(q[0])) - x, f.Y(lg(q[1])) - y); if (d < best) { best = d; i = k; } }); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go();
}

// ---- what the figures of chapter 3 share: the widths of a plume, and points over two axes
const RURAL = DATA.rural;   // plumax's table of Briggs' curves
const wideOf = (m, x) => { const [a, b, c] = RURAL[m]; return a * x * (1 + b * x) ** c; }, tallOf = (m, x) => { const [, , , a, b, c] = RURAL[m]; return a * x * (1 + b * x) ** c; };
const bellOf = (v, s) => Math.exp(-0.5 * (v / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
const KG = 1 / 3600, PPM = 1e6 / 0.665, PPMM = PPM;   // kg/h in kg/s; kg/m3 of methane in parts per million; kg/m2 in ppm m
// many thin lines or dots over two axes. o: x: [low, high], y, xlog, ylog, xticks, yticks (values, or [value, words]), draw: (X, Y) => svg, height, xlab, ylab, top
function sheet(box, alt, o) {
  const ax = o.xlog ? lg : (v) => v, ay = o.ylog ? lg : (v) => v, id = "s" + Math.random().toString(36).slice(2, 8), held = {};
  const marks = (t, a) => t.map((v) => (Array.isArray(v) ? [a(v[0]), v[1] ?? short(v[0])] : [a(v), short(v)]));
  const p = plot(box, alt, (W) => { const H = o.height || 290, f = frame(W, H, o.x.map(ax), o.y.map(ay), { yticks: [], left: o.left || 44, xticks: marks(o.xticks, ax), x: o.xlab, y: o.ylab }); held.f = f; const X = (v) => f.X(ax(v)), Y = (v) => f.Y(ay(v)); held.X = X; held.Y = Y; return [H, f.s + rules(f, W, marks(o.yticks, ay)) + boxed(id, f, W, H, o.draw(X, Y))]; });
  return { ...p, held };
}
// the point that is closest to the pointer, also by the arrow keys
function pointing(p, points, act) {
  let i = 0; hover(p.svg, (x, y) => { let best = Infinity; points().forEach(([a, b], k) => { const d = Math.hypot(p.held.X(a) - x, p.held.Y(b) - y); if (d < best) { best = d; i = k; } }); act(i); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, points().length - 1); act(i); });
}

// ---- tutorial 4.1: one puff, then many
const D = DATA, Q = D.station.rate, LETTERS = { B: "B, sunny", C: "C, mixed", D: "D, cloudy", F: "F, clear night" }, KEYS = Object.keys(LETTERS);
// gas at the ground on the line of a puff of m kg, in parts per million
const puffGas = (l, m, mid, x) => { const s = wideOf(l, mid), h = tallOf(l, mid); return (PPM * 2 * m * Math.exp(-0.5 * ((x - mid) / s) ** 2)) / ((2 * Math.PI) ** 1.5 * s * s * h); };
const plumeGas = (l, u, x) => (PPM * Q * KG) / (Math.PI * u * wideOf(l, x) * tallOf(l, x));
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const metres = (a, b, s) => range(a, b, s).map((v) => [v, num(v, 0)]);

// ---- one puff from above, and what a nose on the ground reads
function puff(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), R = 41, C = 120, size = 10, t0 = 60; let l = "D";
  const T = slider(tools, "since it was let go", 10, 360, 5, 60, (v) => `${v} s`), U = slider(tools, "wind", 1, 8, 0.5, D.station.wind, (v) => `${num(v, 1)} m/s`), m = Q * KG * 10, mid = () => T.value * U.value;
  const gas = (i) => { const c = (i % C) * size + 5, r = (Math.floor(i / C) - 20) * size; return puffGas(l, m, mid(), c) * Math.exp(-0.5 * (r / wideOf(l, mid())) ** 2); }; let hit = null;
  const go = scene(host, alt, R, C, (i) => Math.sqrt(gas(i)), () => Math.sqrt(puffGas(l, m, t0 * D.station.wind, t0 * D.station.wind)), () => [], (r, c) => { hit = r * C + c; tell(); }); key(host, [["f1", "gas at the ground, seen from above; the leak is at the left edge", "dot"]]); const out = quiet(host);
  const tell = () => { say(out, `After ${T.value} s the puff is ${num(mid(), 0)} m away. It is `, [`${num(wideOf(l, mid()), 0)} m wide and ${num(tallOf(l, mid()), 0)} m tall`], ` (σ), and holds ${num(m, 1)} kg, as it did at the start. In its middle there are ${short(puffGas(l, m, mid(), mid()))} ppm.`); if (hit != null) out.append(` Under your finger: ${short(gas(hit))} ppm.`); };
  sliding([T, U], () => { go(); tell(); }); pick(tools, KEYS.map((k) => LETTERS[k]), 2, (k) => { l = KEYS[k]; go(); tell(); });
}

// ---- a row of puffs against the formula of the plume
function row(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), x = range(20, 1000, 5); let l = "D", go;
  const S = slider(tools, "a puff every", 1, 120, 1, 60, (v) => `${v} s`), P = slider(tools, "seconds later", 0, 1, 0.05, 0.5, (v) => `${num(v * S.value, 0)}`), u = D.station.wind;
  const places = () => range(0, Math.ceil(2200 / (u * S.value)), 1).map((k) => (k + P.value) * u * S.value).filter((v) => v > 1), sum = (v) => places().reduce((a, c) => a + puffGas(l, Q * KG * S.value, c, v), 0);
  const draw = () => { const all = x.map(sum), one = places().filter((c) => c < 1100), full = x.map((v) => plumeGas(l, u, v)); return [...one.slice(0, 60).map((c) => ({ y: x.map((v, i) => puffGas(l, Q * KG * S.value, c, v) / full[i]), colour: "f4", width: 1.1 })), { y: x.map(() => 1), colour: "ink", dash: true }, { y: all.map((v, i) => v / full[i]), colour: "f1" }]; };
  go = curves(host, alt, { x, first: nearest(x, 300), ticks: metres(0, 1000, 250), xlab: "metres downwind", ylab: "gas on the ground, over the plume's formula", y: [0, 3.3], rows: [0, 1, 2, 3].map((v) => [v, num(v, 0)]), lines: draw, keys: [["f4", "each puff"], ["f1", "all puffs together"], ["ink", "the plume's formula"]], tell: (i) => { const g = (u * S.value) / wideOf(l, x[i]); return [`${x[i]} m downwind the puffs are `, [`${num(g, 1)} widths apart`], `. All together they give ${num(sum(x[i]) / plumeGas(l, u, x[i]), 2)} times the plume's formula.`]; } });
  sliding([S, P], () => { P.put(); go(); }); pick(tools, KEYS.map((k) => LETTERS[k]), 2, (k) => { l = KEYS[k]; go(); });
}

// ---- how much a row swings, against the gap in widths
function gap(box, alt) {
  const g = range(0.8, 4, 0.02), wave = (v) => 2 * Math.exp((-2 * Math.PI ** 2) / (v * v)), dots = D.tried.filter(([a, b]) => a > 0.8 && a < 4 && b > 1e-5), tint = { B: "f1", D: "f3", F: "f4" };
  curves(box, alt, { x: g, first: nearest(g, 2), ticks: [1, 1.5, 2, 2.5, 3, 4].map((v) => [v, short(v)]), xlab: "gap between two puffs, in widths σₓ", ylab: "the gas swings by", y: [-4, 0.3], rows: [-4, -3, -2, -1, 0].map((e) => [e, pc(10 ** e, Math.max(0, -e - 2))]), lines: () => [{ y: g.map((v) => lg(wave(v))), colour: "ink" }], more: (f) => dots.map(([a, b, l]) => dot(f.X(a), f.Y(lg(b)), tint[l], 4)).join(""), keys: [["ink", "puffs that stay equally wide"], ["f1", "B, growing puffs", "dot"], ["f3", "D", "dot"], ["f4", "F", "dot"]], tell: (i) => [`Puffs that are ${num(g[i], 1)} widths apart: the gas swings by `, [`± ${pc(wave(g[i]), wave(g[i]) < 0.01 ? 2 : wave(g[i]) < 0.1 ? 1 : 0)}`], " around its mean while the row goes by."] });
}

// ---- seconds between two puffs
function often(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), x = range(0, 60, 1).map((k) => 20 * 250 ** (k / 60)), U = slider(tools, "wind", 1, 10, 0.5, D.station.wind, (v) => `${num(v, 1)} m/s`), tint = { B: "f1", D: "f3", F: "f4" }, every = (l, v) => (D.rule * wideOf(l, v)) / U.value;
  const go = curves(host, alt, { x, log: true, first: nearest(x, 100), ticks: [[20], [100], [500], [2000]], xlab: "metres downwind, from where the row must be smooth", ylab: "seconds between two puffs, at most", y: [-0.7, 3.2], rows: [0, 1, 2, 3].map((e) => [e, short(10 ** e)]), lines: () => Object.keys(tint).map((l) => ({ y: x.map((v) => lg(every(l, v))), colour: tint[l] })), keys: Object.keys(tint).map((l) => [tint[l], LETTERS[l]]), tell: (i) => [`For a smooth row from ${about(x[i])} m on, in ${num(U.value, 1)} m/s, let a puff go every `, [`${short(Number(every("D", x[i]).toPrecision(2)))} s`], ` with the letter D. With B ${short(Number(every("B", x[i]).toPrecision(2)))} s will do, with F it takes ${short(Number(every("F", x[i]).toPrecision(2)))} s.`] });
  sliding([U], go);
}

// ---- the gas arrives
function front(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), t = range(0, 1400, 10), far = [300, 1000, 3000], tint = ["f1", "f3", "f4"], u = D.station.wind; let l = "D", held = {};
  const grow = (v) => { const s = 0.1 * wideOf(l, v), n = Math.ceil((v * 1.9) / s), cum = [0]; for (let k = 1; k <= n; k++) cum.push(cum[k - 1] + puffGas(l, (Q * KG * s) / u, k * s, v)); return t.map((q) => between(range(0, n, 1).map((k) => (k * s) / u), cum, q) / cum[n]); };
  const now = () => (held[l] ??= far.map(grow));
  const go = curves(host, alt, { x: t, first: nearest(t, 330), ticks: [0, 300, 600, 900, 1200].map((v) => [v, num(v / 60, 0)]), xlab: "minutes since the leak began", ylab: "gas, share of the steady plume", y: [0, 1.05], rows: shareRows, lines: () => now().map((y, k) => ({ y, colour: tint[k] })), keys: far.map((v, k) => [tint[k], `${count(v)} m downwind`]), tell: (i) => [`${num(t[i] / 60, 1)} minutes after the start, `, [`${pc(now()[1][i], 0)} of the steady gas`], ` has come to 1 km. At 300 m it is ${pc(now()[0][i], 0)}, at 3 km ${pc(now()[2][i], 0)}.`] });
  pick(tools, KEYS.map((k) => LETTERS[k]), 2, (k) => { l = KEYS[k]; go(); });
}

// ---- the width of a real plume in one picture
function ribbon(box, alt) {
  const x = D.bins, W = D.ribbon;
  views(box, D.clocks, 0, W.map((w, k) => (h) => curves(h, alt, { x, first: 3, ticks: metres(0, 1000, 250).slice(1), xlab: "metres downwind", ylab: "width of the plume, m (σ)", y: [0, 180], rows: metres(0, 150, 50), lines: () => [{ y: x.map((v) => wideOf("B", v)), colour: "f4" }, { y: x.map((v) => wideOf("D", v)), colour: "f3" }, { y: D.masked[k], colour: "f3", dash: true }, { y: w.map((q) => q[1]), lo: w.map((q) => q[0]), hi: w.map((q) => q[2]), colour: "f1", dots: true }], keys: [["f1", "one picture, and 8 of 10 of its rows"], ["f3", "the curve for D; dashed: as the camera would show it"], ["f4", "the curve for B"]], tell: (i) => [`${num(x[i] - 75, 0)} to ${num(x[i] + 75, 0)} m downwind the ribbon is `, [`${num(w[i][1], 0)} m wide`], `. The curves say ${num(wideOf("D", x[i]), 0)} m for D, of which the camera would show ${num(D.masked[k][i], 0)} m, and ${num(wideOf("B", x[i]), 0)} m for B.`] })));
}

const FIGURES = { puff, row, gap, often, front, ribbon };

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
