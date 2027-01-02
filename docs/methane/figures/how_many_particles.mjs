// The figures of 'ftm_how_many_particles.md': written by geobench's reports/ftm-particles/draw.py.
const DATA = JSON.parse(`{"station":{"rate":1500.0,"wind":3.0,"height":5.0},"ppm":1504000.0,"gusts":{"size":[0.5,0.5,0.3],"memory":[50.0,50.0,20.0]},"pixel":30.0,"film":660.0,"usual":5000,"sizes":[0.5,0.75,1.0,1.5,2.0,3.0,4.0,6.0,8.0],"targets":[{"x":100.0,"scatter":{"nose":3.249,"steps":1.897,"bodies":3.262,"pixel":0.6797,"moment":9.84,"strip":0.1738,"puff":0.03205},"box":{"off":[-0.006036,-0.01351,-0.02385,-0.05858,-0.1024,-0.2094,-0.3281,-0.545,-0.697],"scatter":[6.85,4.342,3.172,2.169,1.586,0.9119,0.5438,0.1987,0.07952]},"bell":{"off":[-0.00602,-0.01343,-0.02361,-0.05148,-0.08771,-0.1766,-0.2743,-0.4557,-0.5955],"scatter":[6.634,4.334,3.254,2.281,1.758,1.116,0.7395,0.3523,0.1828]},"tenth":{"nose":1067.0,"wide":716.3,"width":15.0,"puff":0.1027}},{"x":300.0,"scatter":{"nose":7.121,"steps":3.982,"bodies":6.796,"pixel":1.48,"moment":14.62,"strip":0.1728,"puff":1.289},"box":{"off":[-0.001245,-0.002798,-0.004966,-0.01325,-0.02385,-0.05163,-0.08723,-0.1765,-0.2799],"scatter":[14.31,9.427,7.086,5.049,3.907,2.635,1.922,1.13,0.6967]},"bell":{"off":[-0.001244,-0.002795,-0.004958,-0.01109,-0.01954,-0.0429,-0.07379,-0.1519,-0.2413],"scatter":[14.06,9.356,7.154,5.2,4.162,2.901,2.154,1.316,0.8643]},"tenth":{"nose":5034.0,"wide":946.6,"width":30.0,"puff":166.1}},{"x":1000.0,"scatter":{"nose":14.69,"steps":8.297,"bodies":14.22,"pixel":2.432,"moment":21.61,"strip":0.1724,"puff":3.038},"box":{"off":[-0.0002908,-0.0006541,-0.001162,-0.003193,-0.005796,-0.01269,-0.02178,-0.04619,-0.07812],"scatter":[31.7,19.93,14.68,10.31,8.183,5.75,4.372,2.923,2.117]},"bell":{"off":[-0.0002907,-0.0006539,-0.001162,-0.002611,-0.004632,-0.01036,-0.01827,-0.0402,-0.06929],"scatter":[32.75,20.63,15.36,10.93,8.753,6.231,4.769,3.165,2.306]},"tenth":{"nose":21540.0,"wide":1086.0,"width":60.0,"puff":922.7}}]}`);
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

// ---- what the figures of chapter 5 share: random gusts, and how wide a cloud gets in them
const normals = (seed) => { let a = seed >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; const n = () => Math.sqrt(-2 * LN(1 - u())) * Math.cos(2 * Math.PI * u()); n.even = u; return n; };
const spread = (t, s, m) => s * Math.sqrt(2 * m * m * (t / m < 1e-3 ? (t / m) ** 2 / 2 : t / m - 1 + Math.exp(-t / m)));   // Taylor 1921
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const metres = (a, b, s) => range(a, b, s).map((v) => [v, num(v, 0)]), times = (v) => (v < 10 ? num(v, 1) : num(v, 0));

// ---- tutorial 5.3: counting particles
const D = DATA, S = D.gusts, U = D.station.wind, KGS = D.station.rate / 3600, AT = D.targets.map((t) => t.x), WHERE = AT.map((v) => `${count(v)} m`), TINT = { nose: "f1", pixel: "f4", strip: "f3", puff: "f2" };
const WORDS = { nose: "a nose: a box of 10 × 10 × 4 m", pixel: "a satellite's pixel of 30 m", strip: "all gas in a strip of 30 m" };
const howOff = (v) => (v >= 1 ? `a factor of ${num(1 + v, 1)}` : `± ${pc(v, v < 0.1 ? 1 : 0)}`), shares = [0.001, 0.01, 0.1, 1, 10].map((v) => [lg(v), v < 1 ? pc(v, v < 0.01 ? 1 : 0) : `× ${v}`]);

// ---- a run seen from above, with few particles and with many
function crowd(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), R = 21, C = 60, size = D.pixel, last = D.film; let seed = 4, way = 0, V, hit = null;
  const N = slider(tools, "particles", 1, 4, 0.25, 2.5, (v) => count(Number((10 ** v).toPrecision(2))));
  // gas in kg/m2. One moment: particles that left at any time are each somewhere by now.
  // Time spent: each is followed all the way, and every step of it counts
  const run = () => { const many = Number((10 ** N.value).toPrecision(2)), r = normals(seed * 104729), out = new Float32Array(R * C), per = 1 / (size * size); const put = (x, y, gas) => { const c = Math.floor(x / size), q = Math.floor(y / size + R / 2); if (c >= 0 && c < C && q >= 0 && q < R) out[q * C + c] += gas * per; };
    if (way === 0) for (let k = 0; k < many; k++) { const t = last * r.even(); put(U * t + spread(t, S.size[0], S.memory[0]) * r(), spread(t, S.size[1], S.memory[1]) * r(), (KGS * last) / many); }
    else { const step = 3, keep = S.memory.map((m) => Math.exp(-step / m)), kick = S.size.map((v, i) => v * Math.sqrt(1 - keep[i] ** 2)); for (let k = 0; k < many; k++) { let x = 0, y = 0, u = S.size[0] * r(), v = S.size[1] * r(); for (let t = 0; t < last; t += step) { const a = keep[0] * u + kick[0] * r(), b = keep[1] * v + kick[1] * r(); x += step * (U + (u + a) / 2); y += (step * (v + b)) / 2; u = a; v = b; put(x, y, (KGS * step) / many); } } }
    return out; };
  const phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), p = (Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
  const exact = () => { const out = new Float32Array(R * C), step = 2; for (let t = step / 2; t < last; t += step) { const a = spread(t, S.size[0], S.memory[0]), b = spread(t, S.size[1], S.memory[1]), fx = range(0, C, 1).map((c) => phi((c * size - U * t) / a)), fy = range(0, R, 1).map((q) => phi(((q - R / 2) * size) / b)); for (let q = 0; q < R; q++) { const w = (fy[q + 1] - fy[q]) * KGS * step / (size * size); if (w > 1e-12) for (let c = 0; c < C; c++) out[q * C + c] += w * (fx[c + 1] - fx[c]); } } return out; };
  const truth = exact(); V = run(); const full = 2500;
  const go = scene(host, alt, R, C, (i) => Math.sqrt(D.ppm * (way === 2 ? truth : V)[i]), () => Math.sqrt(full), () => [], (r, c) => { hit = r * C + c; tell(); }); key(host, [["f1", "methane, seen from above; the leak is at the left edge", "dot"]]); const out = quiet(host);
  const tell = () => { let a = 0, b = 0; for (let c = 30; c < 37; c++) { const i = 10 * C + c; a += (V[i] / truth[i] - 1) ** 2; b++; } const off = Math.sqrt(a / b); say(out, way === 2 ? "The endless crowd, from the formula." : `${count(Number((10 ** N.value).toPrecision(2)))} particles: the pixels on the axis around 1 km are off by `, ...(way === 2 ? [] : [[howOff(off).replace("± ", "")], " of their true gas."])); if (hit != null) out.append(` Under your finger: ${short(Math.round(D.ppm * (way === 2 ? truth : V)[hit]))} ppm·m.`); };
  sliding([N], () => { V = run(); go(); tell(); }); pick(tools, ["one moment", "all the time spent", "endless particles"], 0, (k) => { way = k; if (k < 2) V = run(); go(); tell(); }); pick(tools, ["this run", "another run"], 0, (k) => { seed = k + 4; if (way < 2) V = run(); go(); tell(); });
}

// ---- the error against the number of particles
function price(box, alt) {
  const n = range(1, 6, 0.1).map((e) => 10 ** e);
  views(box, WHERE, 1, D.targets.map((T) => (h) => curves(h, alt, { x: n, log: true, first: nearest(n, D.usual), ticks: [10, 1e3, 1e5].map((v) => [v, count(v)]), xlab: "particles", ylab: "counting noise, share of the gas", y: [-3.2, 1.2], rows: shares, lines: () => Object.keys(WORDS).map((k) => ({ y: n.map((v) => lg(T.scatter[k] / Math.sqrt(v))), colour: TINT[k] })), keys: Object.keys(WORDS).map((k) => [TINT[k], WORDS[k]]), tell: (i) => { const v = Number(n[i].toPrecision(2)), e = (k) => T.scatter[k] / Math.sqrt(v); return [`${count(v)} particles, ${count(T.x)} m downwind: the nose is off by `, [howOff(e("nose"))], `, the pixel by ${howOff(e("pixel"))} and the strip by ${howOff(e("strip"))}.`]; } })));
}

// ---- wider boxes: less noise, more blur
function size(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), z = D.sizes, kinds = ["box", "bell"]; let a = 2, n = 1, kind = 0, go; const N = [1000, 10000, 100000];
  const parts = () => { const T = D.targets[a][kinds[kind]], noise = T.scatter.map((v) => v / Math.sqrt(N[n])), blur = T.off.map(Math.abs); return { noise, blur, all: noise.map((v, i) => Math.hypot(v, blur[i])) }; };
  go = curves(host, alt, { x: z, log: true, first: z.indexOf(1), ticks: [0.5, 1, 2, 4, 8].map((v) => [v, `${num(10 * v, 0)}`]), xlab: "width of the box, m", ylab: "error, share of the gas", y: [-3, 0.5], rows: shares.slice(0, 4), lines: () => { const p = parts(); return [{ y: p.noise.map(lg), colour: "f4", dash: true }, { y: p.blur.map(lg), colour: "f3", dash: true }, { y: p.all.map(lg), colour: "f1" }]; }, keys: [["f1", "both"], ["f4", "noise: too few in the box"], ["f3", "blur: the box is too wide"]], tell: (i) => { const p = parts(), b = p.all.indexOf(Math.min(...p.all)); return [`${num(10 * z[i], 0)} m wide: noise ${pc(p.noise[i], 1)}, blur ${pc(p.blur[i], 1)}, together `, [pc(p.all[i], 1)], `. Best of these sizes: ${num(10 * z[b], 0)} m, with ${pc(p.all[b], 1)}.`]; } });
  pick(tools, WHERE, a, (k) => { a = k; go(); }); pick(tools, N.map((v) => `${count(v)} particles`), n, (k) => { n = k; go(); }); pick(tools, ["boxes", "bells as wide"], 0, (k) => { kind = k; go(); });
}

// ---- how many particles for an error of a tenth
function needs(box, alt) {
  const ways = { nose: "count in the nose's box", wide: "count in the best wider box", puff: "every particle a small puff" }, tint = { nose: "f1", wide: "f3", puff: "f2" };
  views(box, WHERE.slice(1), 1, D.targets.slice(1).map((T) => (h) => rowsOf(h, alt, Object.keys(ways).map((k) => ({ words: ways[k], half: lg(T.tenth[k]), likely: [lg(T.tenth[k]), lg(T.tenth[k])], colour: tint[k], n: T.tenth[k] })), { first: 0, x: [1.5, 4.8], ticks: [100, 1000, 10000].map((v) => [lg(v), count(v)]), xlab: "particles for an error of 10 %", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [`${about(Number(r.n.toPrecision(2)))} particles`], ` for an error of 10 % at the nose, ${count(T.x)} m downwind.`] })));
}

const FIGURES = { crowd, price, size, needs };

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
