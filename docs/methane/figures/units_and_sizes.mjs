// The figures of 'ftm_units_and_sizes.md': written by geobench's reports/ftm-once-through/draw.py.
const DATA = JSON.parse(`{"unit":6.785e-07,"air":356700.0,"background":0.01087,"one_ppm_m":0.1186,"volumes":{"normal cubic metre":0.7157,"standard cubic metre":0.6785,"standard cubic foot":0.01918},"year":{"over":[0.8142,0.8286,0.8763,0.9366,0.9588],"middle":[20.25,905.6]},"views":{"rows":[{"way":50,"nose":1056.0,"column":13640.0,"whole":1618.0,"pixels":{"TROPOMI":1.325,"MethaneSAT":56.94,"EMIT":269.7,"Tanager-1":538.9,"GHGSat":645.1}},{"way":100,"nose":649.4,"column":6839.0,"whole":810.9,"pixels":{"TROPOMI":1.346,"MethaneSAT":75.34,"EMIT":269.5,"Tanager-1":506.4,"GHGSat":571.6}},{"way":200,"nose":230.9,"column":3437.0,"whole":407.4,"pixels":{"TROPOMI":1.388,"MethaneSAT":77.13,"EMIT":253.6,"Tanager-1":354.2,"GHGSat":369.1}},{"way":300,"nose":115.7,"column":2302.0,"whole":273.0,"pixels":{"TROPOMI":1.43,"MethaneSAT":77.12,"EMIT":214.6,"Tanager-1":255.9,"GHGSat":260.9}},{"way":500,"nose":47.79,"column":1395.0,"whole":165.4,"pixels":{"TROPOMI":1.514,"MethaneSAT":76.42,"EMIT":150.5,"Tanager-1":161.4,"GHGSat":162.6}},{"way":700,"nose":26.93,"column":1006.0,"whole":119.2,"pixels":{"TROPOMI":1.598,"MethaneSAT":72.96,"EMIT":113.5,"Tanager-1":117.7,"GHGSat":118.2}},{"way":1000,"nose":14.87,"column":713.8,"whole":84.62,"pixels":{"TROPOMI":1.724,"MethaneSAT":64.1,"EMIT":82.51,"Tanager-1":84.09,"GHGSat":84.25}},{"way":1500,"nose":7.734,"column":486.5,"whole":57.68,"pixels":{"TROPOMI":1.934,"MethaneSAT":50.28,"EMIT":57.01,"Tanager-1":57.51,"GHGSat":57.56}},{"way":2000,"nose":4.938,"column":372.8,"whole":44.19,"pixels":{"TROPOMI":2.144,"MethaneSAT":40.69,"EMIT":43.89,"Tanager-1":44.12,"GHGSat":44.14}},{"way":3000,"nose":2.683,"column":258.6,"whole":30.67,"pixels":{"TROPOMI":2.565,"MethaneSAT":29.45,"EMIT":30.56,"Tanager-1":30.64,"GHGSat":30.65}},{"way":5000,"nose":1.291,"column":166.7,"whole":19.76,"pixels":{"TROPOMI":2.608,"MethaneSAT":19.43,"EMIT":19.74,"Tanager-1":19.76,"GHGSat":19.76}}],"pixels":{"TROPOMI":{"side":6205.0,"ppb":2.608},"MethaneSAT":{"side":209.8,"ppb":77.13},"EMIT":{"side":60.0,"ppb":269.7},"Tanager-1":{"side":30.0,"ppb":539.3},"GHGSat":{"side":25.0,"ppb":647.2}}},"ladder":[{"name":"a gas stove that is off","amount":57.9,"unit":"mg/h","source":"lebel2022","rate":5.79e-05},{"name":"a dairy cow","amount":138.0,"unit":"kg/year","source":"ipcc2019","rate":0.01574},{"name":"a valve controller","amount":8.8,"unit":"scf/h","source":"epa2024","rate":0.1586},{"name":"a mean compressor station","amount":670.0,"unit":"t/year","source":"zimmerle2015","rate":76.43},{"name":"a super-emitter by law","amount":100.0,"unit":"kg/h","source":"epa_super","rate":100.0},{"name":"our compressor station","amount":1000.0,"unit":"kg/h","source":"page","rate":1000.0},{"name":"the Aliso Canyon blowout","amount":60.0,"unit":"t/h","source":"conley2016","rate":60000.0}],"limits":{"TROPOMI":[16150.0,16150.0],"MethaneSAT":[716.7,1092.0],"EMIT":[390.5,1171.0],"Tanager-1":[91.77,181.6],"GHGSat":[87.86,123.7]},"meter":{"count":32,"share":0.9397,"ends":[0.9375,0.9448]},"warming":{"over 100 years":29.8,"over 20 years":82.5},"carbon":0.7487,"short_ton":0.9072,"near":{"pressure":1013.0,"temperature":288.1},"wind":3.0,"days":365.2,"ground_ppb":1900.0}`);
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
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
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

// ---- what the figures of chapter 19 share: a picture of gas with lines drawn over it, and points with a pointer
const KM = 1000 / 39.2;   // pixels in a kilometre
const kgh = (v) => `${about(v)} kg/h`, kg = (v) => `${v < 10 ? num(v, 1) : about(v)} kg`, times = (v) => num(v, 2);
const bits = (s) => Uint8Array.from(s, (c) => +c);
// the outline of a mask, in pixels
const outline = (m, rows, columns, colour = "ink", w = 0.7) => { let d = ""; const on = (r, c) => r >= 0 && c >= 0 && r < rows && c < columns && m[r * columns + c]; for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) if (on(r, c)) { if (!on(r - 1, c)) d += `M${c},${r}h1`; if (!on(r + 1, c)) d += `M${c},${r + 1}h1`; if (!on(r, c - 1)) d += `M${c},${r}v1`; if (!on(r, c + 1)) d += `M${c + 1},${r}v1`; } return `<path d="${d}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linecap="square"/>`; };
const stroke = (x1, y1, x2, y2, colour = "ink", w = 1, more = "") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--${colour})" stroke-width="${w}" ${more}/>`;
const label = (x, y, s, anchor = "middle") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="ink" style="font-size:5px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:1px">${s}</text>`;
const leak = (r, c) => `<circle cx="${c + 0.5}" cy="${r + 0.5}" r="2.4" fill="none" stroke="var(--ink)" stroke-width="0.9"/>`;
const ruler = (rows) => stroke(4, rows - 4, 4 + KM, rows - 4, "ink", 1.2) + label(4 + KM / 2, rows - 6, "1 km");
// a picture of readings, orange for gas and blue for less than none; `over()` is drawn on top, in pixels
function sheet(box, alt, rows, columns, value, full, over, point) {
  const host = make("div", box), go = scene(host, alt, rows, columns, value, () => full, () => [], point || (() => {})), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); host.lastChild.append(svg);
  svg.setAttribute("viewBox", `0 0 ${columns} ${rows}`); svg.setAttribute("aria-hidden", "true"); Object.assign(svg.style, { position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none", overflow: "hidden" });
  return () => { go(); svg.innerHTML = over(); };
}
// points over two axes. o: points [{x, y, colour}], logx, logy, x: [low, high], y, xticks [[v, words]], yticks, xlab, ylab, lines: () => [[xs, ys, colour, dash]], tell: (p) => [...], first
function dots(box, alt, o) {
  const a = o.logx ? lg : (v) => v, b = o.logy ? lg : (v) => v, id = "d" + Math.random().toString(36).slice(2, 8); let i = o.first || 0, f;
  const p = plot(box, alt, (W) => { const H = o.height || 290; f = frame(W, H, o.x.map(a), o.y.map(b), { yticks: [], left: 46, xticks: o.xticks.map(([v, w]) => [a(v), w]), x: o.xlab, y: o.ylab }); const P = o.points();
    return [H, f.s + rules(f, W, o.yticks.map(([v, w]) => [b(v), w])) + boxed(id, f, W, H, P.map((q) => `<circle cx="${f.X(a(q.x)).toFixed(1)}" cy="${f.Y(b(q.y)).toFixed(1)}" r="${o.r || 4}" fill="var(--${q.colour})" opacity="${o.opacity || 1}"/>`).join("") + o.lines().map(([xs, ys, c, dash]) => line(path(xs.map((v) => f.X(a(v))), ys.map((v) => f.Y(b(v)))), c, 2.3, dash ? 'stroke-dasharray="5 4"' : "")).join("") + dot(f.X(a(P[i].x)), f.Y(b(P[i].y)), "ink", 5) + (o.names ? P.map((q) => text(f.X(a(q.x)) + 8, f.Y(b(q.y)) + 4, q.name, "start", "ink")).join("") : ""))]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(o.points()[i], i)); };
  hover(p.svg, (x, y) => { const P = o.points(); let best = Infinity; P.forEach((q, k) => { const d = Math.hypot(f.X(a(q.x)) - x, f.Y(b(q.y)) - y); if (d < best) { best = d; i = k; } }); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, o.points().length - 1); go(); }); go(); return go;
}
// rows of a rate over the true one: 1 is right
const ratioRows = { x: [0, 4.2], ticks: [0, 1, 2, 3, 4].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "estimated leak over the true one" };
const ratio = (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": half of the answers are above ", [`${times(r.half)} times`], ` the true leak, and 8 of 10 lie between ${times(r.likely[0])} and ${times(r.likely[1])}.`];
const WORDS = { square: "square root of the area", longest: "longest way across", circle: "circle around the leak", lines: "lines across" }, INK = { square: "f4", longest: "f2", circle: "f1", lines: "f3" };

// ---- what the figures of chapter 1 share: short numbers, and bars
const round2 = (v) => (v === 0 ? 0 : Number(v.toPrecision(2)));
const said = (v) => (Math.abs(v) >= 1000 ? count(round2(v)) : String(round2(v)).replace("-", "−"));
// bars that grow along an axis in powers of ten, a row each: [words, value, colour, what it says at its end]
function bars(box, alt, o) {
  return plot(box, alt, (W) => { const rows = o.rows(), high = 42, H = rows.length * high + (o.ticks.length ? 48 : 12), f = frame(W, H, o.x, [0, rows.length], { yticks: [], left: 8, top: 6, xticks: o.ticks, x: o.xlab, y: " " });
    return [H, f.s + (o.under ? o.under(f, W, H) : "") + rows.map(([w, v, c, s], k) => { const y = 8 + k * high, x = clamp(f.X(v), f.X(o.x[0]) + 1, W - 8), out = x > W - 110; return text(8, y + 12, w, "start", "ink") + `<rect x="${f.X(o.x[0])}" y="${y + 18}" width="${x - f.X(o.x[0])}" height="14" fill="var(--${c})" opacity="0.85"/>` + (out ? `<text x="${W - 12}" y="${y + 12}" text-anchor="end" class="ink">${s}</text>` : text(x + 6, y + 30, s, "start", "ink")); }).join("")]; });
}

// ---- tutorial 1.2: one leak in every unit
const D = DATA, PPM = D.unit * 1e6;   // mg/m2, near sea level
const sizeOf = (r) => (r < 0.001 ? `${said(r * 1e6)} mg/h` : r < 1 ? `${said(r * 1000)} g/h` : r < 1e4 ? `${said(r)} kg/h` : `${said(r / 1000)} t/h`);

// ---- type a leak once, read it in the units of everybody
function convert(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "leak", -2, 5, 0.05, 3, (v) => sizeOf(10 ** v)), host = make("div", box); host.style.cssText = "display:grid;grid-template-columns:1fr auto;gap:0.3rem 1rem;margin:0.6rem 0"; const year = 24 * D.days, out = quiet(box);
  const rows = (r) => [["a worker at the valve", `${said(r / 60 * 1000)} g a minute`], ["a US gas engineer", `${said(r / D.volumes["standard cubic foot"])} scf an hour`], ["a European one", `${said(r / D.volumes["normal cubic metre"])} normal m³ an hour`], ["a national inventory", `${said((r * year) / 1000)} t a year`], ["a climate report", `${said((r * year * D.warming["over 100 years"]) / 1000)} t of CO₂-equivalent a year`], ["a global modeller", `${said((r * year) / 1e9)} Tg a year`], ["a farmer", `${said(r / D.ladder.find((l) => l.name === "a dairy cow").rate)} cows`]];
  const go = () => { const r = 10 ** a.value; host.textContent = ""; for (const [w, v] of rows(r)) { make("span", host, "", w); const q = make("b", host, "", v); q.style.textAlign = "right"; } say(out, "The same ", [sizeOf(r)], ", for seven people."); }; sliding([a], go); go();
}

// ---- one plume, three ways to look at it
function sights(box, alt) {
  const V = D.views.rows, x = V.map((v) => v.way / 1000), B = D.ground_ppb, nose = V.map((v) => (v.nose * 1000) / B), whole = V.map((v) => v.whole / B), pix = ["GHGSat", "TROPOMI"].map((n) => V.map((v) => v.pixels[n] / B)), side = (n) => D.views.pixels[n].side, L = (v) => v.map(lg);
  curves(box, alt, { x, log: true, first: V.findIndex((v) => v.way === 1000), ticks: [[0.05], [0.1], [0.2], [0.5], [1], [2], [5]].map(([v]) => [v, String(v)]), xlab: "km downwind of the leak", ylab: "extra methane, over what's in the air anyway", y: [-3.2, 3], rows: [-3, -2, -1, 0, 1, 2].map((v) => [v, ["0.1 %", "1 %", "10 %", "1×", "10×", "100×"][v + 3]]), left: 52, lines: () => [{ y: L(nose), colour: "f1" }, { y: L(whole), colour: "f2" }, { y: L(pix[0]), colour: "f3", dash: true }, { y: L(pix[1]), colour: "f4", dash: true }], keys: [["f1", "a nose at 1.5 m"], ["f2", "the whole air above it"], ["f3", `a pixel of ${num(side("GHGSat"), 0)} m`], ["f4", `a pixel of ${num(side("TROPOMI") / 1000, 1)} km`]], tell: (i) => [`${V[i].way < 1000 ? `${V[i].way} m` : `${num(x[i], 1)} km`} downwind, in the middle of the plume: `, [`${said(V[i].nose)} ppm`], " for a nose, ", [`${said(V[i].column)} ppm m`], ` straight up, which is ${said(V[i].whole)} ppb of all the air above you.`] });
}

// ---- what a ppm m weighs
function weigh(box, alt) {
  const tools = make("div", box, "tools"), t = slider(tools, "temperature", -20, 45, 1, 15, (v) => `${num(v, 0)} °C`), p = slider(tools, "pressure", 600, 1030, 5, 1015, (v) => `${num(v, 0)} hPa`), host = make("div", box), out = quiet(box), of = () => (PPM * (p.value / D.near.pressure) * D.near.temperature) / (t.value + 273.15), places = { "sea level, 15 °C": [15, 1015], "Permian, a middling hour": [D.year.middle[0], D.year.middle[1]], "Permian, a hot afternoon": [35, D.year.middle[1]], "La Paz": [8, 650] };
  const g = bars(host, alt, { x: [0, 0.88], ticks: [0, 0.2, 0.4, 0.6, 0.8].map((v) => [v, num(v, 1)]), xlab: "mg of methane per m²", rows: () => [["the number in most handbooks", PPM, "f4", `${num(PPM, 3)} mg`], ["here", of(), "f1", `${num(of(), 3)} mg`]] });
  const go = () => { g.redraw(); const r = of() / PPM - 1; say(out, `1 ppm m weighs ${num(of(), 3)} mg/m² here. With the handbook's number a leak would come out `, [Math.abs(r) < 0.004 ? "right" : `${pc(Math.abs(1 / (1 + r) - 1), 0)} too ${r < 0 ? "high" : "low"}`], "."); }; sliding([t, p], go);
  pick(make("div", box, "tools"), Object.keys(places), 0, (k) => { const [a, b] = Object.values(places)[k]; t.input.value = a; p.input.value = b; t.put(); p.put(); go(); });
}

// ---- leaks from a stove to a blowout, and who sees them
function ladder(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), names = Object.keys(D.limits), out = quiet(box); let s = names.indexOf("GHGSat"), p; const mid = () => Math.sqrt(D.limits[names[s]][0] * D.limits[names[s]][1]), big = (r) => r.rate >= mid();
  p = bars(host, alt, { x: [-5, 5.3], ticks: [[-5, "10 mg"], [-3, "1 g"], [-1, "100 g"], [1, "10 kg"], [3, "1 t"], [5, "100 t"]], xlab: "methane an hour", rows: () => D.ladder.map((r) => [r.name, lg(r.rate), big(r) ? "f1" : "f4", sizeOf(r.rate)]), under: (f, W, H) => `<rect x="${f.X(lg(D.limits[names[s]][0]))}" width="${Math.max(2, f.X(lg(D.limits[names[s]][1])) - f.X(lg(D.limits[names[s]][0])))}" y="${f.T}" height="${H - f.T - f.B}" fill="var(--ink)" opacity="0.3"/>` });
  key(box, [["f1", "seen more often than not"], ["f4", "missed more often than not"], ["ink", "half of such leaks are seen"]]);
  pick(tools, names, s, (k) => { s = k; p.redraw(); const [a, b] = D.limits[names[s]]; say(out, `${names[s]} sees half of the leaks of `, [Math.round(a) === Math.round(b) ? sizeOf(a) : `${said(a)} to ${said(b)} kg/h`], `, in a wind of ${num(D.wind, 0)} m/s. That's ${said(mid() / D.ladder[1].rate)} cows on one spot.`); });
}

// ---- mix-ups that multiply
function traps(box, alt) {
  const V = D.volumes, T = [["normal m³ taken as standard m³", V["standard cubic metre"] / V["normal cubic metre"]], ["the gas taken as pure methane", 1 / D.meter.share], ["a handbook's ppm m in the Permian", 1 / D.year.over[2]], ["kg of carbon taken as kg of methane", D.carbon], ["short tons taken as tonnes", 1 / D.short_ton], ["100 years of warming taken as 20", D.warming["over 100 years"] / D.warming["over 20 years"]]];
  const on = T.map((_, i) => i < 3), host = make("div", box), tools = make("div", box, "group"), out = quiet(box), total = () => T.reduce((a, [, f], i) => a * (on[i] ? f : 1), 1);
  const p = bars(host, alt, { x: [0, 1.5], ticks: [0, 0.5, 1].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "what you report over the truth", rows: () => [["with the mix-ups below", total(), "f1", num(total(), 2)]], under: (f, W, H) => upright(f, H, f.X(1)) });
  const go = () => { p.redraw(); const n = on.filter(Boolean).length; say(out, n ? `${n} mix-up${n > 1 ? "s" : ""}: you report ` : "No mix-up: you report ", [`${num(total(), 2)} times`], " the truth."); };
  T.forEach(([w, f], i) => { const b = button(tools, `${w}: × ${num(f, 2)}`, () => { on[i] = !on[i]; b.setAttribute("aria-pressed", on[i]); go(); }); b.setAttribute("aria-pressed", on[i]); }); go();
}

const FIGURES = { convert, sights, weigh, ladder, traps };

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
