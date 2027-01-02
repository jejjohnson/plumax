// The figures of 'ftm_recharge.md': written by geobench's reports/ftm-memory/draw.py.
const DATA = JSON.parse(`{"site":{"counted":[{"name":"Production.Unit","pauses":48,"shape":0.7318,"scale":14.66,"ends":[0.6339,0.8735],"mean":17.73,"gain":5.068},{"name":"Wellheads1","pauses":97,"shape":0.647,"scale":6.689,"ends":[0.5858,0.7249],"mean":9.174,"gain":18.75},{"name":"Wellheads2","pauses":16,"shape":1.206,"scale":57.42,"ends":[0.8875,2.096],"mean":55.21,"gain":-4.31},{"name":"Separator","pauses":52,"shape":0.6961,"scale":13.7,"ends":[0.614,0.8358],"mean":17.09,"gain":5.937},{"name":"Tanks","pauses":89,"shape":0.5611,"scale":5.343,"ends":[0.5074,0.6427],"mean":9.698,"gain":46.1}],"joined":[{"name":"Production.Unit","pauses":44,"shape":0.8048,"scale":15.7,"ends":[0.7178,0.9582],"mean":17.84,"gain":2.184},{"name":"Wellheads1","pauses":78,"shape":0.7915,"scale":9.221,"ends":[0.7054,0.9068],"mean":10.54,"gain":3.483},{"name":"Wellheads2","pauses":16,"shape":1.148,"scale":52.58,"ends":[0.8016,1.945],"mean":51.05,"gain":-5.29},{"name":"Separator","pauses":47,"shape":0.7482,"scale":14.92,"ends":[0.6326,0.9043],"mean":17.47,"gain":2.846},{"name":"Tanks","pauses":67,"shape":0.6106,"scale":7.66,"ends":[0.5486,0.7116],"mean":11.89,"gain":24.06}],"tank":{"name":"Tanks","table":[{"low":0.0,"high":0.5,"leaks":10,"hours":31.22,"rate":0.3203,"ends":[0.1738,0.5434]},{"low":0.5,"high":1.0,"leaks":2,"hours":28.18,"rate":0.07096,"ends":[0.01261,0.2234]},{"low":1.0,"high":2.0,"leaks":14,"hours":45.9,"rate":0.305,"ends":[0.1844,0.4768]},{"low":2.0,"high":4.0,"leaks":11,"hours":71.12,"rate":0.1547,"ends":[0.08674,0.256]},{"low":4.0,"high":8.0,"leaks":9,"hours":100.4,"rate":0.08961,"ends":[0.04675,0.1564]},{"low":8.0,"high":16.0,"leaks":11,"hours":117.8,"rate":0.09339,"ends":[0.05238,0.1546]},{"low":16.0,"high":32.0,"leaks":3,"hours":139.4,"rate":0.02153,"ends":[0.005868,0.05564]},{"low":32.0,"high":64.0,"leaks":3,"hours":156.6,"rate":0.01916,"ends":[0.005223,0.04953]}],"age":[0.25,0.2746,0.3017,0.3314,0.3641,0.4,0.4394,0.4827,0.5303,0.5825,0.6399,0.703,0.7722,0.8483,0.9319,1.024,1.125,1.235,1.357,1.491,1.638,1.799,1.977,2.171,2.385,2.62,2.879,3.162,3.474,3.816,4.192,4.606,5.059,5.558,6.106,6.707,7.368,8.095,8.892,9.768,10.73,11.79,12.95,14.23,15.63,17.17,18.86,20.72,22.76,25.0,27.47,30.17,33.15,36.41,40.0,43.94,48.28,53.03,58.26,64.0],"hazard":[0.3022,0.2913,0.2809,0.2708,0.261,0.2517,0.2426,0.2339,0.2255,0.2174,0.2096,0.202,0.1948,0.1878,0.181,0.1745,0.1683,0.1622,0.1564,0.1508,0.1453,0.1401,0.1351,0.1302,0.1255,0.121,0.1167,0.1125,0.1084,0.1046,0.1008,0.09717,0.09368,0.09031,0.08707,0.08394,0.08092,0.07801,0.07521,0.07251,0.0699,0.06739,0.06497,0.06263,0.06038,0.05821,0.05612,0.0541,0.05216,0.05028,0.04848,0.04673,0.04505,0.04344,0.04187,0.04037,0.03892,0.03752,0.03617,0.03487],"flat":0.08407,"quiet":[{"hours":0.0,"wait":11.27,"shift":0.6419},{"hours":1.0,"wait":13.92,"shift":0.5573},{"hours":6.0,"wait":18.15,"shift":0.4422},{"hours":24.0,"wait":25.06,"shift":0.32},{"hours":72.0,"wait":34.55,"shift":0.2297}],"flat_shift":0.4896}},"looks":{"share":{"0.5":0.1654,"1.0":0.1668,"3.0":0.1669},"rows":[{"gap":1.0,"again":{"0.5":0.8183,"1.0":0.7845,"3.0":0.7779},"pairs":{"0.5":2641.0,"3.0":76980.0}},{"gap":2.0,"again":{"0.5":0.6964,"1.0":0.6251,"3.0":0.6053},"pairs":{"0.5":913.0,"3.0":12860.0}},{"gap":4.0,"again":{"0.5":0.5388,"1.0":0.4173,"3.0":0.3677},"pairs":{"0.5":388.7,"3.0":2402.0}},{"gap":8.0,"again":{"0.5":0.3804,"1.0":0.2407,"3.0":0.1465},"pairs":{"0.5":275.2,"3.0":531.5}},{"gap":16.0,"again":{"0.5":0.2692,"1.0":0.169,"3.0":0.1058},"pairs":{"0.5":450.2,"3.0":951.6}},{"gap":24.0,"again":{"0.5":0.2296,"1.0":0.1695,"3.0":0.1782},"pairs":{"0.5":1185.0,"3.0":56580.0}},{"gap":48.0,"again":{"0.5":0.194,"1.0":0.1702,"3.0":0.1592},"pairs":{"0.5":6694.0,"3.0":33770.0}},{"gap":120.0,"again":{"0.5":0.1719,"1.0":0.1669,"3.0":0.1677},"pairs":{"0.5":69500.0,"3.0":6336000.0}}]},"null":[0.826,1.182,1.036],"shift":8.0}`);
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

// ---- tutorial 27.2: does the next leak know how long ago the last one was?
const D = DATA, T = D.site.tank, NAMES = { "Production.Unit": "production unit", Wellheads1: "first wellheads", Wellheads2: "second wellheads", Separator: "separator", Tanks: "tanks" }, gammaOf = (z) => { let s = 0; for (let t = 0.0005; t < 1; t += 0.001) s += (-Math.log(t)) ** (z - 1) * 0.001; return s; };

// a shape that you choose, with a mean pause of a day
function shapes(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Shape", 0.3, 4, 0.1, 0.5, (v) => num(v, 1)), X = range(0.5, 48, 0.5), soon = (h, c) => { const s = 24 / gammaOf(1 + 1 / c); return 1 - Math.exp(((h / s) ** c) - ((h + 1) / s) ** c); };
  const p = plot(box, alt, (W) => { const H = 240, f = frame(W, H, [0, 48], [0, 0.2], { yticks: [], left: 48, xticks: [0, 12, 24, 36, 48].map((v) => [v, `${v} h`]), x: "hours since the last leak", y: "chance of a leak in the next hour" }), id = "h" + Math.random().toString(36).slice(2); return [H, f.s + rules(f, W, [0, 0.05, 0.1, 0.15].map((v) => [v, pc(v, 0)])) + boxed(id, f, W, H, line(path(X.map(f.X), X.map(() => f.Y(soon(0, 1)))), "muted", 1.6, 'stroke-dasharray="5 4"') + line(path(X.map(f.X), X.map((h) => f.Y(soon(h, a.value)))), "f4", 2.6))]; });
  key(box, [["f4", "your shape"], ["muted", "no memory"]]); const out = quiet(box), go = () => { a.put(); p.redraw(); const c = a.value; say(out, [c < 0.95 ? "Leaks come in bunches. " : c > 1.05 ? "The site has to fill up. " : "The site forgets. "], `One hour after a leak the next hour brings another with ${pc(soon(1, c), 1)}, a day after it with ${pc(soon(24, c), 1)}. The mean pause is a day for every shape.`); }; a.input.addEventListener("input", go); go();
}

// the tanks, by the time since their last leak
function hazard(box, alt) {
  const R = T.table, x = T.age.map(lg), edge = (r) => [Math.max(r.low, 0.25), r.high]; let i = 0, f; const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [lg(0.25), lg(64)], [lg(0.003), lg(0.8)], { yticks: [], left: 48, xticks: [0.5, 2, 8, 32].map((v) => [lg(v), `${v} h`]), x: "hours since the last leak of the tanks", y: "leaks per hour" });
    return [H, f.s + rules(f, W, [0.01, 0.1, 0.5].map((v) => [lg(v), short(v)])) + line(path([f.X(x[0]), f.X(x.at(-1))], [f.Y(lg(T.flat)), f.Y(lg(T.flat))]), "muted", 1.8, 'stroke-dasharray="5 4"') + line(path(x.map(f.X), T.hazard.map((v) => f.Y(lg(v)))), "f1", 2.4) + R.map((r, k) => { const [a, b] = edge(r), m = (lg(a) + lg(b)) / 2, o = k === i ? 1 : 0.6; return `<g opacity="${o}"><line x1="${f.X(lg(a))}" x2="${f.X(lg(b))}" y1="${f.Y(lg(r.rate))}" y2="${f.Y(lg(r.rate))}" stroke="var(--f4)" stroke-width="3"/><line x1="${f.X(m)}" x2="${f.X(m)}" y1="${f.Y(lg(Math.max(r.ends[0], 0.003)))}" y2="${f.Y(lg(r.ends[1]))}" stroke="var(--f4)" stroke-width="1.5"/></g>`; }).join("")]; });
  key(box, [["f4", "counted, with its range"], ["f1", "Weibull"], ["muted", "no memory"]]); const out = quiet(box), go = () => { p.redraw(); const r = R[i]; say(out, `From ${r.low ? short(r.low) : "0"} to ${short(r.high)} hours after a leak: `, [`${r.leaks} leaks`], ` in ${num(r.hours, 0)} hours, so ${short(r.rate)} an hour (${short(r.ends[0])} to ${short(r.ends[1])}).`); };
  hover(p.svg, (px) => { const h = 10 ** f.back(px); i = R.findIndex((r) => h < r.high); if (i < 0) i = R.length - 1; go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); }); go();
}

// five machines
function machines(box, alt) {
  const rows = D.site.joined.map((m) => ({ words: `${NAMES[m.name]}, ${m.pauses} pauses`, half: lg(m.shape), likely: m.ends.map(lg), m })); rows.push({ words: "made tanks without a memory", half: lg(D.null[2]), likely: D.null.slice(0, 2).map(lg), colour: "f1" });
  rowsOf(box, alt, rows, { first: 4, x: [lg(0.4), lg(2.2)], ticks: [0.5, 1, 2].map((v) => [lg(v), String(v)]), xlab: "shape of the pauses: below 1 in bunches, above 1 it fills up", tell: (r) => r.m ? [`The ${NAMES[r.m.name]}: shape `, [num(r.m.shape, 2)], ` (${num(r.m.ends[0], 2)} to ${num(r.m.ends[1], 2)}), a mean pause of ${num(r.m.mean, 0)} hours. On hidden parts of the record the memory ${r.m.gain > 0 ? "gains" : "loses"} `, [`${num(Math.abs(r.m.gain), 0)} nats`], "."] : ["Made sites whose leaks know nothing of each other, seen through the same wind: ", [num(D.null[2], 2)], ` (${num(D.null[0], 2)} to ${num(D.null[1], 2)}).`] });
}

// the next shift after a quiet spell
function quiet_(box, alt) {
  const Q = T.quiet; barsOf(box, alt, () => [[Q.map((q) => q.shift), "f4"]], { ticks: Q.map((q, k) => [k, q.hours ? `${q.hours} h` : "just now"]), xlab: "since the tanks leaked", ylab: `a leak in the next ${D.shift} hours`, top: 0.8, rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), first: 0, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(T.flat_shift)}" y2="${f.Y(T.flat_shift)}" stroke="var(--muted)" stroke-width="2" stroke-dasharray="5 4"/>`, keys: [["f4", "with the memory", "dot"], ["muted", "without"]], tell: (i) => [Q[i].hours ? `${Q[i].hours} quiet hours after a leak: ` : "Right after a leak: ", [pc(Q[i].shift, 0)], ` for the next ${D.shift} hours, and a mean wait of `, [`${num(Q[i].wait, 0)} hours`], `. Without a memory it's always ${pc(T.flat_shift, 0)}.`] });
}

// pairs of looks that it takes
function looks(box, alt) {
  const R = D.looks.rows, cap = 1e4, pairsOf = (k) => R.map((r) => lg(Math.min(r.pairs[k] ?? cap, cap))), said = (v) => (v == null || v >= cap ? "more than 10,000" : about(v));
  curves(box, alt, { x: R.map((r) => r.gap), log: true, first: 3, ticks: [[1, "1 h"], [4, "4 h"], [24, "1 day"], [120, "5 days"]], xlab: "time between two looks", ylab: "pairs of looks needed", y: [2, 4.05], rows: [[2, "100"], [3, "1,000"], [4, "10,000"]], lines: () => [{ y: pairsOf("0.5"), colour: "f4", dots: true }, { y: pairsOf("3.0"), colour: "f1", dots: true }], keys: [["f4", "bunches (shape 0.5)"], ["f1", "fills up (shape 3)"]], tell: (i) => [`Looks ${R[i].gap >= 48 ? num(R[i].gap / 24, 0) + " days" : num(R[i].gap, 0) + " h"} apart: `, [said(R[i].pairs["0.5"])], " pairs to tell bunches from no memory, ", [said(R[i].pairs["3.0"])], " to tell a site that fills up."] });
}

const FIGURES = { shapes, hazard, machines, quiet: quiet_, looks };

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
