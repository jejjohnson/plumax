// The figures of 'ftm_share_to_rate.md': written by geobench's reports/ftm-persistency/draw.py.
const DATA = JSON.parse(`{"expected":3.0,"events":[0,1,2,3,4,5,6,7,8,9,10,11],"poisson":[0.04979,0.1494,0.224,0.224,0.168,0.1008,0.05041,0.0216,0.008102,0.002701,0.0008102,0.000221],"pieces":[{"looks":5,"chances":[0.01024,0.0768,0.2304,0.3456,0.2592,0.07776,0.0,0.0,0.0,0.0,0.0,0.0],"apart":0.219},{"looks":10,"chances":[0.02825,0.1211,0.2335,0.2668,0.2001,0.1029,0.03676,0.009002,0.001447,0.0001378,5.905e-06,0.0],"apart":0.08637},{"looks":20,"chances":[0.03876,0.1368,0.2293,0.2428,0.1821,0.1028,0.04537,0.01601,0.004592,0.001081,0.0002097,3.365e-05],"apart":0.04017},{"looks":50,"chances":[0.04533,0.1447,0.2262,0.2311,0.1733,0.1018,0.04872,0.01955,0.006706,0.001997,0.0005227,0.0001213],"apart":0.0154},{"looks":200,"chances":[0.04867,0.1482,0.2246,0.2257,0.1693,0.1011,0.05002,0.02111,0.007756,0.00252,0.0007329,0.0001928],"apart":0.003772},{"looks":1000,"chances":[0.04956,0.1491,0.2242,0.2244,0.1683,0.1009,0.05033,0.02151,0.008033,0.002664,0.0007944,0.0002151],"apart":0.0007502}],"well":{"hit":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,1,1,1,1,0,1,1,0,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,0,1,1,1,0,1,1,1,1,0,0,1,0,0,1,1,1,1,1,0,1,1,0,0,1,1,0,1,0,1,1,1,1,1,1,1,1,0,1,0,1,1,0,1,0,1,0,1,1,1,1,0,1,1,1,1,1,1,1,1,1],"kept":[{"every":1,"looks":106.0,"starts":19.0,"share":0.7925},{"every":2,"looks":53.0,"starts":9.5,"share":0.7925},{"every":3,"looks":35.33,"starts":6.333,"share":0.7931},{"every":4,"looks":26.5,"starts":5.25,"share":0.7931},{"every":6,"looks":17.67,"starts":4.0,"share":0.793},{"every":8,"looks":13.25,"starts":3.5,"share":0.794}]},"gaps":[{"gap":0.006366,"pairs":461,"new":74,"share":0.1605,"rate":19.08},{"gap":0.09642,"pairs":316,"new":60,"share":0.1899,"rate":2.055},{"gap":0.9251,"pairs":85,"new":32,"share":0.3765,"rate":0.3897},{"gap":1.941,"pairs":170,"new":42,"share":0.2471,"rate":0.1261},{"gap":3.01,"pairs":91,"new":28,"share":0.3077,"rate":0.08878},{"gap":5.979,"pairs":400,"new":108,"share":0.27,"rate":0.04045}],"source":{"name":96,"days":[0.09398,1.085,7.025,12.06,12.09,12.98,13.08,14.07,15.12,16.97,16.98,17.06,17.08],"seen":[1,1,1,0,0,0,0,0,0,0,0,0,0],"hits":3,"looks":13,"share":0.2308,"range":[0.08846,0.4533],"seen_again":0.76,"on":0.3036,"rates":[{"spell":1.0,"leaks":3,"covered":0.4853,"watched":0.3688,"shape":3.001,"scale":0.3698,"rate":8.115,"range":[2.213,17.03]},{"spell":3.3,"leaks":3,"covered":1.347,"watched":1.023,"shape":3.001,"scale":1.024,"rate":2.929,"range":[0.7987,6.147]},{"spell":10.0,"leaks":3,"covered":3.58,"watched":2.721,"shape":3.001,"scale":2.722,"rate":1.103,"range":[0.3006,2.314]},{"spell":30.0,"leaks":2,"covered":9.171,"watched":6.97,"shape":2.001,"scale":6.971,"rate":0.2871,"range":[0.05104,0.6808]}],"used":{"spell":3.3,"leaks":3,"covered":1.347,"watched":1.023,"shape":3.001,"scale":1.024,"rate":2.929,"range":[0.7987,6.147]}},"trial":{"share":0.3,"looks":50,"runs":[{"spell":0.03,"true":10.0,"middle":9.649,"spread":[6.14,14.91],"holds":0.932,"counted":0.18},{"spell":0.1,"true":3.0,"middle":2.895,"spread":[1.842,4.211],"holds":0.93,"counted":0.18},{"spell":0.3,"true":1.0,"middle":0.9649,"spread":[0.614,1.404],"holds":0.9345,"counted":0.18},{"spell":1.0,"true":0.3,"middle":0.2895,"spread":[0.1579,0.4737],"holds":0.8672,"counted":0.14},{"spell":3.0,"true":0.1,"middle":0.09649,"spread":[0.03465,0.1842],"holds":0.6813,"counted":0.1},{"spell":10.0,"true":0.03,"middle":0.02632,"spread":[0.0,0.07368],"holds":0.4138,"counted":0.06}]},"used_spell":3.3,"level":0.9}`);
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

// ---- tutorial 26.3: from a share of looks to events a day
const D = DATA, hours = (h) => (h < 48 ? `${short(h)} ${h === 1 ? "hour" : "hours"}` : `${short(h / 24)} days`), gapOf = (d) => (d < 1 / 24 ? `${num(d * 1440, 0)} minutes` : d < 0.8 ? `${num(d * 24, 1)} hours` : `${num(d, 1)} days`);

// the two laws, side by side
function limit(box, alt) {
  const P = D.pieces, m = D.expected; views(box, [`${P[0].looks} looks`, ...P.slice(1, 5).map((p) => `${p.looks}`), "how far apart"], 0, [...P.slice(0, 5).map((q) => (h) => barsOf(h, alt, () => [[q.chances, "f4"], [D.poisson, "f1"]], { ticks: range(0, D.events.length - 1, 2).map((v) => [v, String(v)]), xlab: "leaks seen in the whole time", ylab: "chance", top: 0.37, rows: [0, 0.1, 0.2, 0.3].map((v) => [v, pc(v, 0)]), first: 3, keys: [["f4", `binomial: ${q.looks} looks, each with a leak in ${pc(m / q.looks, m / q.looks < 0.1 ? 1 : 0)}`, "dot"], ["f1", "Poisson", "dot"]], tell: (k) => [`${k} leaks: `, [pc(q.chances[k])], ` by the binomial law and `, [pc(D.poisson[k])], ` by Poisson's. All in all the two differ by ${pc(q.apart)}.`] })),
    (h) => curves(h, alt, { x: P.map((p) => p.looks), log: true, first: 2, ticks: P.map((p) => [p.looks, count(p.looks)]).filter((_, k) => k !== 1), xlab: "looks in the same time", ylab: "how far the two laws are apart", y: [0, 0.24], rows: [0, 0.1, 0.2].map((v) => [v, pc(v, 0)]), lines: () => [{ y: P.map((p) => p.apart), colour: "f1", dots: true }], tell: (i) => [`${count(P[i].looks)} looks: `, [pc(P[i].apart, 2)], ` of the chance lies in the wrong place.`] })]);
}

// one leak, counted by a satellite that comes more or less often
function starts(box, alt) {
  const W = D.well, n = W.hit.length, tools = make("div", box, "tools"), K = W.kept.map((k) => k.every), s = slider(tools, "Use", 0, K.length - 1, 1, 0, (v) => (v === 0 ? "every look" : `every ${K[v]}${K[v] === 2 ? "nd" : K[v] === 3 ? "rd" : "th"} look`));
  const p = plot(box, alt, (w) => { const per = w < 480 ? 27 : 53, size = w / per, lines = Math.ceil(n / per), high = 30, m = K[s.value]; let prev = 0, out = ""; for (let i = 0; i < n; i++) { const x = (i % per) * size, y = 14 + Math.floor(i / per) * high, used = i % m === 0, h = W.hit[i]; out += `<rect x="${x + 0.8}" y="${y}" width="${size - 1.6}" height="14" rx="2" fill="var(--${h ? "f1" : "f4"})" opacity="${used ? 1 : 0.16}"/>`; if (used) { if (h && !prev) out += `<path d="M${x + size / 2 - 4},${y - 8}h8l-4,6z" fill="var(--ink)"/>`; prev = h; } } return [lines * high + 8, out]; });
  key(box, [["f1", "a plume", "dot"], ["f4", "no plume", "dot"], ["ink", "“a new leak”, if we count starts", "dot"]]); const out = quiet(box), go = () => { s.put(); p.redraw(); const q = W.kept[s.value]; say(out, `${num(q.looks, 0)} looks: `, [`${num(q.starts, 1)} starts`], ` on average, and a share of `, [pc(q.share, 0)], `. In truth one leak, ten months long.`); }; s.input.addEventListener("input", go); go();
}

// the rate that depends on who counts
function gaps(box, alt) {
  const G = D.gaps, X = G.map((g) => g.gap); curves(box, alt, { x: X, log: true, first: 0, ticks: [[1 / 144, "10 min"], [1 / 24, "1 h"], [0.25, "6 h"], [1, "1 day"], [6, "6 days"]], xlab: "time between two looks", ylab: "“new leaks” a day at a source", y: [-1.6, 1.5], rows: [[-1, "0.1"], [0, "1"], [1, "10"]], lines: () => [{ y: G.map((g) => lg(g.rate)), colour: "f1", dots: true }], tell: (i) => [`Looks about ${gapOf(X[i])} apart: after an empty one, the next saw a plume in `, [`${G[i].new} of ${G[i].pairs}`], ` cases (${pc(G[i].share, 0)}). That would make `, [`${short(G[i].rate)} new leaks`], " a day."] });
}

// one source, and the stretch of time that its looks cover
function covered(box, alt) {
  const S = D.source, R = S.rates; let i = R.findIndex((r) => r.spell === D.used_spell); const tools = make("div", box, "tools");
  const p = plot(box, alt, (W) => { const H = 120, end = Math.ceil(Math.max(...S.days)) + 0.5, f = frame(W, H, [-0.5, end], [0, 1], { yticks: [], left: 8, xticks: range(0, end, 3).map((v) => [v, String(v)]), x: "days since the first flight", y: "each look, and the hours before it that count" }), w = R[i].spell / 24; return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0.1)}" y2="${f.Y(0.1)}" stroke="var(--rule)"/>` + S.days.map((d, k) => { const c = S.seen[k] ? "f1" : "f4"; return `<rect x="${f.X(Math.max(d - w, -0.5))}" width="${f.X(d) - f.X(Math.max(d - w, -0.5))}" y="${f.Y(0.62)}" height="${f.Y(0.1) - f.Y(0.62)}" fill="var(--${c})" opacity="0.28"/><line x1="${f.X(d)}" x2="${f.X(d)}" y1="${f.Y(0.9)}" y2="${f.Y(0.1)}" stroke="var(--${c})" stroke-width="2.4"/>`; }).join("")]; });
  key(box, [["f1", "saw a plume"], ["f4", "saw nothing"]]); const out = quiet(box), go = () => { p.redraw(); const r = R[i]; say(out, `If a leak lasts ${hours(r.spell)}, the ${S.looks} looks watch `, `${num(24 * r.covered, 0)} hours`, `, or `, [`${num(24 * r.watched, 0)} hours`], ` if we take off the ${pc(1 - S.seen_again, 0)} that a look misses. Hours that two looks share count once. ${some(r.leaks, "leak")} in that time make `, [`${short(r.rate)} a day`], ` (${short(r.range[0])} to ${short(r.range[1])}). The share of the time stays ${pc(S.on, 0)}.`); }; pick(tools, R.map((r) => hours(r.spell)), i, (k) => { i = k; go(); });
}

// made sources: does the range hold the rate?
function trial(box, alt) {
  const T = D.trial, R = T.runs, X = R.map((r) => r.spell), ticks = X.map((v) => [v, String(v)]); views(box, ["the range", "the rate"], 0, [(h) => curves(h, alt, { x: X, log: true, first: 3, ticks, xlab: "how long a leak lasts, in gaps between two looks", ylab: "the range holds the true rate", y: [0, 1.03], rows: shareRows, lines: () => [{ y: R.map((r) => r.holds), colour: "f1", dots: true }], more: (f, W) => line(path([f.L, W - f.R], [f.Y(D.level), f.Y(D.level)]), "ink", 1.2, 'stroke-dasharray="5 4"'), tell: (i) => [`Leaks that last ${X[i]} ${X[i] === 1 ? "gap" : "gaps"}: the range for the rate holds the truth in `, [pc(R[i].holds, 0)], ` of ${T.looks}-look records. It promised ${pc(D.level, 0)}.`] }),
    (h) => curves(h, alt, { x: X, log: true, first: 3, ticks, xlab: "how long a leak lasts, in gaps between two looks", ylab: "leaks that begin, per gap", y: [-2.1, 1.3], rows: [[-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"]], lines: () => [{ y: R.map((r) => lg(r.true)), colour: "ink", dash: true, width: 1.3 }, { y: R.map((r) => lg(r.middle)), colour: "f1", dots: true }, { y: R.map((r) => lg(r.counted)), colour: "f4", dots: true }], keys: [["ink", "the truth (dashed)"], ["f1", "hits over the time really watched"], ["f4", "starts that we'd count"]], tell: (i) => [`Leaks that last ${X[i]} ${X[i] === 1 ? "gap" : "gaps"}: truly `, [short(R[i].true)], ` begin per gap. Hits over the time watched say ${short(R[i].middle)}, ${pc(D.level, 0)} of the records between ${short(R[i].spread[0])} and ${short(R[i].spread[1])}. Counting starts says `, [short(R[i].counted)], "."] })]);
}

const FIGURES = { limit, starts, gaps, covered, trial };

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
