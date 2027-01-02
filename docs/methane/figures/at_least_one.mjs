// The figures of 'ftm_at_least_one.md': written by geobench's reports/ftm-detection/draw.py.
const DATA = JSON.parse(`{"pair":[0.5,0.5,0.0],"differ":{"seen":3,"flat":17.0,"rate":13.16,"wind":3.788},"eyes":{"near":{"passes":35,"both":19,"one":1,"two":2,"neither":13,"if_apart":{"both":18.504492638577982,"one_of_them":3.787558309119829,"neither":12.707949052302189}},"rho":{"low":-0.22117966073650058,"half":0.3938719036528796,"high":0.7981878616837881}},"near":[3.0,10.0],"pictures":[{"day":"20211019","rate":7178.0,"wind":1.967,"of":4,"saw":4},{"day":"20211022","rate":1677.0,"wind":2.343,"of":4,"saw":3},{"day":"20211027","rate":3498.0,"wind":3.803,"of":4,"saw":4},{"day":"20211029","rate":5015.0,"wind":4.908,"of":4,"saw":2},{"day":"20211103","rate":1387.0,"wind":3.69,"of":4,"saw":3},{"day":"20221026","rate":1047.0,"wind":2.254,"of":5,"saw":1},{"day":"20221108","rate":1190.0,"wind":3.7,"of":5,"saw":3},{"day":"20221115","rate":1496.0,"wind":2.353,"of":5,"saw":3},{"day":"20221118","rate":1428.0,"wind":2.461,"of":5,"saw":4}],"clouds":{"cloudy":{"sentinel2":0.2752,"landsat":0.1971},"passes":{"sentinel2":72,"landsat":46},"days":[{"day":"2024-01-30","one":0.0651,"two":0.0381},{"day":"2024-03-10","one":0.4447,"two":0.2002},{"day":"2024-04-19","one":0.999,"two":0.969},{"day":"2024-05-29","one":0.5707,"two":0.5132},{"day":"2024-07-08","one":0.8752,"two":0.8374},{"day":"2024-08-17","one":0.0501,"two":0.0139},{"day":"2024-09-26","one":0.0,"two":0.0},{"day":"2024-11-05","one":0.0001,"two":0.0001},{"day":"2024-12-15","one":0.4554,"two":0.1737}],"both_dark":0.3051,"if_apart":0.1173,"if_anyhow":0.2406},"station":{"chance":{"mean":0.07993,"half":0.05785,"low":0.009951,"high":0.2174},"looks":[0,1,2,3,4,5,6,7,8,9,10,11,12],"sure":[0.0,0.05793,0.1125,0.1639,0.2124,0.258,0.301,0.3415,0.3796,0.4155,0.4494,0.4813,0.5113],"unsure":[0.0,0.05793,0.1099,0.1569,0.1994,0.2383,0.2738,0.3065,0.3366,0.3644,0.3903,0.4143,0.4367],"clear":0.7248},"at":{"rate":1500.0,"wind":3.0},"fleet":{"insight":{"half":5.409,"slope":7.35},"tanager":{"half":177.4,"slope":3.63},"sentinel":{"half":4285.0,"slope":2.635}},"month":{"sentinel":6,"tanager":1,"insight":0},"taken":0.5,"usual":3.0}`);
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

// ---- what the figures of chapter 25 share: a curve of detection, and passes as dots
const seenAt = (size, half, slope) => 1 / (1 + (size / half) ** -slope);
// each pass a dot: those that saw it on top, those that didn't at the bottom, spread a little so that they don't hide each other
const passes = (f, rates, seen, r = 2.6) => rates.map((q, k) => { const side = (((k * 7919) % 97) / 97) * 0.07; return dot(f.X(lg(q)), f.Y(seen[k] ? 1.02 + side : -0.02 - side), seen[k] ? "f3" : "f1", r); }).join("");
const TALL = [-0.1, 1.1];
// bars with words: rows [{words, value, colour, note}]
function bars(box, alt, rows, o) {
  let i = o.first ?? 0; const high = 38, p = plot(box, alt, (W) => { const H = rows.length * high + 6, X = (v) => 8 + (v / o.most) * (W - 70); return [H, rows.map((r, k) => { const y = 4 + k * high; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 3}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 13, r.words, "start", "ink") + `<rect x="8" y="${y + 18}" height="12" width="${Math.max(X(r.value) - 8, 1)}" fill="var(--${r.colour || "f4"})"/>` + text(X(r.value) + 6, y + 28, o.show(r.value), "start"); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(rows[i], i)); }; hover(p.svg, (x, y) => { i = clamp(Math.floor((y - 4) / high), 0, rows.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}
// a day, written as 20211019
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], date = (d) => `${+d.slice(6)} ${MONTH[+d.slice(4, 6) - 1]} ${d.slice(0, 4)}`;

// ---- tutorial 25.4: seen by at least one
const D = DATA;

// a square of side 1: across the luck of the first look, up that of the second
function two_looks(box, alt) {
  const tools = make("div", box, "tools"), show = (v) => pc(v, 0), a = slider(tools, "First look sees it", 0, 1, 0.01, D.pair[0], show), b = slider(tools, "Second look sees it", 0, 1, 0.01, D.pair[1], show), r = slider(tools, "Luck that they share", 0, 1, 0.01, D.pair[2], show);
  const p = plot(box, alt, (W) => { const H = 70, q = both(), X = (v) => 8 + v * (W - 16), parts = [["both", q.both, "f3", 0.9], ["only the first", q.one, "f4", 0.85], ["only the second", q.two, "f2", 0.85], ["neither", q.none, "f1", 0.45]]; let at = 0; return [H, parts.map(([, v, c, o]) => { const s = `<rect x="${X(at)}" width="${X(at + v) - X(at)}" y="8" height="34" fill="var(--${c})" opacity="${o}"/>` + (v > 0.09 ? text((X(at) + X(at + v)) / 2, 58, pc(v, 0), "middle", "ink") : ""); at += v; return s; }).join("")]; });
  const both = () => { const none = (1 - r.value) * (1 - a.value) * (1 - b.value) + r.value * Math.min(1 - a.value, 1 - b.value); return { none, one: 1 - b.value - none, two: 1 - a.value - none, both: a.value + b.value + none - 1 }; };
  key(box, [["f3", "both see it", "dot"], ["f4", "only the first", "dot"], ["f2", "only the second", "dot"], ["f1", "neither", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = both(); say(out, "Seen by at least one: ", [pc(1 - q.none, 0)], `. With luck of their own it would be ${pc(1 - (1 - a.value) * (1 - b.value), 0)}, and the better one alone has ${pc(Math.max(a.value, b.value), 0)}.`); }; for (const e of [a, b, r]) e.input.addEventListener("input", () => { e.put(); go(); }); go();
}

function eyes(box, alt) {
  const Q = D.differ, n = D.eyes.near.passes; bars(box, alt, [["each has the same chance on every pass", Q.flat, "f4"], ["the chance goes with the rate", Q.rate, "f4"], ["with the rate and the wind", Q.wind, "f4"], ["what happened", Q.seen, "f3"]].map(([words, value, colour]) => ({ words, value, colour })), { most: 20, first: 3, show: (v) => num(v, v % 1 ? 1 : 0), tell: (r) => r.colour === "f3" ? [`In ${n} passes over ${D.near[0]} to ${D.near[1]} kg/h the two sensors gave different answers `, [`${Q.seen} times`], `: ${D.eyes.near.both} times both saw it, ${D.eyes.near.neither} times neither. The luck that they share, from 0 to 1: ${num(D.eyes.rho.half, 2)} (${num(D.eyes.rho.low, 2)} to ${num(D.eyes.rho.high, 2)}).`] : [`If ${r.words}, and their luck is their own, they should differ `, [`${num(r.value, 1)} times`], ` in ${n}.`] });
}

function readers(box, alt) {
  const P = [...D.pictures].sort((a, b) => a.rate / a.wind - b.rate / b.wind); let i = 0; const high = 34, p = plot(box, alt, (W) => { const H = P.length * high + 8; return [H, P.map((q, k) => { const y = 4 + k * high; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 3}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 20, `${count(q.rate)} kg/h in ${num(q.wind, 1)} m/s`, "start", "ink") + range(0, q.of - 1, 1).map((j) => { const x = W - 20 - (q.of - 1 - j) * 26, yes = j < q.saw; return `<circle cx="${x}" cy="${y + 15}" r="8" fill="${yes ? "var(--f3)" : "none"}" stroke="var(--${yes ? "f3" : "f1"})" stroke-width="2"/>`; }).join(""); }).join("")]; });
  key(box, [["f3", "a team that saw it", "dot"], ["f1", "one that didn't", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = P[i]; say(out, `${date(q.day)}: `, [`${q.saw} of ${q.of} teams`], " found the plume in the same picture."); }; hover(p.svg, (x, y) => { i = clamp(Math.floor((y - 4) / high), 0, P.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go();
}

function clouds(box, alt) {
  const C = D.clouds, Q = C.days; let i = 0, f; const p = plot(box, alt, (W) => { const H = 220; f = frame(W, H, [-0.5, Q.length - 0.5], [0, 1.03], { yticks: [], left: 44, xticks: Q.map((q, k) => [k, MONTH[+q.day.slice(5, 7) - 1]]), x: `the ${Q.length} days of ${Q[0].day.slice(0, 4)} with both`, y: "share of the picture in cloud" }); const w = f.X(0.36) - f.X(0); return [H, f.s + rules(f, W, shareRows) + Q.map((q, k) => [[q.one, -0.38, "f4"], [q.two, 0.02, "f2"]].map(([v, d, c]) => `<rect x="${f.X(k + d)}" width="${w}" y="${f.Y(Math.max(v, 0.004))}" height="${f.Y(0) - f.Y(Math.max(v, 0.004))}" fill="var(--${c})" opacity="${k === i ? 1 : 0.6}"/>`).join("")).join("")]; });
  key(box, [["f4", "Sentinel-2", "dot"], ["f2", "Landsat", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = Q[i]; say(out, `${+q.day.slice(8)} ${MONTH[+q.day.slice(5, 7) - 1]}: `, [pc(q.one, 0)], " and ", [pc(q.two, 0)], ` in cloud. On such days both are blind over ${pc(C.if_anyhow, 0)} to ${pc(C.both_dark, 0)} of the ground. If the cloudy days of one weren't those of the other, it would be ${pc(C.if_apart, 0)}.`); }; hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, Q.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, Q.length - 1); go(); }); go();
}

function looks(box, alt) {
  const S = D.station; curves(box, alt, { x: S.looks, ticks: [0, 3, 6, 9, 12].map((v) => [v, String(v)]), xlab: "passes of Sentinel-2", ylab: "seen at least once", y: [0, 1.03], rows: shareRows, first: 6, keys: [["f4", "with the average chance"], ["f1", "with all that we don't know"]], lines: () => [{ y: S.sure, colour: "f4", dots: true }, { y: S.unsure, colour: "f1", dots: true }], tell: (i) => [`After ${S.looks[i]} ${S.looks[i] === 1 ? "pass" : "passes"}: `, [pc(S.sure[i], 0)], " if the chance of a look were known, ", [pc(S.unsure[i], 0)], ` with what we know of it (${pc(S.chance.low, 0)} to ${pc(S.chance.high, 0)}).`] });
}

const CRAFT = { sentinel: ["Sentinel-2, our detector", "f4"], tanager: ["Tanager-1 over a desert", "f2"], insight: ["a plane like Insight M", "f3"] };
function fleet(box, alt) {
  const tools = make("div", box, "tools"), q = slider(tools, "Leak", 1, 4, 0.02, lg(D.at.rate), (v) => `${about(10 ** v)} kg/h`), u = slider(tools, "Wind", 1, 10, 0.5, D.at.wind, (v) => `${num(v, 1)} m/s`), names = Object.keys(CRAFT), n = names.map((k) => slider(tools, `Passes of ${CRAFT[k][0]}`, 0, 10, 1, D.month[k], (v) => num(v, 0))), clear = { sentinel: D.station.clear, tanager: D.station.clear * D.taken, insight: 1 };
  const one = (k) => clear[k] * seenAt((10 ** q.value * D.usual) / u.value, D.fleet[k].half, D.fleet[k].slope), at = (k, j) => 1 - (1 - one(k)) ** n[j].value;
  const p = plot(box, alt, (W) => { const rows = [...names.map((k, j) => [CRAFT[k][0], at(k, j), CRAFT[k][1]]), ["at least one of all", 1 - names.reduce((s, k, j) => s * (1 - at(k, j)), 1), "f1"]], H = rows.length * 36 + 6; return [H, rows.map(([w, v, c], j) => text(8, 16 + j * 36, w, "start", "ink") + `<rect x="8" y="${21 + j * 36}" height="11" width="${Math.max(v * (W - 74), 1)}" fill="var(--${c})"/>` + text(14 + v * (W - 74), 31 + j * 36, pc(v, 0), "start")).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, "One pass sees it with a chance of ", ...names.flatMap((k, j) => [j ? ", " : "", [pc(one(k), 0)], ` (${CRAFT[k][0].split(",")[0]})`]), ", clouds and all."); }; for (const e of [q, u, ...n]) e.input.addEventListener("input", () => { e.put(); go(); }); go();
}

const FIGURES = { two_looks, eyes, readers, clouds, looks, fleet };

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
