// The figures of 'ftm_gusts_by_height.md': written by geobench's reports/ftm-particles/draw.py.
const DATA = JSON.parse(`{"arcs":[50.0,100.0,200.0,400.0,800.0],"releases":{"day":30,"night":33},"mixed":{"z":[0.05,0.05844,0.0683,0.07982,0.0933,0.109,0.1274,0.1489,0.1741,0.2035,0.2378,0.2779,0.3248,0.3796,0.4437,0.5186,0.6061,0.7084,0.8279,0.9676,1.131,1.322,1.545,1.805,2.11,2.466,2.882,3.369,3.937,4.602,5.378,6.286,7.347,8.587,10.04,11.73,13.71,16.02,18.73,21.89,25.58,29.89,34.94,40.84,47.73,55.78,65.19,76.2,89.05,104.1,121.6,142.2,166.2,194.2,227.0,265.3,310.1,362.4,423.5,495.0],"curves":{"plumax":{"size":[0.5294,0.5296,0.5298,0.53,0.5303,0.5306,0.5309,0.5312,0.5316,0.532,0.5325,0.533,0.5336,0.5342,0.5349,0.5357,0.5365,0.5375,0.5385,0.5396,0.5409,0.5422,0.5437,0.5454,0.5472,0.5491,0.5513,0.5537,0.5562,0.559,0.562,0.5653,0.5688,0.5726,0.5767,0.5811,0.5857,0.5906,0.5957,0.601,0.6065,0.6121,0.6177,0.6231,0.6282,0.6328,0.6366,0.6393,0.6403,0.6392,0.6352,0.6275,0.6149,0.5961,0.5694,0.5326,0.4833,0.4181,0.3331,0.2235],"memory":[141.7,141.6,141.6,141.5,141.4,141.4,141.3,141.2,141.1,141.0,140.8,140.7,140.6,140.4,140.2,140.0,139.8,139.5,139.3,139.0,138.7,138.3,137.9,137.5,137.1,136.6,136.0,135.5,134.8,134.2,133.4,132.7,131.9,131.0,130.0,129.1,128.1,127.0,125.9,124.8,123.7,122.5,121.4,120.4,119.4,118.5,117.8,117.3,117.1,117.3,118.1,119.5,122.0,125.8,131.7,140.8,155.2,179.4,225.1,335.6]},"flexpart":{"size":[0.5294,0.5296,0.5298,0.53,0.5303,0.5306,0.5309,0.5312,0.5316,0.532,0.5325,0.533,0.5336,0.5342,0.5349,0.5357,0.5365,0.5375,0.5385,0.5396,0.5409,0.5422,0.5437,0.5454,0.5472,0.5491,0.5513,0.5537,0.5562,0.559,0.562,0.5653,0.5688,0.5726,0.5767,0.5811,0.5857,0.5906,0.5957,0.601,0.6065,0.6121,0.6177,0.6231,0.6282,0.6328,0.6366,0.6393,0.6403,0.6392,0.6352,0.6275,0.6149,0.5961,0.5694,0.5326,0.4833,0.4181,0.3331,0.2235],"memory":[30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,30.0,33.37,38.67,44.82,50.67,56.43,62.56,69.06,75.9,83.09,90.68,98.82,107.8,118.1,130.9,148.2,174.6,221.9,333.2]},"law":{"size":[0.5294,0.5296,0.5298,0.53,0.5303,0.5306,0.5309,0.5312,0.5316,0.532,0.5325,0.533,0.5336,0.5342,0.5349,0.5357,0.5365,0.5375,0.5385,0.5396,0.5409,0.5422,0.5437,0.5454,0.5472,0.5491,0.5513,0.5537,0.5562,0.559,0.562,0.5653,0.5688,0.5726,0.5767,0.5811,0.5857,0.5906,0.5957,0.601,0.6065,0.6121,0.6177,0.6231,0.6282,0.6328,0.6366,0.6393,0.6403,0.6392,0.6352,0.6275,0.6149,0.5961,0.5694,0.5326,0.4833,0.4181,0.3331,0.2235],"memory":[0.04548,0.05329,0.06247,0.07326,0.08597,0.101,0.1186,0.1395,0.1643,0.1937,0.2286,0.2702,0.3199,0.3794,0.4508,0.5368,0.6406,0.7662,0.9187,1.104,1.331,1.608,1.947,2.364,2.877,3.508,4.286,5.246,6.431,7.893,9.697,11.92,14.67,18.05,22.21,27.33,33.61,41.32,50.76,62.31,76.41,93.62,114.6,120.4,119.4,118.5,117.8,117.3,117.1,117.3,118.1,119.5,122.0,125.8,131.7,140.8,155.2,179.4,225.1,335.6]}},"edges":[0.0,0.02,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0],"times":[0.0,300.0,600.0,1200.0],"runs":{"memory":[[1.002,0.9233,0.988,0.979,1.006,1.019,1.009,1.003,0.986,1.027,1.017,0.9825],[0.985,1.012,0.99,0.9655,0.978,1.011,1.003,1.026,0.991,0.994,1.037,1.001],[1.062,1.007,0.999,0.997,0.967,1.026,0.97,1.04,0.9845,0.9965,1.03,0.9755]],"memory, blind":[[1.17,1.027,0.965,0.913,0.8815,0.868,0.885,0.913,0.9465,1.039,1.15,1.38],[1.06,0.9367,0.866,0.848,0.7955,0.8035,0.813,0.816,0.928,1.113,1.344,1.613],[0.9475,0.785,0.787,0.6725,0.6835,0.704,0.732,0.804,0.986,1.195,1.561,1.844]],"walk":[[1.135,0.985,1.025,0.9665,0.9925,1.019,0.995,0.992,1.013,0.9715,1.033,0.9825],[1.02,1.028,0.993,1.004,0.9555,1.028,1.024,1.009,1.006,0.983,1.003,0.9785],[1.083,1.018,0.952,0.995,0.993,1.05,1.002,0.9795,1.023,0.97,0.97,1.02]],"walk, blind":[[10.81,0.6517,0.311,0.369,0.5035,0.62,0.76,0.832,0.888,1.001,1.142,1.371],[14.04,0.7167,0.282,0.32,0.389,0.478,0.5705,0.694,0.814,0.928,1.14,1.502],[17.38,0.7683,0.289,0.3115,0.354,0.4275,0.491,0.5885,0.662,0.8645,1.035,1.416]],"plumax":[[0.9725,1.048,1.058,0.9645,1.018,0.9875,0.9965,1.001,1.021,0.9795,1.014,0.9805],[1.057,0.9633,0.995,0.981,1.007,1.009,1.038,1.018,0.976,1.009,0.981,0.983],[1.015,1.027,1.028,1.032,1.02,0.9745,0.977,0.999,0.9865,1.024,0.946,1.017]],"flexpart":[[0.94,1.032,0.995,0.9795,0.999,1.014,1.025,0.9795,0.997,1.013,0.9775,1.021],[1.09,0.9933,0.994,1.018,0.9655,1.01,0.9975,0.975,1.011,0.982,1.039,0.9885],[1.002,0.9967,0.979,0.99,1.006,1.008,1.049,1.014,0.968,0.984,0.989,1.004]]},"count":20000,"top":500.0},"groups":{"day":{"plumax":{"middle":0.4599,"by_arc":[0.5454,0.4409,0.363,0.4417,0.5546],"likely":[[0.4952,0.3798,0.2954,0.3561,0.323],[0.5982,0.5113,0.4451,0.6965,1.667]],"twofold":0.3733,"factor":2.3},"flexpart":{"middle":0.5691,"by_arc":[0.5406,0.4887,0.529,0.7534,1.13],"likely":[[0.4652,0.4027,0.3923,0.4863,0.6108],[0.6124,0.8182,1.598,3.252,7.029]],"twofold":0.6133,"factor":2.226},"law 0.64":{"middle":0.883,"by_arc":[0.8091,0.8772,0.8708,0.9869,1.044],"likely":[[0.7481,0.745,0.7056,0.7811,0.7228],[0.8607,1.064,1.264,2.018,2.994]],"twofold":0.9267,"factor":1.45},"walk 0.64":{"middle":0.7145,"by_arc":[0.633,0.6826,0.6897,0.8002,1.0],"likely":[[0.4936,0.5712,0.5614,0.6352,0.6391],[0.7689,0.8664,0.8782,1.556,3.265]],"twofold":0.9067,"factor":1.67},"letters":{"middle":0.7943,"by_arc":[0.7052,0.6853,0.7475,0.9254,1.423],"likely":[[0.5184,0.5625,0.5654,0.6996,0.9285],[0.8995,0.8332,1.004,2.186,3.623]],"twofold":0.8867,"factor":1.728}},"night":{"plumax":{"middle":1.177,"by_arc":[1.046,1.095,1.238,1.353,1.437],"likely":[[0.9033,0.8839,0.9329,0.842,0.7946],[1.606,1.357,1.417,1.64,2.414]],"twofold":0.9152,"factor":1.501},"flexpart":{"middle":0.4532,"by_arc":[0.5503,0.4247,0.4004,0.4244,0.4916],"likely":[[0.4771,0.35,0.3146,0.3176,0.2914],[1.039,0.7449,0.4773,0.5642,1.118]],"twofold":0.3515,"factor":2.286},"law 0.64":{"middle":0.9696,"by_arc":[0.9297,0.8971,0.9466,1.022,1.039],"likely":[[0.7771,0.7634,0.7822,0.8009,0.8136],[1.661,1.567,1.288,1.447,3.16]],"twofold":0.9212,"factor":1.49},"walk 0.64":{"middle":0.8907,"by_arc":[0.8063,0.8274,0.8674,0.9549,0.9568],"likely":[[0.6666,0.7024,0.7327,0.7554,0.7375],[1.651,1.544,1.248,1.397,2.935]],"twofold":0.9212,"factor":1.51},"letters":{"middle":0.724,"by_arc":[0.9711,0.9498,0.7243,0.6267,0.6143],"likely":[[0.7214,0.593,0.5173,0.422,0.3712],[1.404,1.531,1.147,0.9241,0.8815]],"twofold":0.8121,"factor":1.715}},"all":{"plumax":{"middle":0.8849,"by_arc":[0.8786,0.8298,0.8335,0.8849,1.031],"likely":[[0.5069,0.3968,0.3062,0.3751,0.4112],[1.182,1.256,1.352,1.571,2.315]],"twofold":0.6571,"factor":1.907},"flexpart":{"middle":0.5122,"by_arc":[0.5438,0.4532,0.4319,0.5129,0.6385],"likely":[[0.4681,0.3564,0.3449,0.3605,0.343],[0.8325,0.7774,0.7797,1.542,3.658]],"twofold":0.4762,"factor":2.258},"law 0.64":{"middle":0.93,"by_arc":[0.8449,0.8882,0.9409,1.011,1.039],"likely":[[0.7511,0.7495,0.759,0.7906,0.8032],[1.19,1.233,1.281,1.907,3.268]],"twofold":0.9238,"factor":1.471},"walk 0.64":{"middle":0.8056,"by_arc":[0.7212,0.7522,0.7852,0.9071,0.9811],"likely":[[0.5629,0.611,0.6313,0.6582,0.7199],[1.135,1.019,1.139,1.513,3.165]],"twofold":0.9143,"factor":1.589},"letters":{"middle":0.7741,"by_arc":[0.8335,0.7092,0.7359,0.7433,0.8887],"likely":[[0.589,0.5748,0.5395,0.4763,0.4123],[1.251,1.255,1.07,1.38,2.356]],"twofold":0.8476,"factor":1.721}}},"law":"law 0.64","walk":"walk 0.64","towers":{"heights":[0.5,1.0,1.5,2.5,4.5,7.5,10.5,13.5,17.5],"edges":[0.05,1.0,2.0,3.0,4.5,6.0,9.0,12.0,15.0,20.0,30.0],"rows":[{"run":"20","words":"20, by day","seen":[0.01867,0.01824,0.01783,0.01575,0.01061,0.005756,0.002877,0.001369,0.0004446],"plumax":[0.00607,0.007192,0.008435,0.008129,0.008236,0.006425,0.004057,0.002777,0.001172,0.0002262],"law":[0.01416,0.01386,0.01364,0.01034,0.00859,0.005483,0.002815,0.001292,0.0003872,3.988e-05]},{"run":"25","words":"25, by day","seen":[0.02829,0.02698,0.02616,0.02319,0.01846,0.01511,0.01135,0.007686,0.005627],"plumax":[0.005865,0.01185,0.0152,0.02388,0.02199,0.01915,0.01696,0.01318,0.007896,0.00255],"law":[0.02902,0.02301,0.02662,0.02214,0.01996,0.01784,0.01531,0.01086,0.006745,0.001964]},{"run":"58","words":"58, by night","seen":[0.2383,0.2084,0.1616,0.07432,0.006831,0.0,0.0,0.0,0.0],"plumax":[0.1861,0.1409,0.08303,0.03964,0.01078,0.001448,0.0,0.0,0.0,0.0],"law":[0.1658,0.1322,0.0891,0.0448,0.01316,0.0009987,0.0,0.0,0.0,0.0]}]}}`);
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

// ---- tutorial 5.2: gusts that change with height
const D = DATA, X = D.arcs, WHO = { day: `${D.releases.day} releases by day`, night: `${D.releases.night} at night` }, TINT = { plumax: "f4", flexpart: "f2", law: "f1", walk: "f3", letters: "ink" };
const SAID = { plumax: "plumax's recipe", flexpart: "FLEXPART's memory", law: "the gradient's recipe", walk: "the same, as a walk", letters: "Briggs' curves" };

// ---- how strong the gusts are, and how long they last
function recipes(box, alt) {
  const M = D.mixed, kinds = ["plumax", "flexpart", "law"], rows = [0.1, 1, 10, 100].map((v) => [v, short(v)]), first = nearest(M.z.map(lg), lg(2));
  views(box, ["how long a gust lasts", "how strong it is"], 0, [
    (h) => tower(h, alt, { z: M.z, log: true, first, zrows: rows, x: [-1.5, 2.6], xticks: [0.1, 1, 10, 100].map((v) => [lg(v), short(v)]), xlab: "memory of the gusts up and down, s", height: 290, lines: () => kinds.map((k) => ({ v: M.curves[k].memory.map(lg), colour: TINT[k] })), keys: kinds.map((k) => [TINT[k], SAID[k]]), tell: (i) => [`At ${short(M.z[i])} m a gust up or down lasts `, [`${times(M.curves.plumax.memory[i])} s in plumax`], `, ${times(M.curves.flexpart.memory[i])} s in FLEXPART and ${times(M.curves.law.memory[i])} s by the gradient.`] }),
    (h) => tower(h, alt, { z: M.z, log: true, first, zrows: rows, x: [0, 1.25], xticks: [0, 0.5, 1].map((v) => [v, num(v, 1)]), xlab: "gusts up and down, m/s (σ)", height: 290, lines: () => [{ v: M.curves.plumax.size, colour: "ink" }], keys: [["ink", "Hanna, the same in all three"]], tell: (i) => [`At ${short(M.z[i])} m the gusts up and down are `, [`${num(M.curves.plumax.size[i], 2)} m/s`], "."] }),
  ]);
}

// ---- air that is mixed must stay so
function mixed(box, alt) {
  const M = D.mixed, tools = make("div", box, "tools"), host = make("div", box), plans = { memory: "gusts with a memory", walk: "a walk" }; let who = "memory", help = 1, when = M.times.length - 2, go;
  const now = () => M.runs[who + (help ? "" : ", blind")][when], mid = M.edges.slice(1).map((v, i) => (v + M.edges[i]) / 2);
  const bars = (f) => now().map((v, i) => `<rect x="${f.X(0)}" y="${f.Y(M.edges[i + 1])}" width="${(f.X(Math.min(v, 2.4)) - f.X(0)).toFixed(1)}" height="${Math.max(f.Y(M.edges[i]) - f.Y(M.edges[i + 1]) - 1, 1).toFixed(1)}" fill="var(--f1)" opacity="0.6"/>`).join("");
  go = tower(host, alt, { z: mid, first: 0, y: [0, 1], zrows: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(v * M.top, 0)]), x: [0, 2.5], xticks: [0, 1, 2].map((v) => [v, String(v)]), xlab: "gas in the layer, over an even mixture", height: 290, lines: () => [{ v: mid.map(() => 1), colour: "ink", dash: true }], more: bars, keys: [["f1", "the gas in each layer"], ["ink", "evenly mixed"]], tell: (i) => [`Layer from ${num(M.edges[i] * M.top, 0)} to ${num(M.edges[i + 1] * M.top, 0)} m: `, [`${num(now()[i], 2)} times`], ` the gas of an even mixture, after ${M.times[when + 1] / 60} minutes.`] });
  pick(tools, Object.values(plans), 0, (k) => { who = Object.keys(plans)[k]; go(); }); pick(tools, ["with the push", "without it"], 0, (k) => { help = 1 - k; go(); }); pick(tools, M.times.slice(1).map((v) => `${v / 60} min`), when, (k) => { when = k; go(); });
}

// ---- the plain: gas at the samplers, said over measured
function plain(box, alt) {
  const sides = [0.25, 0.5, 1, 2, 4].map((v) => [lg(v), v < 1 ? `÷ ${1 / v}` : v === 1 ? "1" : `× ${v}`]), named = { plumax: "plumax", flexpart: "flexpart", law: D.law, walk: D.walk, letters: "letters" };
  views(box, Object.values(WHO), 0, Object.keys(WHO).map((g) => (h) => { const tools = make("div", h, "tools"), host = make("div", h), G = D.groups[g]; let who = "plumax", go; const R = () => G[named[who]];
    go = curves(host, alt, { x: X, log: true, first: 2, ticks: X.map((v) => [v, String(v)]), xlab: "metres downwind", ylab: "gas at 1.5 m: said over measured", y: [lg(0.17), lg(6)], rows: sides, lines: () => [{ y: X.map(() => lg(2)), colour: "muted", dash: true }, { y: X.map(() => lg(0.5)), colour: "muted", dash: true }, { y: R().by_arc.map(lg), lo: R().likely[0].map(lg), hi: R().likely[1].map(lg), colour: TINT[who] }], keys: [["ink", "the middle release, and 8 of 10 of them", "band"], ["muted", "a factor of two"]], tell: (i) => [`${SAID[who][0].toUpperCase() + SAID[who].slice(1)} at ${X[i]} m: `, [`${num(R().by_arc[i], 2)} times`], ` the measured gas. Over all arcs ${pc(R().twofold, 0)} are within a factor of two.`] });
    pick(tools, Object.values(SAID), 0, (k) => { who = Object.keys(SAID)[k]; go(); }); }));
}

// ---- the towers at 100 m
function towers(box, alt) {
  const T = D.towers, E = T.edges, mid = E.slice(1).map((v, i) => Math.sqrt(v * E[i])), lines = ["plumax", "law"];
  views(box, T.rows.map((r) => r.words), 0, T.rows.map((r) => (h) => { const at = (k) => r[k].map((v) => 1000 * v), most = Math.max(...at("seen"), ...lines.flatMap(at)), step = most > 120 ? 50 : most > 50 ? 20 : 10;
    tower(h, alt, { z: mid, first: 1, y: [0, 20], zrows: [0, 5, 10, 15, 20].map((v) => [v, String(v)]), x: [0, most * 1.05], xticks: range(0, most, step).map((v) => [v, num(v, 0)]), xlab: "gas over the leak, 0.001 s/m²", height: 280, lines: () => lines.map((k) => ({ v: at(k).map((v, i) => (mid[i] <= 20 ? v : null)), colour: TINT[k] })), more: (f) => T.heights.map((z, i) => dot(f.X(1000 * r.seen[i]), f.Y(z), "ink", 4)).join(""), keys: [["ink", "the samplers on the towers", "dot"], ...lines.map((k) => [TINT[k], SAID[k]])], tell: (i) => [`Release ${r.run}, ${num(mid[i], 1)} m up: `, [`${num(at("plumax")[i], 0)} by plumax's recipe`], `, ${num(at("law")[i], 0)} by the gradient's, and ${num(1000 * between(T.heights, r.seen, mid[i]), 0)} on the towers.`] }); }));
}

const FIGURES = { recipes, mixed, plain, towers };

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
