// The figures of 'ftm_optimal_estimation.md': written by geobench's reports/ftm-retrieval/draw.py.
const DATA = JSON.parse(`{"tight":168.1,"steps":{"gas":[0.0,25350.0,29870.0,29950.0,29950.0,29950.0,29950.0],"cost":[127300.0,1605.0,22.64,22.1,22.1,22.1,22.1],"share":[[0.9306,0.9316,0.9327,0.9338,0.935,0.9364,0.9378,0.9393,0.9408,0.9425,0.9442,0.9461,0.948,0.95,0.9521,0.9543,0.9565,0.9589,0.9613,0.9639,0.9665,0.9692,0.972,0.9749,0.9779,0.981,0.9842,0.9875,0.9909,0.9943,0.9979,1.002,1.005,1.009,1.013,1.017,1.022,1.026,1.03,1.035,1.039,1.044,1.049,1.054,1.059,1.064,1.069,1.075,1.08,1.086,1.092,1.098,1.104,1.11,1.116,1.123],[1.001,1.001,0.9998,0.9988,0.9973,0.9947,0.9924,0.9891,0.9841,0.9807,0.972,0.9711,0.9693,0.9749,0.9802,0.9851,0.9851,0.942,0.8249,0.9308,0.9701,0.9522,0.9375,0.9268,0.9014,0.887,0.8733,0.8497,0.8528,0.8412,0.82,0.8364,0.8441,0.8251,0.8422,0.8282,0.7841,0.7514,0.7366,0.7864,0.9187,0.8025,0.71,0.8458,0.839,0.7888,0.7093,0.6845,0.6901,0.751,0.861,0.8571,0.6751,0.7183,0.8394,0.8426],[0.9986,0.9986,0.9984,0.9981,0.997,0.9947,0.9927,0.9896,0.9843,0.9809,0.9714,0.9708,0.9693,0.9763,0.9828,0.9888,0.9892,0.9396,0.805,0.9265,0.9724,0.9518,0.9348,0.9224,0.8933,0.8764,0.8608,0.8342,0.837,0.8243,0.8006,0.8191,0.8279,0.8067,0.8254,0.8086,0.7587,0.7216,0.7046,0.7597,0.9095,0.7827,0.6744,0.8239,0.816,0.7589,0.6715,0.6438,0.6508,0.717,0.8385,0.8327,0.6358,0.6782,0.8102,0.8132],[0.9986,0.9986,0.9984,0.9981,0.997,0.9947,0.9928,0.9896,0.9843,0.9809,0.9713,0.9708,0.9692,0.9763,0.9828,0.9889,0.9892,0.9395,0.8046,0.9264,0.9724,0.9517,0.9347,0.9223,0.8931,0.8762,0.8606,0.8339,0.8366,0.824,0.8003,0.8188,0.8276,0.8064,0.825,0.8082,0.7582,0.7211,0.7041,0.7592,0.9093,0.7823,0.6737,0.8235,0.8156,0.7584,0.6708,0.6431,0.6501,0.7164,0.8381,0.8323,0.6351,0.6776,0.8097,0.8127],[0.9986,0.9986,0.9984,0.9981,0.997,0.9947,0.9928,0.9896,0.9843,0.9809,0.9713,0.9708,0.9692,0.9763,0.9828,0.9889,0.9892,0.9395,0.8046,0.9264,0.9724,0.9517,0.9347,0.9223,0.8931,0.8762,0.8606,0.8339,0.8366,0.824,0.8003,0.8188,0.8276,0.8064,0.825,0.8082,0.7582,0.7211,0.7041,0.7592,0.9093,0.7823,0.6737,0.8235,0.8156,0.7584,0.6708,0.6431,0.6501,0.7164,0.8381,0.8323,0.6351,0.6776,0.8097,0.8127],[0.9986,0.9986,0.9984,0.9981,0.997,0.9947,0.9928,0.9896,0.9843,0.9809,0.9713,0.9708,0.9692,0.9763,0.9828,0.9889,0.9892,0.9395,0.8046,0.9264,0.9724,0.9517,0.9347,0.9223,0.8931,0.8762,0.8606,0.8339,0.8366,0.824,0.8003,0.8188,0.8276,0.8064,0.825,0.8082,0.7582,0.7211,0.7041,0.7592,0.9093,0.7823,0.6737,0.8235,0.8156,0.7584,0.6708,0.6431,0.6501,0.7164,0.8381,0.8323,0.6351,0.6776,0.8097,0.8127],[0.9986,0.9986,0.9984,0.9981,0.997,0.9947,0.9928,0.9896,0.9843,0.9809,0.9713,0.9708,0.9692,0.9763,0.9828,0.9889,0.9892,0.9395,0.8046,0.9264,0.9724,0.9517,0.9347,0.9223,0.8931,0.8762,0.8606,0.8339,0.8366,0.824,0.8003,0.8188,0.8276,0.8064,0.825,0.8082,0.7582,0.7211,0.7041,0.7592,0.9093,0.7823,0.6737,0.8235,0.8156,0.7584,0.6708,0.6431,0.6501,0.7164,0.8381,0.8323,0.6351,0.6776,0.8097,0.8127]],"seen":[0.9953,0.9971,0.9968,1.002,0.994,0.9975,0.9935,0.9894,0.9857,0.9771,0.9717,0.9733,0.9718,0.9749,0.9843,0.9907,0.988,0.94,0.8051,0.9301,0.9747,0.9495,0.9337,0.9244,0.894,0.8767,0.8611,0.8321,0.834,0.8235,0.8003,0.8195,0.8254,0.8082,0.8233,0.8069,0.757,0.7197,0.7036,0.7611,0.9049,0.7842,0.6736,0.8235,0.8158,0.7561,0.6678,0.6444,0.6533,0.7195,0.8361,0.8275,0.6331,0.6821,0.8152,0.818],"sd":221.0},"honest":[{"gas":0.0,"tight":{"mean":-0.1116,"scatter":85.14,"sd":118.7,"data":0.5013,"inside":0.838},"wide":{"mean":0.01234,"scatter":169.8,"sd":167.7,"data":1.0,"inside":0.6867}},{"gas":500.0,"tight":{"mean":250.2,"scatter":83.99,"sd":118.9,"data":0.4997,"inside":0.06475},"wide":{"mean":501.3,"scatter":168.9,"sd":168.8,"data":1.0,"inside":0.677}},{"gas":1000.0,"tight":{"mean":497.9,"scatter":84.68,"sd":119.1,"data":0.4981,"inside":0.0},"wide":{"mean":1001.0,"scatter":171.7,"sd":169.9,"data":1.0,"inside":0.6725}},{"gas":3000.0,"tight":{"mean":1467.0,"scatter":83.28,"sd":119.9,"data":0.4919,"inside":0.0},"wide":{"mean":2998.0,"scatter":174.2,"sd":174.1,"data":1.0,"inside":0.6863}},{"gas":10000.0,"tight":{"mean":4655.0,"scatter":81.34,"sd":122.1,"data":0.4729,"inside":0.0},"wide":{"mean":9999.0,"scatter":187.4,"sd":187.9,"data":1.0,"inside":0.6795}}],"nm":[2111.89,2116.86,2121.84,2126.82,2131.79,2136.77,2141.74,2146.72,2151.69,2156.67,2161.64,2166.61,2171.59,2176.56,2181.53,2186.51,2191.48,2196.45,2201.42,2206.39,2211.36,2216.34,2221.31,2226.28,2231.25,2236.22,2241.18,2246.15,2251.12,2256.09,2261.06,2266.02,2270.99,2275.96,2280.92,2285.89,2290.86,2295.82,2300.79,2305.75,2310.72,2315.68,2320.65,2325.61,2330.57,2335.53,2340.5,2345.46,2350.42,2355.38,2360.35,2365.31,2370.27,2375.23,2380.19,2385.15],"plume":3000.0,"pixels":4000,"shown":{"tight":[1503.0,1498.0,1562.0,1460.0,1321.0,1473.0,1511.0,1451.0,1494.0,1437.0,1423.0,1524.0,1476.0,1468.0,1425.0,1534.0,1543.0,1458.0,1482.0,1587.0,1408.0,1388.0,1556.0,1591.0,1466.0,1506.0,1378.0,1654.0,1411.0,1470.0,1457.0,1463.0,1387.0,1409.0,1350.0,1501.0,1571.0,1511.0,1492.0,1470.0,1624.0,1470.0,1524.0,1595.0,1425.0,1524.0,1376.0,1474.0,1477.0,1389.0,1597.0,1565.0,1318.0,1474.0,1471.0,1511.0,1331.0,1411.0,1516.0,1604.0],"wide":[3079.0,3062.0,3197.0,2983.0,2689.0,3011.0,3088.0,2963.0,3053.0,2932.0,2903.0,3112.0,3015.0,3000.0,2909.0,3142.0,3152.0,2981.0,3026.0,3248.0,2872.0,2832.0,3186.0,3255.0,2995.0,3080.0,2809.0,3394.0,2878.0,2999.0,2971.0,2991.0,2827.0,2877.0,2754.0,3066.0,3211.0,3094.0,3050.0,3006.0,3325.0,3012.0,3117.0,3270.0,2911.0,3115.0,2814.0,3013.0,3020.0,2836.0,3270.0,3205.0,2685.0,3016.0,3006.0,3084.0,2711.0,2884.0,3099.0,3279.0]},"layers":{"edges":[0.0,1.0,2.0,3.0,4.0,6.0,8.0,11.0,15.0,20.0],"broad":{"kernel":[[0.1408,0.1214,0.1031,0.08703,0.1327,0.08801,0.07216,0.03932,0.01976,0.01135],[0.1602,0.1389,0.1187,0.1009,0.1557,0.1057,0.09061,0.05266,0.02758,0.01551],[0.1642,0.1435,0.1237,0.1061,0.1666,0.1164,0.1055,0.06576,0.03594,0.01987],[0.1594,0.1405,0.1224,0.1062,0.1699,0.1227,0.1173,0.07798,0.04423,0.02422],[0.1486,0.133,0.1179,0.1041,0.1715,0.1298,0.1333,0.09539,0.0564,0.03074],[0.1211,0.1111,0.1012,0.09192,0.158,0.1273,0.1421,0.11,0.06814,0.03744],[0.09283,0.08816,0.08321,0.07811,0.1409,0.1209,0.1453,0.1201,0.07757,0.04344],[0.06642,0.06547,0.06403,0.06206,0.1169,0.1056,0.1341,0.1169,0.07905,0.04602],[0.05024,0.05058,0.0504,0.04968,0.09566,0.08863,0.1154,0.1038,0.07276,0.0439],[0.0415,0.04201,0.04207,0.04166,0.08068,0.07527,0.09865,0.08984,0.06401,0.0393]],"column":[1.066,1.057,1.045,1.032,1.01,0.9742,0.9216,0.8411,0.7462,0.6595],"freedom":1.183},"fine":{"kernel":[[0.3145,0.2381,0.1739,0.1212,0.1203,0.01147,-0.08303,-0.08305,-0.008111,0.03988],[0.3178,0.2481,0.188,0.1377,0.1566,0.04568,-0.04414,-0.06783,-0.01989,0.01847],[0.2726,0.223,0.1785,0.1399,0.185,0.08974,0.02396,-0.02971,-0.03035,-0.01389],[0.2073,0.182,0.1568,0.1332,0.2036,0.1323,0.09891,0.01891,-0.0335,-0.04307],[0.1116,0.1192,0.1209,0.1185,0.2205,0.1859,0.2018,0.09367,-0.02572,-0.07244],[0.003053,0.03902,0.06583,0.08425,0.2013,0.2125,0.2856,0.1822,0.02222,-0.05934],[-0.06532,-0.01962,0.01786,0.04664,0.1544,0.1987,0.3097,0.2526,0.1088,0.01228],[-0.06003,-0.03332,-0.01001,0.01079,0.0711,0.1175,0.2161,0.268,0.2436,0.1754],[-0.0204,-0.01809,-0.01496,-0.007901,0.006319,0.03659,0.09837,0.2371,0.3303,0.3032],[0.0005911,-0.007329,-0.01292,-0.01242,-0.01693,0.002476,0.04224,0.2015,0.3337,0.3268]],"column":[0.9824,0.9946,1.002,1.009,1.017,1.021,1.011,0.9917,0.9515,0.8922],"freedom":2.542}}}`);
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

// ---- tutorial 15.1: optimal estimation
const D = DATA, X = D.nm, waves = [2150, 2200, 2250, 2300, 2350].map((v) => [v, count(v)]), ends = [X[0] - 4, X.at(-1) + 4];
const bell = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2), wide = D.honest[0].wide.sd;

// ---- a guess and a measurement, and the compromise
function opinions(box, alt) {
  const tools = make("div", box, "tools"), g = slider(tools, "The guess: 0 ppm m, give or take", lg(50), lg(20000), 0.01, lg(D.tight), (v) => about(10 ** v)), t = slider(tools, "The light says", 0, 5000, 50, 3000, (v) => `${count(v)} ppm m`); let f, s, a, m, e;
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [-1200, 6200], [0, 1.12], { yticks: [], left: 12, xticks: [0, 2000, 4000, 6000].map((v) => [v, count(v)]), x: "methane in the plume, ppm m", y: "how well each value fits (top = 1)" }); const xs = range(-1200, 6200, 10), px = xs.map(f.X), hill = (c, sd, ink_, w) => { const y = xs.map((x) => f.Y(bell(x, c, sd))); return fill(area(px, y, px.map(() => f.Y(0))), ink_, 0.16) + line(path(px, y), ink_, w); }; return [H, f.s + hill(0, s, "f4", 1.8) + hill(t.value, wide, "f1", 1.8) + hill(m, e, "ink", 2.4)]; });
  key(box, [["f4", "the guess"], ["f1", "the light"], ["ink", "the answer"]]); const out = quiet(box);
  const go = () => { g.put(); t.put(); s = 10 ** g.value; a = s * s / (s * s + wide * wide); m = a * t.value; e = Math.sqrt(a) * wide; p.redraw(); say(out, "The answer is ", [`${count(m)} ± ${count(e)} ppm m`], ". It takes ", [pc(a, 0)], ` of what the light says, and ${pc(1 - a, 0)} of the guess.`); };
  g.input.oninput = t.input.oninput = go; go();
}

// ---- the walk to a strong plume
function walk(box, alt) {
  const S = D.steps, tools = make("div", box, "tools"), s = slider(tools, "Step", 0, 3, 1, 0, (v) => (v ? count(v) : "the guess")); let f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, ends, [0.52, 1.14], { yticks: [], left: 46, xticks: waves, x: "wavelength, nm", y: "light, against the same ground without gas" }); const px = X.map(f.X); return [H, f.s + rules(f, W, [0.6, 0.8, 1].map((v) => [v, pc(v, 0)])) + line(path(px, S.share[s.value].map(f.Y)), "f4", 2.4) + S.seen.map((v, k) => dot(px[k], f.Y(v), "f1", 2.8)).join("")]; });
  key(box, [["f1", "the light that arrived", "dot"], ["f4", "the light that the model makes"]]); const out = quiet(box);
  const go = () => { s.put(); p.redraw(); say(out, "The model has ", [`${about(S.gas[s.value])} ppm m`], " of gas in it, and the cost is ", [about(S.cost[s.value])], s.value === 3 ? ". Another step changes nothing." : "."); }; s.input.oninput = go; go();
}

// ---- many pixels with the same plume
function honest(box, alt) {
  const names = ["tight", "wide"], rows = D.honest.find((r) => r.gas === D.plume), tools = make("div", box, "tools"); let n = "tight", f;
  const p = plot(box, alt, (W) => { const H = 270, v = D.shown[n], e = rows[n].sd; f = frame(W, H, [-1, v.length], [0, 3900], { yticks: [], left: 48, xticks: [], x: `${v.length} made-up pixels with the same plume`, y: "methane, ppm m" }); return [H, f.s + rules(f, W, [0, 1000, 2000, 3000].map((k) => [k, count(k)])) + line(path([f.X(-1), f.X(v.length)], [f.Y(D.plume), f.Y(D.plume)]), "ink", 2) + v.map((x, k) => { const ok = Math.abs(x - D.plume) < e, c = ok ? "f4" : "f1"; return line(path([f.X(k), f.X(k)], [f.Y(x - e), f.Y(x + e)]), c, 2) + dot(f.X(k), f.Y(x), c, 3); }).join("")]; });
  key(box, [["ink", "the truth"], ["f4", "its error bar reaches the truth"], ["f1", "it doesn't"]]); const out = quiet(box);
  pick(tools, ["a guess for clean air", "a wide guess"], 0, (k) => { n = names[k]; const r = rows[n]; p.redraw(); say(out, `The ${count(D.pixels)} pixels read ${count(r.mean)} ppm m on average, each `, [`±\u00a0${count(r.sd)}`], ". The error bar holds the truth in ", [pc(r.inside, r.inside < 0.01 ? 0 : 0)], " of them."); });
}

// ---- gas in one layer, and where the answer puts it
function smear(box, alt) {
  const L = D.layers, E = L.edges, n = E.length, TOP = 27, tops = [...E.slice(1), TOP], ADD = 0.3, tools = make("div", box, "tools"), words = ["5.3 nm wide, like Tanager-1", "0.25 nm, like TROPOMI"], keys = ["broad", "fine"]; let w = 0, f; const k = slider(tools, "30 % more methane", 0, n - 1, 1, 0, (i) => (i === n - 1 ? `above ${E[i]} km` : `from ${E[i]} to ${tops[i]} km`));
  const block = (v, colour, o) => v.map((x, i) => { const a = f.X(0), b = f.X(x); return `<rect x="${Math.min(a, b).toFixed(1)}" width="${Math.abs(b - a).toFixed(1)}" y="${f.Y(tops[i]).toFixed(1)}" height="${(f.Y(E[i]) - f.Y(tops[i]) - 1).toFixed(1)}" fill="var(--${colour})" opacity="${o}"/>`; }).join("");
  const p = plot(box, alt, (W) => { const H = 300, A = L[keys[w]].kernel; f = frame(W, H, [-0.06, 0.32], [0, TOP], { yticks: [], left: 44, xticks: [0, 0.1, 0.2, 0.3].map((v) => [v, pc(v, 0)]), x: "methane more than the guess", y: "altitude" }); return [H, f.s + rules(f, W, [0, 5, 10, 15, 20].map((v) => [v, `${v} km`])) + block(E.map((_, i) => (i === k.value ? ADD : 0)), "f1", 0.3) + block(A.map((r) => r[k.value] * ADD), "f4", 0.85)]; });
  key(box, [["f1", "the truth", "band"], ["f4", "the answer"]]); const out = quiet(box), go = () => { k.put(); p.redraw(); const I = L[keys[w]], i = k.value; say(out, "The answer finds ", [pc(I.kernel[i][i], 0)], " of it in the right layer, and ", [pc(I.column[i], 0)], " of it somewhere in the column. This instrument knows ", [num(I.freedom, 1)], " numbers about the methane."); };
  k.input.oninput = go; pick(tools, words, 0, (v) => { w = v; go(); });
}

const FIGURES = { opinions, walk, honest, smear };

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
