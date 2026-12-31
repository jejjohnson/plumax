// The figures of 'ftm_who_sees_what.md': written by geobench's reports/ftm-instrument/draw.py.
const DATA = JSON.parse(`{"satellites":{"TROPOMI":{"family":"global","pixel":[5500,7000],"swath":2600,"back":1,"fwhm":0.25,"precision":[0.8,0.8],"limit":[8000,25000],"free":true,"flies":true,"half":[16150.0,16150.0],"there":[16150.0,16150.0],"middle":16150.0,"width":6205.0,"basin":{"plumes":2.984e-08,"gas":3.413e-07},"field":{"noise":15.2,"random":0.9431,"average":1.789,"across":6.75,"pixels":259.7,"side":100000.0}},"GOSAT":{"family":"global","pixel":[8900,8900],"swath":null,"back":3,"fwhm":0.06,"precision":[0.7,0.7],"limit":null,"free":true,"flies":true,"half":[20270.0,20270.0],"there":null,"middle":20270.0,"width":8900.0,"basin":{"plumes":1.81e-09,"gas":2.086e-08},"field":{"noise":13.3,"random":1.184,"average":1.78,"across":6.75,"pixels":126.2,"side":100000.0}},"MethaneSAT":{"family":"area","pixel":[110,400],"swath":220,"back":3.5,"fwhm":0.24,"precision":[1.05,1.6],"limit":[500,500],"free":false,"flies":false,"half":[716.7,1092.0],"there":[382.3,582.5],"middle":884.7,"width":209.8,"basin":{"plumes":0.0677,"gas":0.2613},"field":{"noise":24.63,"random":0.05166,"average":2.463,"across":6.75,"pixels":227300.0,"side":100000.0}},"CO2M":{"family":"area","pixel":[2000,2000],"swath":250,"back":5,"fwhm":0.3,"precision":[0.6,0.6],"limit":null,"free":true,"flies":false,"half":[3905.0,3905.0],"there":null,"middle":3905.0,"width":2000.0,"basin":{"plumes":0.001105,"gas":0.01025},"field":{"noise":11.4,"random":0.228,"average":1.163,"across":6.75,"pixels":2500.0,"side":100000.0}},"Sentinel-2":{"family":"point","pixel":[20,20],"swath":290,"back":5,"fwhm":200,"precision":[30,90],"limit":[1050,25000],"free":true,"flies":true,"half":[1952.0,5857.0],"there":[1952.0,5857.0],"middle":3382.0,"width":20.0,"basin":{"plumes":0.001922,"gas":0.0168},"field":{"noise":987.3,"random":0.1975,"average":98.73,"across":6.75,"pixels":25000000.0,"side":100000.0}},"Landsat 8/9":{"family":"point","pixel":[30,30],"swath":185,"back":8,"fwhm":200,"precision":[30,90],"limit":[1390,25000],"free":true,"flies":true,"half":[2929.0,8786.0],"there":[2929.0,8786.0],"middle":5073.0,"width":30.0,"basin":{"plumes":0.0003407,"gas":0.003431},"field":{"noise":987.3,"random":0.2962,"average":98.73,"across":6.75,"pixels":11110000.0,"side":100000.0}},"PRISMA":{"family":"point","pixel":[30,30],"swath":30,"back":4,"fwhm":10,"precision":[3,9],"limit":[414,2000],"free":false,"flies":true,"half":[292.9,878.6],"there":[292.9,878.6],"middle":507.3,"width":30.0,"basin":{"plumes":0.1673,"gas":0.4544},"field":{"noise":98.73,"random":0.09873,"average":9.873,"across":2.025,"pixels":1000000.0,"side":30000.0}},"EnMAP":{"family":"point","pixel":[30,30],"swath":30,"back":4,"fwhm":10,"precision":[3,9],"limit":[1000,1100],"free":false,"flies":true,"half":[292.9,878.6],"there":[292.9,878.6],"middle":507.3,"width":30.0,"basin":{"plumes":0.1673,"gas":0.4544},"field":{"noise":98.73,"random":0.09873,"average":9.873,"across":2.025,"pixels":1000000.0,"side":30000.0}},"EMIT":{"family":"point","pixel":[60,60],"swath":80,"back":3,"fwhm":9,"precision":[2,6],"limit":[700,2220],"free":true,"flies":true,"half":[390.5,1171.0],"there":[390.5,1171.0],"middle":676.4,"width":60.0,"basin":{"plumes":0.1073,"gas":0.351},"field":{"noise":65.82,"random":0.04936,"average":6.582,"across":5.4,"pixels":1778000.0,"side":80000.0}},"GHGSat":{"family":"point","pixel":[25,25],"swath":12,"back":4,"fwhm":0.3,"precision":[1.08,1.52],"limit":[99,460],"free":false,"flies":true,"half":[87.86,123.7],"there":[87.86,123.7],"middle":104.2,"width":25.0,"basin":{"plumes":0.768,"gas":0.9378},"field":{"noise":24.34,"random":0.05072,"average":2.435,"across":0.8099,"pixels":230400.0,"side":12000.0}},"Tanager-1":{"family":"point","pixel":[30,30],"swath":19,"back":7,"fwhm":5.5,"precision":[0.94,1.86],"limit":[64,126],"free":false,"flies":true,"half":[91.77,181.6],"there":[91.77,181.6],"middle":129.1,"width":30.0,"basin":{"plumes":0.6919,"gas":0.9037},"field":{"noise":25.12,"random":0.03967,"average":2.513,"across":1.282,"pixels":401100.0,"side":19000.0}}},"spread":0.3736,"factor":1.562,"column":0.01043,"ppb":1900.0,"wind":3.0,"days":[0.1,0.1122,0.1259,0.1413,0.1585,0.1778,0.1995,0.2239,0.2512,0.2818,0.3162,0.3548,0.3981,0.4467,0.5012,0.5623,0.631,0.7079,0.7943,0.8913,1.0,1.122,1.259,1.413,1.585,1.778,1.995,2.239,2.512,2.818,3.162,3.548,3.981,4.467,5.012,5.623,6.31,7.079,7.943,8.913,10.0,11.22,12.59,14.13,15.85,17.78,19.95,22.39,25.12,28.18,31.62,35.48,39.81,44.67,50.12,56.23,63.1,70.79,79.43,89.13,100.0],"clock":{"TROPOMI":[0.07,0.07854,0.08812,0.09888,0.1109,0.1245,0.1397,0.1567,0.1758,0.1973,0.2214,0.2484,0.2787,0.3127,0.3508,0.3936,0.4417,0.4956,0.556,0.6239,0.7,0.7256,0.7544,0.7866,0.8228,0.8634,0.909,0.925,0.9422,0.9616,0.9761,0.9834,0.9915,0.9945,0.9976,0.9986,0.9994,0.9998,0.9999,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"MethaneSAT":[0.02,0.02244,0.02518,0.02825,0.0317,0.03557,0.03991,0.04477,0.05024,0.05637,0.06325,0.07096,0.07962,0.08934,0.1002,0.1125,0.1262,0.1416,0.1589,0.1783,0.2,0.2244,0.2518,0.2825,0.317,0.3557,0.3991,0.4477,0.5024,0.5637,0.6325,0.7029,0.7289,0.758,0.7907,0.8274,0.8686,0.9114,0.927,0.9444,0.964,0.9769,0.9843,0.9921,0.9949,0.9977,0.9988,0.9995,0.9998,0.9999,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"Sentinel-2":[0.014,0.01571,0.01762,0.01978,0.02219,0.0249,0.02793,0.03134,0.03517,0.03946,0.04427,0.04967,0.05574,0.06254,0.07017,0.07873,0.08833,0.09911,0.1112,0.1248,0.14,0.1571,0.1762,0.1978,0.2219,0.249,0.2793,0.3134,0.3517,0.3946,0.4427,0.4967,0.5574,0.6254,0.7005,0.7262,0.755,0.7873,0.8236,0.8643,0.91,0.9254,0.9426,0.962,0.9762,0.9835,0.9917,0.9946,0.9976,0.9987,0.9994,0.9998,0.9999,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"EMIT":[0.02333,0.02618,0.02937,0.03296,0.03698,0.04149,0.04656,0.05224,0.05861,0.06576,0.07379,0.08279,0.09289,0.1042,0.1169,0.1312,0.1472,0.1652,0.1853,0.208,0.2333,0.2618,0.2937,0.3296,0.3698,0.4149,0.4656,0.5224,0.5861,0.6576,0.7114,0.7384,0.7687,0.8027,0.8408,0.8836,0.9165,0.9327,0.9508,0.9712,0.9793,0.987,0.993,0.9959,0.9981,0.9991,0.9996,0.9999,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"GHGSat":[0.0175,0.01964,0.02203,0.02472,0.02774,0.03112,0.03492,0.03918,0.04396,0.04932,0.05534,0.06209,0.06967,0.07817,0.08771,0.09841,0.1104,0.1239,0.139,0.156,0.175,0.1964,0.2203,0.2472,0.2774,0.3112,0.3492,0.3918,0.4396,0.4932,0.5534,0.6209,0.6967,0.7245,0.7531,0.7852,0.8213,0.8617,0.907,0.9244,0.9415,0.9607,0.9758,0.983,0.9912,0.9944,0.9975,0.9986,0.9994,0.9998,0.9999,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"Tanager-1":[0.01,0.01122,0.01259,0.01413,0.01585,0.01778,0.01995,0.02239,0.02512,0.02818,0.03162,0.03548,0.03981,0.04467,0.05012,0.05623,0.0631,0.07079,0.07943,0.08913,0.1,0.1122,0.1259,0.1413,0.1585,0.1778,0.1995,0.2239,0.2512,0.2818,0.3162,0.3548,0.3981,0.4467,0.5012,0.5623,0.631,0.7024,0.7283,0.7574,0.79,0.8266,0.8677,0.9111,0.9266,0.944,0.9636,0.9767,0.9841,0.992,0.9948,0.9977,0.9987,0.9995,0.9998,0.9999,1.0,1.0,1.0,1.0,1.0]},"clear":0.7,"calibrated":"GHGSat","curve":[10.0,11.22,12.59,14.13,15.85,17.78,19.95,22.39,25.12,28.18,31.62,35.48,39.81,44.67,50.12,56.23,63.1,70.79,79.43,89.13,100.0,112.2,125.9,141.3,158.5,177.8,199.5,223.9,251.2,281.8,316.2,354.8,398.1,446.7,501.2,562.3,631.0,707.9,794.3,891.3,1000.0,1122.0,1259.0,1413.0,1585.0,1778.0,1995.0,2239.0,2512.0,2818.0,3162.0,3548.0,3981.0,4467.0,5012.0,5623.0,6310.0,7079.0,7943.0,8913.0,10000.0,11220.0,12590.0,14130.0,15850.0,17780.0,19950.0,22390.0,25120.0,28180.0,31620.0,35480.0,39810.0,44670.0,50120.0,56230.0,63100.0,70790.0,79430.0,89130.0,100000.0],"gas":[0.9999,0.9999,0.9999,0.9999,0.9998,0.9997,0.9997,0.9995,0.9993,0.9989,0.9988,0.9981,0.9965,0.9951,0.9938,0.9914,0.9882,0.9837,0.9781,0.9693,0.9588,0.9446,0.9294,0.9048,0.8825,0.8519,0.8126,0.783,0.7373,0.6857,0.6376,0.5908,0.5383,0.4951,0.4469,0.4054,0.3642,0.3375,0.3013,0.2562,0.2109,0.1648,0.1424,0.1001,0.08774,0.06911,0.04412,0.03815,0.02542,0.01802,0.009658,0.009658,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"edge":6.75,"made":{"emission":4.0,"size":100.0},"permian":{"plumes":1222,"middle":202.5,"total":373000.0,"rates":[5.312,22.07,33.1,37.23,40.36,46.2,51.57,56.18,60.6,64.25,67.49,71.97,75.36,79.53,82.93,86.01,88.32,92.77,96.53,98.72,101.1,105.4,107.3,110.5,115.1,119.4,122.4,124.0,127.5,129.7,132.0,134.2,137.1,141.0,143.4,146.4,150.8,156.1,158.9,163.3,165.6,169.7,172.7,176.5,179.5,182.7,184.9,189.6,193.1,196.8,202.5,208.6,214.4,218.1,224.4,227.6,232.4,234.2,242.4,247.5,251.4,259.3,264.1,269.3,274.4,277.5,286.1,290.8,298.6,303.6,309.8,318.1,324.9,341.7,349.9,354.8,364.5,378.8,386.5,395.7,414.2,428.9,443.5,459.9,472.8,493.7,515.6,549.6,567.7,590.7,638.2,697.6,756.9,820.5,865.2,936.5,1052.0,1125.0,1289.0,1752.0,3603.0]},"stubborn":0.1,"start":{"picture":[24,13],"source":3,"grow":[0.08,0.0001],"leak":1000.0,"who":{"rate":500.0,"wind":3.0,"days":10.0}}}`);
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


function normals(seed) { let a = seed >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); }
const erf = (x) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x < 0 ? -y : y; };
const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
const quantile = (sorted, q) => { const at = q * (sorted.length - 1), i = Math.floor(at); return sorted[i] + (at - i) * ((sorted[i + 1] ?? sorted[i]) - sorted[i]); };
const upright = (f, H, x, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--${colour})" stroke-width="1.5" ${more}/>`;
const arrows = (svg, move) => { svg.setAttribute("tabindex", "0"); svg.addEventListener("keydown", (e) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); move(d); } }); };
const nearest = (xs, v) => xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0);
// ---- what the figures of chapter 7 share: the GEV of a year with its covariate, a cloud of days, and a map of the cells of Iberia
const both = (b, d = 1) => `${num(b[1], d)} to ${num(b[2], d)}`;
const rangeOf = (values) => { const s = Float64Array.from(values).sort(); return [0.5, 0.05, 0.95].map((q) => quantile(s, q)); };   // median, and the two ends of 90 %
const inBox = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const signed = (v, d = 1) => (v > 0 ? "+" : "") + num(v, d);
const mix = (c, t) => `color-mix(in oklab, var(--${c}) ${Math.round(100 * clamp(t, 0, 1))}%, var(--panel))`;
const twoWays = (t) => mix(t < 0 ? "f4" : "f1", Math.abs(t));   // blue below zero, orange above
// a map of the cells, rows from south to north; `shade(c)` is the colour of a cell, `ends` the colours and the words of the scale
function chart(parent, alt, M, ends, shade, over = () => "") {
  const ROW = unpack(M.row, Uint8Array), COL = unpack(M.column, Uint8Array), ROWS = Math.max(...ROW) + 1, COLS = Math.max(...COL) + 1, index = new Int16Array(ROWS * COLS).fill(-1), f = {}; ROW.forEach((r, c) => { index[r * COLS + COL[c]] = c; });
  const p = plot(parent, alt, (W) => {
    const wide = Math.min(W, 520), w = wide / COLS, h = w / Math.cos((40 * Math.PI) / 180), T = 40, H = T + ROWS * h + 4, [from, to, low, high, name] = ends(); Object.assign(f, { w, h, x: (c) => (COL[c] + 0.5) * w, y: (c) => T + (ROWS - ROW[c] - 0.5) * h, T });
    let s = text(0, 11, name, "start"); for (let i = 0; i < 40; i++) s += `<rect x="${(i * wide) / 80}" y="17" width="${wide / 80 + 0.5}" height="7" style="fill:${twoWays(from + ((to - from) * i) / 39)}"/>`; s += text(0, 36, low, "start") + text(wide / 2, 36, high, "end");
    for (let c = 0; c < ROW.length; c++) s += `<rect x="${(COL[c] * w).toFixed(1)}" y="${(f.y(c) - h / 2).toFixed(1)}" width="${(w + 0.4).toFixed(1)}" height="${(h + 0.4).toFixed(1)}" shape-rendering="crispEdges" style="fill:${twoWays(shade(c))}"/>`;
    return [H, s + over(f)];
  });
  p.svg.style.cursor = "crosshair"; p.svg.style.touchAction = "manipulation";
  const lat = (c) => M.corner[0] + ROW[c] / 4, lon = (c) => M.corner[1] + COL[c] / 4;
  const onCell = (act) => p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), col = Math.floor(x / f.w), row = ROWS - 1 - Math.floor((y - f.T) / f.h), c = col >= 0 && col < COLS && row >= 0 && row < ROWS ? index[row * COLS + col] : -1; if (c >= 0) act(c); });
  const near = (la, lo) => ROW.reduce((b, _, c) => (Math.hypot(lat(c) - la, lon(c) - lo) < Math.hypot(lat(b) - la, lon(b) - lo) ? c : b), 0);
  return { ...p, f, onCell, near, count: ROW.length, named: (c) => { const [k, d] = Object.entries(M.places).map(([k, [a, b]]) => [k, Math.hypot(lat(c) - a, lon(c) - b)]).sort((a, b) => a[1] - b[1])[0]; return d < 0.13 ? `the cell of ${k[0].toUpperCase()}${k.slice(1)}` : `${num(lat(c), 1)}° N, ${num(Math.abs(lon(c)), 1)}° ${lon(c) < 0 ? "W" : "E"}`; } };
}
const ringed = (f, c) => ["paper", "ink"].map((k, i) => `<circle cx="${f.x(c).toFixed(1)}" cy="${f.y(c).toFixed(1)}" r="6" fill="none" stroke="var(--${k})" stroke-width="${i ? 2.2 : 4.5}"/>`).join("");

// ---- what the figures of chapter 24 share
const pc = (v, d = 0) => `${num(100 * v, d)} %`;
const short = (v) => count(+v.toPrecision(2));
const long = (v) => (v == null || v > 1e8 ? "over 100 million" : v > 1e6 ? `${num(v / 1e6, v < 1e7 ? 1 : 0)} million` : v < 20 ? num(v, 1) : short(v));   // a return period
const span = (q, words = long) => `${words(q[1])} to ${words(q[2])}`;
const lg = (v) => Math.log10(Math.max(v ?? 1e9, 1e-12));
const POWER = ["1", "10", "100", "1,000", "10,000", "100,000", "a million", "10 million", "100 million"], powers = (a, b, step = 1) => range(a, b, step).map((k) => [k, POWER[k]]);
const across = (f, W, y, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(y).toFixed(1)}" y2="${f.Y(y).toFixed(1)}" stroke="var(--${colour})" stroke-width="1.4" ${more}/>`;
const bar = (f, x, w, v, colour, o = 1, from = 0) => `<rect x="${x.toFixed(1)}" y="${Math.min(f.Y(v), f.Y(from)).toFixed(1)}" width="${Math.max(w, 0.6).toFixed(1)}" height="${Math.abs(f.Y(from) - f.Y(v)).toFixed(1)}" fill="var(--${colour})" opacity="${o}"/>`;
// rows with a name, a middle and a range on one scale: [name, [middle, low, high], colour]
function rows(parent, alt, entries, o) {   // `o` is read at each drawing: { scale, low, high, ticks, words, mark }
  return plot(parent, alt, (W) => { const { scale = (v) => v, low, high, ticks, words, mark = () => null } = o, E = entries(), h = 38, L = 6, R = 14, T = 4, H = T + E.length * h + 36, X = (v) => L + clamp((scale(v) - scale(low)) / (scale(high) - scale(low)), 0, 1) * (W - L - R); let s = ticks.map(([v, w], n) => `<line x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${H - 32}" stroke="var(--rule)"/>` + text(X(v), H - 19, w, n ? (n === ticks.length - 1 ? "end" : "middle") : "start")).join("") + text(W / 2, H - 3, words); const m = mark(); if (m != null) s += `<line x1="${X(m)}" x2="${X(m)}" y1="${T}" y2="${H - 32}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    E.forEach(([name, q, colour], n) => { const y = T + n * h; s += text(L, y + 13, name, "start", "ink"); if (q.length > 1) s += `<line x1="${X(q[1]).toFixed(1)}" x2="${X(q[2]).toFixed(1)}" y1="${y + 25}" y2="${y + 25}" stroke="var(--${colour})" stroke-width="5" opacity="0.35" stroke-linecap="round"/>`; s += dot(X(q[0]), y + 25, colour, 5); }); return [H, s]; });
}

// ---- tutorial 10.3: eleven satellites, and what each of them can see
const SAT = DATA.satellites, NAMES = Object.keys(SAT), KIND = { global: "f4", area: "f3", point: "f1" }, hue = (n) => KIND[SAT[n].family], KEYS = [["f4", "global mapper", "dot"], ["f3", "area mapper", "dot"], ["f1", "point imager", "dot"]];
const rateOf = (v) => (v >= 9950 ? `${num(v / 1000, 0)} t/h` : `${count(+v.toPrecision(3))} kg/h`), metres = (v) => (v >= 995 ? `${num(v / 1000, v < 9950 ? 1 : 0)} km` : `${num(v, 0)} m`), ppb = (v) => `${v < 10 ? num(v, 1) : count(+v.toPrecision(2))} ppb`;
const below = (z) => (1 + erf(z / Math.SQRT2)) / 2;
const sees = (rate, half) => below(Math.log(rate / half) / DATA.spread), passes = (days, back, chance) => { const n = Math.floor(days / back); return 1 - (1 - chance) ** n * (1 - (days / back - n) * chance); };
const chips = (box, names, first, act) => choose(box, names.map((n) => [n, n]), first, act), decades = (a, b, words) => range(a, b, 1).map((k) => [k, words(10 ** k)]);

// ---- the same leak, pixel by pixel
function same_leak(box, alt) {
  const [nx, ny] = DATA.start.picture, from = DATA.start.source, [a, b] = DATA.start.grow; let who = "GHGSat", seed = 1, f;
  const show = chips(box, ["TROPOMI", "MethaneSAT", "Sentinel-2", "EMIT", "GHGSat", "Tanager-1"], who, (n) => { who = n; go(); }), tools = make("div", box, "tools"), rate = slider(tools, "Leak", 1, 5, 0.05, Math.log10(DATA.start.leak), (v) => rateOf(+(10 ** v).toPrecision(2))), wind = slider(tools, "Wind", 1, 10, 0.5, DATA.wind, (v) => `${num(v, 1)} m/s`), noise = choose(box, [["on", "With noise"], ["off", "Without noise"]], "on", (v) => { noisy = v === "on"; go(); }); let noisy = true, p, out, cells = [], peak = 0;
  const work = () => { const W = SAT[who].width, sd = (Math.sqrt(SAT[who].precision[0] * SAT[who].precision[1]) / 100) * DATA.ppb, rand = normals(41 + seed); cells = []; peak = 0; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { let q = 0; for (let k = 0; k < 6; k++) { const x = (i - from + (k + 0.5) / 6) * W; if (x > 0) { const s = (a * x) / Math.sqrt(1 + b * x) * Math.SQRT2, y = (j - (ny - 1) / 2) * W; q += (erf((y + W / 2) / s) - erf((y - W / 2) / s)) / 2 / 6; } } const v = ((q * 10 ** rate.value) / 3600 / (wind.value * W) / DATA.column) * DATA.ppb; peak = Math.max(peak, v); cells.push(v + rand() * (noisy ? sd : 0)); } return sd; };
  const go = () => { rate.put(); wind.put(); if (!out) return; const sd = work(); p.redraw(); const r = peak / sd; say(out, `One pixel is ${metres(SAT[who].width)} wide, the picture ${metres(nx * SAT[who].width)}. The best pixel gets `, [ppb(peak)], `, and the noise of a pixel is ${ppb(sd)}: `, [`${r < 0.1 ? "less than 0.1" : r < 10 ? num(r, 1) : count(r)} times the noise`], "."); };
  p = plot(box, alt, (W) => { const w = W / nx, H = w * ny, sd = (Math.sqrt(SAT[who].precision[0] * SAT[who].precision[1]) / 100) * DATA.ppb; return [H + 20, cells.map((v, n) => `<rect x="${((n % nx) * w).toFixed(2)}" y="${(Math.floor(n / nx) * w).toFixed(2)}" width="${(w + 0.3).toFixed(2)}" height="${(w + 0.3).toFixed(2)}" fill="${twoWays(v / (5 * sd))}"/>`).join("") + `<circle cx="${from * w}" cy="${H / 2}" r="5" fill="none" stroke="var(--ink)" stroke-width="2"/><path d="M${w * (nx - 6)} ${H + 6}H${w * (nx - 1)}" stroke="var(--ink)" stroke-width="2"/>` + text(w * (nx - 6) - 6, H + 11, metres(5 * SAT[who].width), "end", "ink") + text(0, H + 14, "ring: the leak, wind to the right", "start")]; });
  key(box, [["f1", "more methane: full colour at 5 times the noise", "band"], ["f4", "less", "band"]]); out = quiet(box); rate.input.oninput = wind.input.oninput = go; noise(); show();
}

// ---- the rule against the published limits
function rule(box, alt) {
  const names = NAMES.filter((n) => SAT[n].limit), T = [[1.5, ""], [2, "100"], [3, "1,000"], [4, "10,000"]], at0 = (n) => [SAT[n].limit, SAT[n].there].map((q) => (lg(q[0]) + lg(q[1])) / 2); let i = names.indexOf("Tanager-1"), f;
  const p = plot(box, alt, (W) => { const H = 330, g = lg(DATA.factor); f = frame(W, H, [1.7, 4.6], [1.7, 4.6], { yticks: [], left: 46, xticks: T, x: "published smallest leak, kg/h", y: "the rule, kg/h" }); const d = (o) => `M${f.X(1.7)} ${f.Y(1.7 + o)}L${f.X(4.6)} ${f.Y(4.6 + o)}`; return [H, f.s + T.slice(1).map(([v, w]) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, w, "end")).join("") + inBox("rl", f, W, H, `<path d="M${f.X(1.7)} ${f.Y(1.7 + g)}L${f.X(4.6)} ${f.Y(4.6 + g)}L${f.X(4.6)} ${f.Y(4.6 - g)}L${f.X(1.7)} ${f.Y(1.7 - g)}Z" fill="var(--muted)" opacity="0.14"/><path d="${d(0)}" stroke="var(--ink)" stroke-dasharray="4 3" fill="none"/>`) + names.map((n, k) => { const { limit: a, there: b } = SAT[n], [x, y] = at0(n), c = `stroke="var(--${hue(n)})" stroke-width="${k === i ? 3 : 1.6}" opacity="${k === i ? 1 : 0.55}"`; return `<path d="M${f.X(lg(a[0]))} ${f.Y(y)}H${f.X(lg(a[1]))}M${f.X(x)} ${f.Y(lg(b[0]))}V${f.Y(lg(b[1]))}" ${c} fill="none"/>` + dot(f.X(x), f.Y(y), hue(n), k === i ? 7 : 4.5); }).join("")]; });
  key(box, [...KEYS, ["ink", "dashed: rule and paper agree"], ["muted", "within the typical factor", "band"]]); const out = quiet(box), both2 = (q) => (Math.abs(q[1] / q[0] - 1) < 0.02 ? rateOf(q[0]) : `${rateOf(q[0])} to ${rateOf(q[1])}`), go = () => { p.redraw(); const n = names[i]; say(out, [n], `: the rule says ${both2(SAT[n].there)}, the papers say ${both2(SAT[n].limit)}.`, n === DATA.calibrated ? " The rule was set on this one." : ""); };
  hover(p.svg, (x, y) => { i = names.reduce((b, n, k) => { const d = (m) => { const q = at0(m); return Math.hypot(f.X(q[0]) - x, f.Y(q[1]) - y); }; return d(n) < d(names[b]) ? k : b; }, 0); go(); }, () => {}); arrows(p.svg, (d) => { i = (i + d + names.length) % names.length; go(); }); go();
}

// ---- many small sources: what changes inside a picture, and what is left of the noise
function field(box, alt) {
  const names = ["TROPOMI", "MethaneSAT", "Sentinel-2", "EMIT", "GHGSat", "Tanager-1"], tools = make("div", box, "tools"), s = slider(tools, "Share of the noise that never averages out", 0, 0.3, 0.01, DATA.stubborn, (v) => pc(v)); let p, out;
  const left = (n) => Math.hypot(SAT[n].field.random, s.value * SAT[n].field.noise), go = () => { s.put(); p.redraw(); const ok = names.filter((n) => SAT[n].field.across > 2 * left(n)); say(out, "The field changes by more than twice the error for ", [ok.length ? ok.join(", ") : "none of them"], "."); };
  p = plot(box, alt, (W) => { const h = 44, L = 84, R = 12, H = names.length * h + 40, X = (v) => L + ((clamp(lg(v), -1.5, 3.1) + 1.5) / 4.6) * (W - L - R); return [H, [[-1, "0.1"], [0, "1"], [1, "10"], [2, "100"], [3, "1,000"]].map(([v, w]) => `<line x1="${X(10 ** v)}" x2="${X(10 ** v)}" y1="0" y2="${H - 34}" stroke="var(--rule)"/>` + text(X(10 ** v), H - 20, w)).join("") + text(L + (W - L - R) / 2, H - 4, "ppb, log scale") + names.map((n, i) => { const y = i * h + 20, q = SAT[n].field, a = X(q.across), b = X(left(n)), good = q.across > 2 * left(n); return text(L - 8, y + 4, n, "end", "ink") + `<path d="M${X(q.noise)} ${y}H${b}" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="3 3"/>` + `<circle cx="${X(q.noise)}" cy="${y}" r="4" fill="none" stroke="var(--muted)" stroke-width="1.6"/>` + dot(b, y, "ink", 5) + `<rect x="${a - 3}" y="${y - 12}" width="6" height="24" rx="2" fill="var(--${good ? "f3" : "f1"})"/>`; }).join("")]; });
  key(box, [["f3", "change inside one picture, seen", "band"], ["f1", "the same, lost", "band"], ["muted", "ring: noise of one pixel", "dot"], ["ink", "error of the average", "dot"]]); out = quiet(box); s.input.oninput = go; go();
}

// ---- how long it leaks
function clock(box, alt) {
  const names = Object.keys(DATA.clock), xs = DATA.days.map(lg), T = [[-1, "2 h"], [0, "1 day"], [0.845, "1 week"], [2, "100 days"]]; let who = "GHGSat", i = nearest(DATA.days, 1), f, p, out;
  const show = chips(box, names, who, (n) => { who = n; go(); }), long2 = (d) => (d < 1.95 ? `${num(24 * d, 0)} hours` : `${num(d, d < 10 ? 1 : 0)} days`), go = () => { if (!out) return; p.redraw(); say(out, `A leak of ${long2(DATA.days[i])}, large enough to see: ${who} has a clear look at it with a chance of `, [pc(DATA.clock[who][i])], `. It returns every ${num(SAT[who].back, SAT[who].back % 1 ? 1 : 0)} day${SAT[who].back > 1 ? "s" : ""}${SAT[who].free ? "" : ", if somebody points it there"}.`); };
  p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [-1, 2], [0, 1.02], { yticks: [], left: 40, xticks: T.map(([v, w], n) => [v + (n ? (n === 3 ? -0.13 : 0) : 0.04), w]), x: "how long it leaks, log scale", y: "chance of a clear look" }); return [H, f.s + [0, 0.5, 1].map((v) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, pc(v), "end")).join("") + names.map((n) => line(path(xs.map(f.X), DATA.clock[n].map(f.Y)), n === who ? hue(n) : "muted", n === who ? 3 : 1, n === who ? "" : 'opacity="0.55"')).join("") + upright(f, H, f.X(xs[i])) + dot(f.X(xs[i]), f.Y(DATA.clock[who][i]), hue(who), 6)]; });
  out = quiet(box); hover(p.svg, (x) => { i = nearest(xs, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, xs.length - 1); go(); }); show();
}

// ---- five scales side by side: up is better on each
function currencies(box, alt) {
  const A = [["pixel", "pixel", (s) => s.width, 10, 1e4, metres], ["colours", "colours", (s) => s.fwhm, 0.05, 300, (v) => `${v} nm`], ["swath", "width", (s) => s.swath, 3000, 10, (v) => `${count(v)} km`], ["back", "return", (s) => s.back, 1, 10, (v) => `${v} d`], ["leak", "leak", (s) => s.middle, 80, 25000, rateOf]]; let who = "GHGSat", p, out;
  const show = chips(box, NAMES, who, (n) => { who = n; go(); }), go = () => { if (!out) return; p.redraw(); const s = SAT[who]; say(out, [who], `: pixel ${metres(s.width)}, colours ${num(s.fwhm, s.fwhm < 1 ? 2 : s.fwhm % 1 ? 1 : 0)} nm wide, `, s.swath ? `picture ${count(s.swath)} km wide` : "single spots", `, back after ${s.back} day${s.back === 1 ? "" : "s"}, half of the leaks seen at ${rateOf(s.middle)}.`, s.flies ? "" : " It is not flying today."); };
  p = plot(box, alt, (W) => { const H = 300, T = 40, B = 30, X = (k) => 26 + (k / 4) * (W - 52), Y = (k, v) => { const [, , , best, worst] = A[k]; return T + clamp((lg(v) - lg(best)) / (lg(worst) - lg(best)), 0, 1) * (H - T - B); }; let s = A.map(([, w, , best, worst, words], k) => { const e = k === 0 ? "start" : k === 4 ? "end" : "middle", x = X(k) + (k === 0 ? -24 : k === 4 ? 24 : 0); return `<line x1="${X(k)}" x2="${X(k)}" y1="${T}" y2="${H - B}" stroke="var(--rule)" stroke-width="2"/>` + text(x, 12, w, e, "ink") + text(x, 28, words(best), e) + text(x, H - 10, words(worst), e); }).join(""); for (const n of [...NAMES.filter((n) => n !== who), who]) { const pts = A.map(([, , get], k) => [X(k), get(SAT[n]) == null ? null : Y(k, get(SAT[n]))]).filter((q) => q[1] != null), on = n === who; s += line(path(pts.map((q) => q[0]), pts.map((q) => q[1])), on ? hue(n) : "muted", on ? 3.4 : 1, on ? "" : 'opacity="0.45"') + (on ? pts.map((q) => dot(q[0], q[1], hue(n), 5.5)).join("") : ""); } return [H, s]; });
  key(box, KEYS); out = quiet(box); show();
}

// ---- the plumes of one basin
function basin(box, alt) {
  const names = NAMES.filter((n) => n !== "GOSAT").sort((a, b) => SAT[b].basin.gas - SAT[a].basin.gas);
  plot(box, alt, (W) => { const h = 32, L = 88, R = 44, H = names.length * h + 34, X = (v) => L + v * (W - L - R); return [H, [0, 0.5, 1].map((v) => `<line x1="${X(v)}" x2="${X(v)}" y1="0" y2="${H - 30}" stroke="var(--rule)"/>` + text(X(v), H - 16, pc(v))).join("") + text(L + (W - L - R) / 2, H - 2, "share that a clear look would see") + names.map((n, i) => { const y = i * h + 4, { gas, plumes } = SAT[n].basin; return text(L - 8, y + 15, n, "end", "ink") + `<rect x="${L}" y="${y}" width="${Math.max(1, X(gas) - L)}" height="12" fill="var(--f1)" rx="2"/><rect x="${L}" y="${y + 13}" width="${Math.max(1, X(plumes) - L)}" height="8" fill="var(--f4)" rx="2"/>` + text(X(gas) + 5, y + 11, gas < 0.005 ? "under 1 %" : pc(gas), "start"); }).join("")]; });
  key(box, [["f1", "of the methane", "band"], ["f4", "of the plumes", "band"]]);
}

// ---- who sees this leak?
function who(box, alt) {
  const start = DATA.start.who, names = NAMES.filter((n) => n !== "GOSAT" && SAT[n].flies), tools = make("div", box, "tools"), rate = slider(tools, "Leak", 1, 5, 0.02, Math.log10(start.rate), (v) => rateOf(+(10 ** v).toPrecision(2))), wind = slider(tools, "Wind", 1, 10, 0.5, start.wind, (v) => `${num(v, 1)} m/s`), days = slider(tools, "It lasts", -1, 2, 0.02, Math.log10(start.days), (v) => (10 ** v < 1.95 ? `${num(24 * 10 ** v, 0)} hours` : `${num(10 ** v, 0)} days`)); let p, out;
  const one = (n) => sees(10 ** rate.value, (SAT[n].middle * wind.value) / DATA.wind), all = (n) => passes(10 ** days.value, SAT[n].back, DATA.clear * one(n)), go = () => { for (const d of [rate, wind, days]) d.put(); p.redraw(); const free = names.filter((n) => SAT[n].free && all(n) > 0.5), told = names.filter((n) => !SAT[n].free && all(n) > 0.5); say(out, "More likely than not, without being told where to look: ", [free.length ? free.join(", ") : "nobody"], ". If somebody points them: ", [told.length ? told.join(", ") : "nobody"], "."); };
  p = plot(box, alt, (W) => { const h = 32, L = 88, R = 44, H = names.length * h + 34, X = (v) => L + v * (W - L - R); return [H, [0, 0.5, 1].map((v) => `<line x1="${X(v)}" x2="${X(v)}" y1="0" y2="${H - 30}" stroke="var(--rule)"/>` + text(X(v), H - 16, pc(v))).join("") + text(L + (W - L - R) / 2, H - 2, "chance to see it") + names.map((n, i) => { const y = i * h + 4, a = one(n), b = all(n); return text(L - 8, y + 15, n, "end", "ink") + `<rect x="${L}" y="${y}" width="${Math.max(1, X(a) - L)}" height="8" fill="var(--muted)" opacity="0.5" rx="2"/><rect x="${L}" y="${y + 9}" width="${Math.max(1, X(b) - L)}" height="12" fill="var(--${SAT[n].free ? "f3" : "f1"})" rx="2"/>` + text(X(b) + 5, y + 19, pc(b), "start"); }).join("")]; });
  key(box, [["muted", "in one clear look", "band"], ["f3", "while it leaks, looks by itself", "band"], ["f1", "while it leaks, if pointed there", "band"]]); out = quiet(box); for (const d of [rate, wind, days]) d.input.oninput = go; go();
}

const FIGURES = { same_leak, rule, field, clock, currencies, basin, who };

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
