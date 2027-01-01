// The figures of 'ftm_target.md': written by geobench's reports/ftm-matched-filter/draw.py.
const DATA = JSON.parse(`{"angles":[41.48,2.74],"suns":{"0":[-4.05e-09,-7.786e-09,-1.715e-08,-3.146e-08,-6.607e-08,-1.37e-07,-1.979e-07,-2.969e-07,-4.555e-07,-5.682e-07,-8.81e-07,-8.918e-07,-9.797e-07,-7.7e-07,-5.606e-07,-3.566e-07,-3.367e-07,-2.067e-06,-6.884e-06,-2.369e-06,-8.397e-07,-1.549e-06,-2.132e-06,-2.531e-06,-3.648e-06,-4.141e-06,-4.769e-06,-5.978e-06,-5.63e-06,-6.337e-06,-7.547e-06,-6.838e-06,-6.609e-06,-7.732e-06,-6.852e-06,-7.274e-06,-9.378e-06,-1.083e-05,-1.154e-05,-9.081e-06,-3.173e-06,-1.062e-05,-1.336e-05,-6.124e-06,-6.572e-06,-8.863e-06,-1.332e-05,-1.476e-05,-1.54e-05,-1.218e-05,-6.676e-06,-6.536e-06,-1.847e-05,-1.367e-05,-7.2e-06,-7.229e-06],"20":[-4.182e-09,-8.033e-09,-1.77e-08,-3.245e-08,-6.819e-08,-1.414e-07,-2.042e-07,-3.063e-07,-4.702e-07,-5.86e-07,-9.082e-07,-9.192e-07,-1.008e-06,-7.922e-07,-5.764e-07,-3.671e-07,-3.467e-07,-2.123e-06,-7.083e-06,-2.439e-06,-8.653e-07,-1.594e-06,-2.193e-06,-2.605e-06,-3.75e-06,-4.261e-06,-4.907e-06,-6.143e-06,-5.791e-06,-6.511e-06,-7.745e-06,-7.015e-06,-6.772e-06,-7.916e-06,-7.016e-06,-7.456e-06,-9.622e-06,-1.112e-05,-1.185e-05,-9.322e-06,-3.254e-06,-1.081e-05,-1.372e-05,-6.292e-06,-6.747e-06,-9.109e-06,-1.368e-05,-1.515e-05,-1.578e-05,-1.246e-05,-6.807e-06,-6.682e-06,-1.881e-05,-1.401e-05,-7.386e-06,-7.405e-06],"40":[-4.678e-09,-8.962e-09,-1.979e-08,-3.617e-08,-7.615e-08,-1.579e-07,-2.278e-07,-3.414e-07,-5.252e-07,-6.529e-07,-1.01e-06,-1.022e-06,-1.115e-06,-8.742e-07,-6.349e-07,-4.059e-07,-3.836e-07,-2.332e-06,-7.823e-06,-2.698e-06,-9.613e-07,-1.763e-06,-2.421e-06,-2.879e-06,-4.126e-06,-4.71e-06,-5.415e-06,-6.752e-06,-6.39e-06,-7.152e-06,-8.474e-06,-7.664e-06,-7.37e-06,-8.589e-06,-7.616e-06,-8.127e-06,-1.052e-05,-1.219e-05,-1.3e-05,-1.021e-05,-3.554e-06,-1.151e-05,-1.502e-05,-6.915e-06,-7.396e-06,-1.002e-05,-1.499e-05,-1.661e-05,-1.719e-05,-1.349e-05,-7.282e-06,-7.218e-06,-2.004e-05,-1.526e-05,-8.069e-06,-8.049e-06],"50":[-5.194e-09,-9.924e-09,-2.195e-08,-4e-08,-8.441e-08,-1.75e-07,-2.522e-07,-3.777e-07,-5.823e-07,-7.219e-07,-1.114e-06,-1.127e-06,-1.223e-06,-9.574e-07,-6.939e-07,-4.455e-07,-4.214e-07,-2.541e-06,-8.575e-06,-2.963e-06,-1.06e-06,-1.936e-06,-2.653e-06,-3.158e-06,-4.508e-06,-5.166e-06,-5.931e-06,-7.367e-06,-6.999e-06,-7.801e-06,-9.208e-06,-8.314e-06,-7.967e-06,-9.26e-06,-8.216e-06,-8.802e-06,-1.142e-05,-1.326e-05,-1.415e-05,-1.11e-05,-3.854e-06,-1.216e-05,-1.633e-05,-7.547e-06,-8.052e-06,-1.093e-05,-1.63e-05,-1.808e-05,-1.859e-05,-1.451e-05,-7.75e-06,-7.751e-06,-2.124e-05,-1.652e-05,-8.755e-06,-8.688e-06],"60":[-6.113e-09,-1.163e-08,-2.58e-08,-4.677e-08,-9.906e-08,-2.054e-07,-2.955e-07,-4.417e-07,-6.835e-07,-8.434e-07,-1.295e-06,-1.311e-06,-1.41e-06,-1.101e-06,-7.949e-07,-5.137e-07,-4.868e-07,-2.896e-06,-9.872e-06,-3.423e-06,-1.233e-06,-2.235e-06,-3.053e-06,-3.642e-06,-5.165e-06,-5.956e-06,-6.822e-06,-8.419e-06,-8.052e-06,-8.913e-06,-1.046e-05,-9.42e-06,-8.974e-06,-1.039e-05,-9.231e-06,-9.953e-06,-1.295e-05,-1.509e-05,-1.611e-05,-1.262e-05,-4.364e-06,-1.316e-05,-1.856e-05,-8.634e-06,-9.178e-06,-1.25e-05,-1.853e-05,-2.058e-05,-2.097e-05,-1.622e-05,-8.533e-06,-8.649e-06,-2.319e-05,-1.864e-05,-9.924e-06,-9.761e-06],"70":[-8.033e-09,-1.517e-08,-3.382e-08,-6.072e-08,-1.295e-07,-2.683e-07,-3.849e-07,-5.733e-07,-8.926e-07,-1.092e-06,-1.661e-06,-1.683e-06,-1.779e-06,-1.382e-06,-9.907e-07,-6.486e-07,-6.176e-07,-3.575e-06,-1.244e-05,-4.34e-06,-1.584e-06,-2.832e-06,-3.849e-06,-4.607e-06,-6.462e-06,-7.524e-06,-8.579e-06,-1.047e-05,-1.015e-05,-1.109e-05,-1.29e-05,-1.155e-05,-1.09e-05,-1.253e-05,-1.118e-05,-1.22e-05,-1.594e-05,-1.861e-05,-1.991e-05,-1.558e-05,-5.35e-06,-1.475e-05,-2.285e-05,-1.078e-05,-1.138e-05,-1.556e-05,-2.283e-05,-2.54e-05,-2.558e-05,-1.947e-05,-1.003e-05,-1.037e-05,-2.674e-05,-2.271e-05,-1.219e-05,-1.178e-05]},"path":[2.001,2.065,2.307,2.557,3.001,3.925],"amounts":[100.0,133.4,177.8,237.1,316.2,421.7,562.3,749.9,1000.0,1334.0,1778.0,2371.0,3162.0,4217.0,5623.0,7499.0,10000.0,13340.0,17780.0,23710.0,31620.0,42170.0,56230.0,74990.0,100000.0],"bright":{"level":[0.7504,0.879,0.9347,0.9696,0.9966,1.017,1.033,1.046,1.06,1.077,1.099,1.143],"light":{"gas":[727.3,858.9,916.8,953.0,980.9,1002.0,1018.0,1031.0,1046.0,1063.0,1086.0,1130.0],"empty":[7.663,-33.25,-35.69,-13.83,-7.671,17.16,14.38,18.38,16.71,4.026,4.704,-31.45],"noise":[275.4,267.2,285.7,282.4,292.7,304.5,304.6,308.4,318.5,317.9,318.2,341.5]},"log":{"gas":[993.2,993.2,993.2,993.2,993.2,993.2,993.2,993.2,993.2,993.2,993.2,993.2],"empty":[28.1,-4.893,-21.69,-14.17,-16.77,3.094,-5.168,1.484,2.959,-4.301,7.54,-13.79],"noise":[316.9,278.1,278.5,266.3,267.5,272.1,270.7,264.3,276.7,267.9,263.5,290.8]}},"seen":{"ratio":[0.001252,0.001004,0.0004388,0.0002041,-0.0001437,-0.0003571,-0.0008121,-0.0008389,-0.001108,-0.0009918,-0.001151,-0.001124,-0.0005318,0.001515,0.003029,0.004494,0.005591,0.0002612,-0.01456,-0.001015,0.004841,0.0007438,-0.001988,-0.003437,-0.008774,-0.01367,-0.01878,-0.02714,-0.03203,-0.03987,-0.04977,-0.05469,-0.05561,-0.05863,-0.05563,-0.0576,-0.0661,-0.07642,-0.08372,-0.07633,-0.05478,-0.07204,-0.08719,-0.05873,-0.05843,-0.06658,-0.0814,-0.08833,-0.08829,-0.07679,-0.05527,-0.0572,-0.09334,-0.08965,-0.07083,-0.07039],"rest":[0.01136,0.007395,0.003596,0.000604,-0.002039,-0.004113,-0.006004,-0.007066,-0.007983,-0.008147,-0.008237,-0.007808,-0.006499,-0.00344,-0.0006356,0.002384,0.005275,0.001965,-0.01063,0.005333,0.01378,0.01243,0.01258,0.01413,0.01189,0.01017,0.008302,0.003238,0.001677,-0.00283,-0.009396,-0.01101,-0.008665,-0.008478,-0.002348,-0.00128,-0.006856,-0.01439,-0.01904,-0.009164,0.01469,-0.0004781,-0.01374,0.01636,0.01805,0.01102,-0.002961,-0.009367,-0.009129,0.002241,0.02326,0.02046,-0.01695,-0.01494,0.001774,-0.0003424],"fitted":[-1.435e-05,-2.748e-05,-6.068e-05,-0.0001109,-0.0002334,-0.0004837,-0.0006976,-0.001044,-0.001607,-0.001995,-0.003077,-0.003118,-0.003387,-0.00265,-0.001924,-0.001233,-0.001169,-0.007043,-0.02374,-0.008211,-0.002936,-0.005359,-0.00735,-0.008745,-0.01249,-0.0143,-0.01642,-0.02038,-0.01938,-0.02161,-0.02549,-0.02302,-0.02207,-0.02564,-0.02274,-0.02438,-0.03161,-0.03678,-0.03925,-0.0308,-0.01068,-0.03366,-0.04517,-0.02095,-0.02235,-0.03031,-0.04516,-0.05004,-0.05123,-0.04007,-0.02148,-0.02149,-0.05889,-0.04567,-0.02418,-0.02406],"fitted_rest":[0.002056,0.001346,0.0007594,0.0002939,-0.0001104,-0.0005155,-0.0007621,-0.001025,-0.001393,-0.001481,-0.002164,-0.00171,-0.001395,7.921e-06,0.001478,0.002988,0.003936,-0.0009927,-0.01669,-0.0001059,0.006267,0.004983,0.004164,0.003969,0.001451,0.0008769,1.213e-05,-0.002689,-0.0004236,-0.00139,-0.004024,-0.0003235,0.00184,-0.0005349,0.003524,0.003,-0.00315,-0.007287,-0.008777,0.0005934,0.02156,-0.0006257,-0.01142,0.01342,0.01257,0.005072,-0.009414,-0.01404,-0.01507,-0.003879,0.01463,0.01443,-0.02331,-0.01056,0.01033,0.009704],"amount":3028.0,"left":0.006446,"beside":[0.000636,0.0005005,0.0002513,4.79e-05,-0.0001472,-0.0003016,-0.000383,-0.0004289,-0.000394,-0.0005684,-0.0005573,-0.0004927,-0.0004392,-0.0002777,-0.0001506,0.0001477,0.0003143,0.000412,0.0006104,0.0007377,0.0004825,0.0004731,0.0005221,0.0008178,0.001045,0.001975,0.00138,0.001406,0.00116,0.0008187,8.348e-05,-0.0004106,-0.0007882,-0.000724,-0.0004521,-0.0002713,-0.000136,0.0003266,0.0002992,0.0003915,0.0005178,0.000983,0.001464,0.001526,0.001802,0.002723,0.001968,0.001644,0.001202,0.0008026,0.0003226,-0.0001324,-0.0005199,-0.001559,-0.002007,-0.002393],"beside_pixels":2801,"without":0.01007,"alike":0.7682,"pixels":177,"read":3340.0},"nm":[2111.89,2116.86,2121.84,2126.82,2131.79,2136.77,2141.74,2146.72,2151.69,2156.67,2161.64,2166.61,2171.59,2176.56,2181.53,2186.51,2191.48,2196.45,2201.42,2206.39,2211.36,2216.34,2221.31,2226.28,2231.25,2236.22,2241.18,2246.15,2251.12,2256.09,2261.06,2266.02,2270.99,2275.96,2280.92,2285.89,2290.86,2295.82,2300.79,2305.75,2310.72,2315.68,2320.65,2325.61,2330.57,2335.53,2340.5,2345.46,2350.42,2355.38,2360.35,2365.31,2370.27,2375.23,2380.19,2385.15],"curves":{"light":[100.6,134.1,178.7,238.1,317.1,422.1,561.6,746.7,991.7,1315.0,1742.0,2301.0,3030.0,3975.0,5188.0,6728.0,8655.0,11020.0,13860.0,17180.0,20920.0,24970.0,29160.0,33250.0,36950.0],"log":[99.93,133.2,177.6,236.8,315.5,420.5,560.2,746.1,993.2,1321.0,1757.0,2334.0,3096.0,4100.0,5419.0,7141.0,9379.0,12260.0,15950.0,20610.0,26440.0,33630.0,42380.0,52910.0,65400.0],"10000":[106.0,141.4,188.5,251.3,334.9,446.3,594.6,792.0,1055.0,1403.0,1866.0,2480.0,3291.0,4360.0,5766.0,7606.0,10000.0,13090.0,17060.0,22090.0,28400.0,36210.0,45760.0,57280.0,71010.0]},"gas":1000.0}`);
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

// ---- tutorial 12.2: the target
const D = DATA, X = D.nm, B = X.length, waves = [2150, 2200, 2250, 2300, 2350].map((v) => [v, count(v)]), ends = [X[0] - 4, X.at(-1) + 4], signedPc = (v, d = 0) => `${v < 0 ? "−" : ""}${pc(Math.abs(v), d)}`;

// ---- the fingerprint, for any Sun
function print(box, alt) {
  const tools = make("div", box, "tools"), names = Object.keys(D.suns), sun = slider(tools, "Sun, from straight up", 0, 70, 1, Math.round(D.angles[0]), (v) => `${num(v, 0)}°`), path_ = (s) => 1 / Math.cos((s * Math.PI) / 180) + 1 / Math.cos((D.angles[1] * Math.PI) / 180), take = (a) => 1 - Math.exp(1000 * a); let i = nearest(X, 2370), f, now;
  const at = (s) => X.map((_, k) => between(D.path, names.map((n) => D.suns[n][k]), path_(s)));
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, ends, [0, 0.033], { yticks: [], left: 46, xticks: waves, x: "wavelength, nm", y: "light that 1,000 ppm m more would take" }); const px = X.map(f.X); return [H, f.s + rules(f, W, [0, 0.01, 0.02, 0.03].map((v) => [v, pc(v, 0)])) + upright(f, H, px[i], "ink") + line(path(px, D.suns[0].map((a) => f.Y(take(a)))), "muted", 1.6, 'stroke-dasharray="4 3"') + line(path(px, now.map((a) => f.Y(take(a)))), "f1", 2.2) + px.map((x, k) => dot(x, f.Y(take(now[k])), "f1", 2.6)).join("")]; });
  key(box, [["f1", "this Sun"], ["muted", "Sun straight up"]]); const out = quiet(box), go = () => { sun.put(); now = at(sun.value); p.redraw(); say(out, `The light goes through the plume ${num(path_(sun.value), 2)} times its thickness. At ${count(X[i])} nm 1,000 ppm m take `, [pc(take(now[i]), 2)], " of the light that's left."); };
  sun.input.oninput = go; hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B - 1); go(); }); go();
}

// ---- the fingerprint as the satellite saw it
function seen(box, alt) {
  const tools = make("div", box, "tools"), S = D.seen; let n = 0, i = nearest(X, 2370), f;
  const p = plot(box, alt, (W) => { const H = 270, r = n ? [-0.032, 0.032] : [-0.1, 0.03], [a, b] = n ? [S.rest, S.fitted_rest] : [S.ratio, S.fitted]; f = frame(W, H, ends, r, { yticks: [], left: 46, xticks: waves, x: "wavelength, nm", y: n ? "ln of the light, smooth part taken out" : "ln of the light, plume against ground" }); const px = X.map(f.X); return [H, f.s + rules(f, W, (n ? [-0.02, 0, 0.02] : [-0.08, -0.04, 0]).map((v) => [v, num(v, 2)])) + upright(f, H, px[i], "ink") + line(path(px, b.map(f.Y)), "f4", 2, 'stroke-dasharray="5 4"') + line(path(px, a.map(f.Y)), "f1", 2.2)]; });
  key(box, [["f1", `seen, average of ${S.pixels} rich pixels`], ["f4", `computed for ${about(S.amount)} ppm m`]]); const out = quiet(box);
  const go = () => { p.redraw(); n ? say(out, "Without the smooth part the two have a correlation of ", [num(S.alike, 2)], `, and methane explains ${pc(1 - (S.left / S.without) ** 2, 0)} of its ups and downs (their variance).`) : say(out, `At ${count(X[i])} nm the plumes are `, [pc(1 - Math.exp(S.ratio[i]))], " darker than ground like it, and methane explains ", [pc(1 - Math.exp(S.fitted[i]))], "."); };
  pick(tools, ["as seen", "smooth part taken out"], 0, (k) => { n = k; go(); }); hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B - 1); go(); });
}

// ---- strong plumes read too small
function strong(box, alt) {
  const A = D.amounts, L = A.map(lg), sets = [["light", "f1", "plain light"], ["log", "f4", "logarithm of the light"], ["10000", "f3", "logarithm, target made for 10,000"]], of = (n) => D.curves[n].map((v, k) => v / A[k]); let i = nearest(L, 4), f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [2, 5.12], [0.3, 1.12], { yticks: [], left: 48, xticks: tens(2, 5), x: "methane that's there, ppm m", y: "share of it that the filter reads" }); const px = L.map(f.X); return [H, f.s + rules(f, W, [0.4, 0.6, 0.8, 1].map((v) => [v, pc(v, 0)])) + upright(f, H, px[i], "ink") + sets.map(([n, c]) => line(path(px, of(n).map(f.Y)), c, 2.2) + dot(px[i], f.Y(of(n)[i]), c, 4.5)).join("")]; });
  key(box, sets.map(([, c, w]) => [c, w])); const out = quiet(box), go = () => { p.redraw(); say(out, `Of ${about(A[i])} ppm m, plain light reads `, [pc(of("light")[i], 0)], ", the logarithm ", [pc(of("log")[i], 0)], ", and a target made for 10,000 ppm m ", [pc(of("10000")[i], 0)], "."); };
  hover(p.svg, (x) => { i = nearest(L, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, A.length - 1); go(); }); go();
}

// ---- bright and dark ground
function bright(box, alt) {
  const V = D.bright.level, G = D.gas, sets = [["light", "f1", "plain light"], ["log", "f4", "logarithm of the light"]]; let i = 0, f;
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [V[0] - 0.02, V.at(-1) + 0.02], [600, 1240], { yticks: [], left: 48, xticks: [0.8, 0.9, 1, 1.1].map((v) => [v, num(v, 1)]), x: "brightness of the ground, average = 1", y: `what the filter reads of ${count(G)} ppm m` }); const px = V.map(f.X); return [H, f.s + rules(f, W, [600, 800, 1000, 1200].map((v) => [v, count(v)])) + upright(f, H, px[i], "ink") + sets.map(([n, c]) => { const y = D.bright[n].gas.map(f.Y); return line(path(px, y), c, 2.2) + px.map((x, k) => dot(x, y[k], c, k === i ? 5 : 3)).join(""); }).join("")]; });
  key(box, sets.map(([, c, w]) => [c, w])); const out = quiet(box), go = () => { p.redraw(); say(out, `On ground of ${num(V[i], 2)} times the average brightness, ${count(G)} ppm m read as `, [count(D.bright.light.gas[i])], " with plain light and as ", [count(D.bright.log.gas[i])], " with its logarithm."); };
  hover(p.svg, (x) => { i = nearest(V, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, V.length - 1); go(); }); go();
}

const FIGURES = { print, seen, strong, bright };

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
