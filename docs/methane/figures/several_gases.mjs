// The figures of 'ftm_several_gases.md': written by geobench's reports/ftm-advanced-filters/draw.py.
const DATA = JSON.parse(`{"nm":[2047.2,2052.1,2057.1,2062.1,2067.1,2072.1,2077.0,2082.0,2087.0,2092.0,2096.9,2101.9,2106.9,2111.9,2116.9,2121.8,2126.8,2131.8,2136.8,2141.7,2146.7,2151.7,2156.7,2161.6,2166.6,2171.6,2176.6,2181.5,2186.5,2191.5,2196.4,2201.4,2206.4,2211.4,2216.3,2221.3,2226.3,2231.2,2236.2,2241.2,2246.1,2251.1,2256.1,2261.1,2266.0,2271.0,2276.0,2280.9,2285.9,2290.9,2295.8,2300.8,2305.8,2310.7,2315.7,2320.6,2325.6,2330.6,2335.5,2340.5,2345.5,2350.4,2355.4,2360.4,2365.3,2370.3,2375.2,2380.2,2385.1],"targets":{"CH4":[-2.292e-11,-3.078e-11,-3.729e-11,-7.497e-11,-1.158e-10,-1.218e-10,-2.616e-10,-4.277e-10,-6.192e-10,-8.171e-10,-1.061e-09,-1.624e-09,-2.711e-09,-4.738e-09,-9.074e-09,-2.004e-08,-3.661e-08,-7.711e-08,-1.599e-07,-2.307e-07,-3.456e-07,-5.319e-07,-6.61e-07,-1.022e-06,-1.034e-06,-1.128e-06,-8.84e-07,-6.419e-07,-4.106e-07,-3.881e-07,-2.357e-06,-7.912e-06,-2.73e-06,-9.729e-07,-1.784e-06,-2.448e-06,-2.912e-06,-4.171e-06,-4.764e-06,-5.476e-06,-6.825e-06,-6.461e-06,-7.229e-06,-8.561e-06,-7.741e-06,-7.441e-06,-8.669e-06,-7.688e-06,-8.207e-06,-1.062e-05,-1.232e-05,-1.313e-05,-1.031e-05,-3.589e-06,-1.159e-05,-1.518e-05,-6.99e-06,-7.474e-06,-1.013e-05,-1.514e-05,-1.679e-05,-1.735e-05,-1.361e-05,-7.338e-06,-7.282e-06,-2.019e-05,-1.541e-05,-8.15e-06,-8.125e-06],"CO2":[-1.043e-07,-2.33e-07,-2.12e-07,-1.543e-07,-2.003e-07,-1.605e-07,-9.578e-08,-5.886e-08,-5.695e-08,-3.716e-08,-1.864e-08,-9.404e-09,-4.771e-09,-4.354e-09,-3.077e-09,-1.207e-09,-5.839e-10,-4.505e-10,-2.877e-10,-3.499e-10,-1.709e-09,-2.204e-09,-1.151e-09,-1.843e-09,-1.452e-09,-8.542e-10,-3.753e-10,-1.336e-10,-1.211e-10,-1.311e-10,-7.599e-11,-2.732e-11,-1.948e-11,-3.433e-11,-2.116e-11,-2.129e-11,-2.049e-11,-1.178e-11,-6.555e-12,-6.098e-12,-1.362e-11,-2.568e-11,-2.528e-11,-1.282e-11,-5.81e-12,-7.093e-12,-1.274e-11,-9.286e-12,-3.997e-12,-2.621e-12,-2.188e-12,-1.762e-12,-9.263e-13,-8.486e-13,-5.442e-13,-2.025e-13,-6.528e-14,-6.546e-14,-7.61e-14,-7.217e-14,-8.631e-14,-1.134e-13,-2.009e-13,-4.717e-13,-8.307e-13,-9.215e-13,-9.553e-13,-2.94e-12,-4.057e-12],"H2O":[-2.287e-09,-2.738e-09,-4.05e-09,-4.433e-09,-3.483e-09,-2.901e-09,-2.619e-09,-1.981e-09,-1.71e-09,-1.953e-09,-2.786e-09,-3.312e-09,-1.185e-09,-2.095e-09,-2.471e-09,-2.396e-09,-2.261e-09,-6.241e-10,-9.199e-10,-3.852e-10,-8.366e-10,-4.135e-09,-2.309e-09,-2.977e-09,-2.329e-09,-1.899e-09,-3.069e-09,-3.318e-09,-5.19e-09,-2.362e-09,-4.312e-09,-2.88e-09,-3.024e-09,-1.324e-09,-2.058e-09,-9.665e-10,-1.101e-09,-2.136e-10,-5.937e-10,-3.141e-10,-6.305e-10,-1.471e-10,-2.51e-10,-1.978e-10,-6.09e-10,-6.622e-10,-1.2e-10,-2.671e-10,-3.592e-10,-1.604e-09,-2.316e-09,-8.413e-10,-7.674e-10,-1.302e-09,-1.512e-09,-4.606e-09,-3.185e-09,-2.367e-09,-2.273e-09,-7.374e-09,-5.469e-09,-1.113e-08,-6.81e-09,-4.745e-09,-7.15e-09,-1.148e-08,-9.865e-09,-1.742e-08,-2.192e-08],"CO":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-7.326e-285,-1.061e-252,-1.268e-222,-1.608e-194,-3.901e-169,-3.666e-145,-2.81e-123,-8.916e-104,-5.291e-86,-2.964e-70,-1.002e-56,-4.878e-45,-2.172e-35,-8.569e-28,-5.216e-22,-6.789e-18,-4.235e-15,-3.126e-13,-9.711e-12,-5.068e-10,-1.193e-08,-1.174e-07,-5.257e-07,-1.438e-06,-3.312e-06,-4.595e-06,-5.19e-06,-5.485e-06,-3.908e-06,-1.182e-06,-1.213e-06,-2.515e-06,-3.217e-06,-4.047e-06,-2.849e-06,-2.441e-06,-1.283e-06,-1.022e-06],"N2O":[-3.999e-08,-1.62e-08,-3.282e-09,-9.784e-10,-5.812e-10,-1.041e-09,-1.026e-09,-1.469e-09,-4.02e-09,-6.027e-09,-2.147e-08,-1.309e-06,-5.976e-06,-3.821e-06,-3.043e-06,-3.579e-06,-2e-06,-8.111e-07,-2.711e-07,-1.157e-07,-2.621e-07,-7.554e-07,-6.455e-07,-4.722e-07,-6.249e-07,-4.412e-07,-2.314e-07,-9.744e-08,-3.691e-08,-1.525e-08,-6.853e-09,-3.48e-09,-2.454e-09,-5.291e-09,-1.308e-08,-1.455e-08,-8.518e-09,-1.521e-08,-1.549e-08,-1.271e-08,-5.81e-08,-2.347e-06,-8.971e-06,-5.998e-06,-4.104e-06,-6.664e-06,-5.008e-06,-2.8e-06,-1.648e-06,-8.926e-07,-4.19e-07,-2.242e-07,-1.314e-07,-5.589e-08,-4.15e-08,-3.404e-08,-1.888e-08,-1.06e-08,-6.114e-09,-2.897e-09,-1.434e-09,-7.268e-10,-3.143e-10,-1.756e-10,-1.781e-10,-2.517e-10,-3.167e-10,-1.105e-09,-6.506e-10]},"table":{"channels":69,"alone":{"CH4":195.9,"CO2":17880.0,"H2O":337700.0,"CO":553.5,"N2O":234.8},"joint":{"CH4":207.6,"CO2":18530.0,"H2O":345900.0,"CO":595.6,"N2O":241.9},"taken":{"CH4":1.0,"CO2":-0.001302,"H2O":3.711e-05,"CO":-0.1033,"N2O":0.02324},"naive":{"CH4":1.0,"CO2":2.614e-06,"H2O":0.0004315,"CO":0.1342,"N2O":0.08506}},"weights":[-6488.0,4736.0,1176.0,2227.0,3668.0,747.4,-2142.0,-2191.0,-2515.0,-2461.0,-1186.0,-156.9,-1050.0,617.0,2628.0,2549.0,2103.0,103.3,699.9,781.4,1727.0,4237.0,488.3,-315.1,-1256.0,-2969.0,-55.45,3707.0,7234.0,5170.0,-517.3,-18540.0,-2666.0,5344.0,4941.0,2478.0,2475.0,-1348.0,304.0,-969.0,-2820.0,1531.0,615.9,-4555.0,-574.1,692.7,-3835.0,2102.0,-1498.0,-6482.0,-9121.0,-12150.0,-2436.0,24530.0,340.0,-9005.0,14270.0,14780.0,4014.0,-4085.0,-10770.0,-6603.0,-4344.0,6954.0,7387.0,-12840.0,-10360.0,5113.0,6451.0],"flare":{"CH4":3653.0,"CO2":32880.0,"H2O":65750.0},"real":[{"name":"A","pixels":18,"single":1151.0,"CH4":1015.0,"CO2":-2727.0,"CO":-1284.0,"five":-1267.0,"slope":-1651.0},{"name":"B","pixels":73,"single":1139.0,"CH4":1032.0,"CO2":-3973.0,"CO":-981.9,"five":-925.6,"slope":-1354.0},{"name":"C","pixels":70,"single":1149.0,"CH4":1027.0,"CO2":-3568.0,"CO":-1131.0,"five":-1084.0,"slope":-1590.0},{"name":"D","pixels":150,"single":2717.0,"CH4":2725.0,"CO2":18020.0,"CO":-149.3,"five":13.79,"slope":-448.8},{"name":"E","pixels":116,"single":1011.0,"CH4":968.6,"CO2":1415.0,"CO":-429.5,"five":-423.6,"slope":-616.6},{"name":"F","pixels":135,"single":977.8,"CH4":942.6,"CO2":2357.0,"CO":-369.9,"five":-360.0,"slope":-534.2},{"name":"G","pixels":38,"single":1173.0,"CH4":1125.0,"CO2":-27.63,"CO":-464.9,"five":-438.8,"slope":-746.1},{"name":"H","pixels":172,"single":1137.0,"CH4":1049.0,"CO2":-1785.0,"CO":-822.8,"five":-743.8,"slope":-1100.0},{"name":"I","pixels":287,"single":1213.0,"CH4":1128.0,"CO2":-203.5,"CO":-816.4,"five":-790.8,"slope":-1033.0},{"name":"J","pixels":94,"single":1014.0,"CH4":912.5,"CO2":6931.0,"CO":-1071.0,"five":-1123.0,"slope":-1361.0},{"name":"K","pixels":95,"single":1066.0,"CH4":948.2,"CO2":4776.0,"CO":-1199.0,"five":-1255.0,"slope":-1500.0},{"name":"L","pixels":8,"single":1112.0,"CH4":1074.0,"CO2":13130.0,"CO":-533.4,"five":-406.1,"slope":-901.4}],"made":[{"pixels":26,"single":984.2,"CH4":954.1,"CO2":-2926.0,"CO":-255.1,"five":-287.4,"slope":-298.4},{"pixels":62,"single":1136.0,"CH4":1096.0,"CO2":-2066.0,"CO":-364.2,"five":-361.3,"slope":-276.4},{"pixels":9,"single":751.1,"CH4":709.2,"CO2":-13700.0,"CO":-232.5,"five":-291.3,"slope":-414.2},{"pixels":206,"single":1990.0,"CH4":1972.0,"CO2":3905.0,"CO":-229.0,"five":-232.4,"slope":-194.8},{"pixels":110,"single":1141.0,"CH4":1121.0,"CO2":4648.0,"CO":-246.4,"five":-242.1,"slope":-268.8},{"pixels":110,"single":1123.0,"CH4":1126.0,"CO2":1430.0,"CO":16.03,"five":31.34,"slope":-9.952},{"pixels":39,"single":975.6,"CH4":985.2,"CO2":-12460.0,"CO":249.4,"five":227.1,"slope":314.2},{"pixels":102,"single":1153.0,"CH4":1178.0,"CO2":-1190.0,"CO":265.3,"five":281.7,"slope":336.2},{"pixels":163,"single":1265.0,"CH4":1304.0,"CO2":-3083.0,"CO":417.4,"five":417.1,"slope":352.2},{"pixels":64,"single":1163.0,"CH4":1185.0,"CO2":-700.4,"CO":221.7,"five":191.7,"slope":224.7},{"pixels":14,"single":920.4,"CH4":902.7,"CO2":-778.3,"CO":-161.0,"five":-149.1,"slope":-183.3},{"pixels":5,"single":692.1,"CH4":727.5,"CO2":4487.0,"CO":285.7,"five":361.8,"slope":281.3},{"pixels":34,"single":934.2,"CH4":908.1,"CO2":1712.0,"CO":-274.7,"five":-202.5,"slope":-275.1},{"pixels":65,"single":1117.0,"CH4":1112.0,"CO2":-6582.0,"CO":31.66,"five":53.13,"slope":47.09},{"pixels":215,"single":1995.0,"CH4":1966.0,"CO2":-8137.0,"CO":-174.8,"five":-178.6,"slope":-238.1},{"pixels":104,"single":1117.0,"CH4":1103.0,"CO2":-2680.0,"CO":-104.4,"five":-92.27,"slope":-33.45},{"pixels":91,"single":1189.0,"CH4":1191.0,"CO2":1185.0,"CO":6.109,"five":-2.601,"slope":-23.85},{"pixels":27,"single":1066.0,"CH4":1033.0,"CO2":2813.0,"CO":-353.0,"five":-367.7,"slope":-284.0},{"pixels":98,"single":1214.0,"CH4":1185.0,"CO2":1840.0,"CO":-302.2,"five":-256.4,"slope":-258.6},{"pixels":111,"single":1260.0,"CH4":1244.0,"CO2":-1886.0,"CO":-131.3,"five":-153.4,"slope":-148.1},{"pixels":85,"single":1090.0,"CH4":1097.0,"CO2":5640.0,"CO":-3.796,"five":-13.52,"slope":20.54},{"pixels":14,"single":912.7,"CH4":920.2,"CO2":1607.0,"CO":52.13,"five":81.12,"slope":52.11},{"pixels":17,"single":947.6,"CH4":947.2,"CO2":-6435.0,"CO":76.55,"five":138.7,"slope":406.5},{"pixels":79,"single":1050.0,"CH4":1058.0,"CO2":-1619.0,"CO":99.98,"five":97.29,"slope":122.3},{"pixels":209,"single":2002.0,"CH4":2021.0,"CO2":1645.0,"CO":157.3,"five":159.2,"slope":208.3},{"pixels":112,"single":1165.0,"CH4":1140.0,"CO2":-10080.0,"CO":-111.6,"five":-133.1,"slope":-206.4},{"pixels":99,"single":1109.0,"CH4":1097.0,"CO2":-279.0,"CO":-117.1,"five":-95.19,"slope":-74.72},{"pixels":33,"single":1010.0,"CH4":998.7,"CO2":-2356.0,"CO":-76.16,"five":-105.0,"slope":-82.07},{"pixels":107,"single":1144.0,"CH4":1148.0,"CO2":3025.0,"CO":5.128,"five":1.58,"slope":68.08},{"pixels":112,"single":1235.0,"CH4":1226.0,"CO2":-4103.0,"CO":-34.68,"five":-28.34,"slope":20.45},{"pixels":78,"single":1094.0,"CH4":1070.0,"CO2":-11430.0,"CO":-84.8,"five":-102.0,"slope":-101.1},{"pixels":36,"single":849.7,"CH4":848.1,"CO2":1079.0,"CO":-28.98,"five":6.356,"slope":10.22},{"pixels":19,"single":1064.0,"CH4":1073.0,"CO2":-1839.0,"CO":117.0,"five":141.3,"slope":164.0},{"pixels":79,"single":1047.0,"CH4":1035.0,"CO2":971.5,"CO":-134.1,"five":-125.2,"slope":-212.5},{"pixels":202,"single":1928.0,"CH4":1906.0,"CO2":-2333.0,"CO":-186.8,"five":-159.8,"slope":97.84}]}`);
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

// ---- tutorial 13.7: several gases
const D = DATA, GASES = [["CH4", "CH₄", "f1", 1000], ["CO2", "CO₂", "f4", 50000], ["H2O", "H₂O", "f3", 50000], ["CO", "CO", "f2", 1000], ["N2O", "N₂O", "muted", 1000]];

// ---- the fingerprints
function prints(box, alt) {
  const T = (n, a) => D.targets[n].map((v) => 100 * (Math.exp(v * a) - 1));
  views(box, GASES.slice(1).map((v) => v[1]), 2, GASES.slice(1).map((other) => (host) => { const both = [GASES[0], other], lowest = Math.floor(Math.min(...both.flatMap(([n, , , a]) => T(n, a))) - 0.5);
    curves(host, alt, { x: D.nm, first: 57, ticks: [2050, 2150, 2250, 2350].map((v) => [v, String(v)]), xlab: "wavelength, nm", ylab: "change of the light, %", y: [lowest, 0.5], rows: range(0, -lowest, lowest < -12 ? 5 : 1).filter((v) => v <= -lowest).map((v) => [-v, num(-v, 0)]), lines: () => both.map(([n, , c, a]) => ({ y: T(n, a), colour: c })), keys: both.map(([, w, c, a]) => [c, `${count(a)} ppm m of ${w}`]), tell: (i) => [`At ${num(D.nm[i], 0)} nm, `, ...both.flatMap(([n, w, , a], k) => [k ? ` and ${w} by ` : `${w} changes the light by `, [`${num(T(n, a)[i], 1)} %`]]), "."] }); }));
}

// ---- mixing
function mixed(box, alt) {
  const tools = make("div", box, "tools"), s = ["CO2", "CO"].map((n, k) => slider(tools, `${["CO₂", "CO"][k]} in ppm m`, 0, [80000, 3000][k], [1000, 50][k], [33000, 0][k], about)), T = D.table, real = 1000; let f;
  const p = plot(box, alt, (W) => { const H = 190, [a, b] = [s[0].value, s[1].value], rows = [["methane by itself", real + a * T.taken.CO2 + b * T.taken.CO, T.alone.CH4, "f4"], ["five gases together", real, T.joint.CH4, "f1"]]; f = frame(W, H, [0, 1600], [0, 2], { yticks: [], left: 8, xticks: [0, 500, 1000, 1500].map((v) => [v, count(v)]), x: "what methane reads, ppm m", y: " " }); return [H, f.s + line(path([f.X(real), f.X(real)], [f.T, H - f.B]), "muted", 1.5, 'stroke-dasharray="5 4"') + rows.map(([w, v, n, c], k) => { const y = 55 + k * 62; return text(f.X(0) + 4, y - 20, w, "start", "ink") + `<line x1="${f.X(Math.max(v - n, 0))}" x2="${f.X(v + n)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="7" opacity="0.3" stroke-linecap="round"/>` + dot(f.X(v), y, c, 6); }).join("")]; });
  key(box, [["muted", "1,000 ppm m of methane is there"]]); const out = quiet(box), go = () => { p.redraw(); const v = real + s[0].value * T.taken.CO2 + s[1].value * T.taken.CO; say(out, "By itself, methane reads ", [`${about(v)} ppm m`], ` ± ${about(T.alone.CH4)} in one pixel. With five gases it reads 1,000 ± ${about(T.joint.CH4)}.`); }; s.forEach((v) => v.input.addEventListener("input", () => { v.put(); go(); })); go();
}

// ---- the real plumes, and made ones with methane alone
function real(box, alt) {
  const views_ = [["CO", "carbon monoxide", [-1500, 600], [-1500, -1000, -500, 0, 500]], ["CO2", "carbon dioxide", [-20000, 25000], [-20000, -10000, 0, 10000, 20000]]];
  views(box, ["CO", "CO₂"], 0, views_.map(([g, w, y, ticks]) => (host) => { const all = [...D.made.map((r) => ({ ...r, c: "muted" })), ...D.real.map((r) => ({ ...r, c: "f1" }))]; let i = all.length - 1, f; const p = plot(host, alt, (W) => { const H = 290; f = frame(W, H, [lg(500), lg(3600)], y, { yticks: [], left: 56, xticks: [500, 1000, 2000, 3000].map((v) => [lg(v), count(v)]), x: "methane in the plume, ppm m", y: `${w}, ppm m` }); return [H, f.s + rules(f, W, ticks.map((v) => [v, count(v)])) + all.map((r, k) => (k === i ? `<circle cx="${f.X(lg(r.CH4))}" cy="${f.Y(r[g])}" r="9" fill="none" stroke="var(--ink)"/>` : "") + dot(f.X(lg(r.CH4)), f.Y(r[g]), r.c, 4)).join("")]; });
    key(host, [["f1", "the 12 published plumes", "dot"], ["muted", "35 made plumes with methane alone", "dot"]]); const out = quiet(host), go = () => { p.redraw(); const r = all[i]; say(out, `${r.name ? `Plume ${r.name}` : "A made plume"}, ${count(r.pixels)} pixels: ${about(r.CH4)} ppm m of methane and `, [`${about(r[g])} ppm m`], ` of ${w}.`); };
    p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(), x = e.clientX - b.left, v = e.clientY - b.top; i = all.reduce((m, r, k) => { const q = Math.hypot(f.X(lg(r.CH4)) - x, f.Y(r[g]) - v); return q < m[0] ? [q, k] : m; }, [1e9, 0])[1]; go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = (i + d + all.length) % all.length; go(); }); go(); }));
}

const FIGURES = { prints, mixed, real };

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
