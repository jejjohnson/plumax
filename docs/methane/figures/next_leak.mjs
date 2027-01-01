// The figures of 'ftm_next_leak.md': written by geobench's reports/ftm-persistency/draw.py.
const DATA = JSON.parse(`{"source":{"rate":2.929,"range":[0.7987,6.147],"hours":[0.0,0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,7.5,8.0,8.5,9.0,9.5,10.0,10.5,11.0,11.5,12.0,12.5,13.0,13.5,14.0,14.5,15.0,15.5,16.0,16.5,17.0,17.5,18.0,18.5,19.0,19.5,20.0,20.5,21.0,21.5,22.0,22.5,23.0,23.5,24.0,24.5,25.0,25.5,26.0,26.5,27.0,27.5,28.0,28.5,29.0,29.5,30.0,30.5,31.0,31.5,32.0,32.5,33.0,33.5,34.0,34.5,35.0,35.5,36.0,36.5,37.0,37.5,38.0,38.5,39.0,39.5,40.0,40.5,41.0,41.5,42.0,42.5,43.0,43.5,44.0,44.5,45.0,45.5,46.0,46.5,47.0,47.5,48.0,48.5,49.0,49.5,50.0,50.5,51.0,51.5,52.0,52.5,53.0,53.5,54.0,54.5,55.0,55.5,56.0,56.5,57.0,57.5,58.0,58.5,59.0,59.5,60.0,60.5,61.0,61.5,62.0,62.5,63.0,63.5,64.0,64.5,65.0,65.5,66.0,66.5,67.0,67.5,68.0,68.5,69.0,69.5,70.0,70.5,71.0,71.5,72.0],"known":[1.0,0.9408,0.8851,0.8327,0.7834,0.737,0.6934,0.6523,0.6137,0.5774,0.5432,0.511,0.4808,0.4523,0.4255,0.4003,0.3766,0.3543,0.3334,0.3136,0.295,0.2776,0.2611,0.2457,0.2311,0.2175,0.2046,0.1925,0.1811,0.1704,0.1603,0.1508,0.1418,0.1335,0.1256,0.1181,0.1111,0.1045,0.09836,0.09253,0.08705,0.0819,0.07705,0.07249,0.0682,0.06416,0.06036,0.05679,0.05342,0.05026,0.04729,0.04449,0.04185,0.03937,0.03704,0.03485,0.03279,0.03085,0.02902,0.0273,0.02568,0.02416,0.02273,0.02139,0.02012,0.01893,0.01781,0.01675,0.01576,0.01483,0.01395,0.01313,0.01235,0.01162,0.01093,0.01028,0.009674,0.009101,0.008562,0.008055,0.007578,0.00713,0.006708,0.00631,0.005937,0.005585,0.005255,0.004943,0.004651,0.004375,0.004116,0.003873,0.003643,0.003428,0.003225,0.003034,0.002854,0.002685,0.002526,0.002377,0.002236,0.002104,0.001979,0.001862,0.001752,0.001648,0.00155,0.001459,0.001372,0.001291,0.001215,0.001143,0.001075,0.001011,0.0009515,0.0008951,0.0008421,0.0007923,0.0007454,0.0007012,0.0006597,0.0006207,0.0005839,0.0005493,0.0005168,0.0004862,0.0004574,0.0004303,0.0004049,0.0003809,0.0003583,0.0003371,0.0003172,0.0002984,0.0002807,0.0002641,0.0002485,0.0002338,0.0002199,0.0002069,0.0001946,0.0001831,0.0001723,0.0001621,0.0001525],"unsure":[1.0,0.9414,0.8872,0.8372,0.7908,0.7478,0.7079,0.6707,0.6361,0.6039,0.5738,0.5456,0.5193,0.4946,0.4715,0.4498,0.4294,0.4102,0.3922,0.3751,0.3591,0.344,0.3297,0.3161,0.3034,0.2912,0.2798,0.2689,0.2586,0.2488,0.2395,0.2306,0.2222,0.2142,0.2065,0.1993,0.1923,0.1857,0.1794,0.1733,0.1676,0.1621,0.1568,0.1517,0.1469,0.1423,0.1378,0.1336,0.1295,0.1256,0.1218,0.1182,0.1147,0.1114,0.1082,0.1051,0.1021,0.09926,0.09651,0.09386,0.0913,0.08884,0.08646,0.08417,0.08195,0.07982,0.07776,0.07577,0.07384,0.07198,0.07019,0.06845,0.06677,0.06514,0.06356,0.06204,0.06057,0.05914,0.05775,0.05641,0.05511,0.05385,0.05263,0.05144,0.05029,0.04917,0.04809,0.04704,0.04602,0.04502,0.04406,0.04312,0.04221,0.04133,0.04047,0.03963,0.03882,0.03803,0.03726,0.03651,0.03578,0.03507,0.03438,0.0337,0.03305,0.03241,0.03178,0.03118,0.03059,0.03001,0.02945,0.0289,0.02836,0.02784,0.02733,0.02684,0.02635,0.02588,0.02542,0.02497,0.02453,0.0241,0.02368,0.02327,0.02287,0.02247,0.02209,0.02172,0.02135,0.02099,0.02064,0.0203,0.01997,0.01964,0.01932,0.01901,0.0187,0.0184,0.01811,0.01782,0.01754,0.01726,0.01699,0.01673,0.01647],"band":[[1.0,0.9835,0.9673,0.9513,0.9356,0.9202,0.905,0.89,0.8754,0.8609,0.8467,0.8327,0.819,0.8055,0.7922,0.7791,0.7663,0.7536,0.7412,0.7289,0.7169,0.7051,0.6935,0.682,0.6708,0.6597,0.6488,0.6381,0.6276,0.6172,0.607,0.597,0.5872,0.5775,0.5679,0.5586,0.5493,0.5403,0.5314,0.5226,0.514,0.5055,0.4971,0.4889,0.4809,0.4729,0.4651,0.4575,0.4499,0.4425,0.4352,0.428,0.4209,0.414,0.4072,0.4004,0.3938,0.3873,0.3809,0.3747,0.3685,0.3624,0.3564,0.3505,0.3447,0.3391,0.3335,0.328,0.3225,0.3172,0.312,0.3068,0.3018,0.2968,0.2919,0.2871,0.2823,0.2777,0.2731,0.2686,0.2642,0.2598,0.2555,0.2513,0.2472,0.2431,0.2391,0.2351,0.2312,0.2274,0.2237,0.22,0.2164,0.2128,0.2093,0.2058,0.2024,0.1991,0.1958,0.1926,0.1894,0.1863,0.1832,0.1802,0.1772,0.1743,0.1714,0.1686,0.1658,0.163,0.1604,0.1577,0.1551,0.1525,0.15,0.1476,0.1451,0.1427,0.1404,0.1381,0.1358,0.1335,0.1313,0.1292,0.127,0.1249,0.1229,0.1208,0.1189,0.1169,0.115,0.1131,0.1112,0.1094,0.1076,0.1058,0.104,0.1023,0.1006,0.09897,0.09734,0.09573,0.09415,0.0926,0.09107],[1.0,0.8798,0.774,0.681,0.5991,0.5271,0.4638,0.408,0.359,0.3158,0.2779,0.2445,0.2151,0.1892,0.1665,0.1465,0.1289,0.1134,0.09974,0.08775,0.0772,0.06792,0.05976,0.05257,0.04625,0.04069,0.0358,0.0315,0.02771,0.02438,0.02145,0.01887,0.0166,0.01461,0.01285,0.01131,0.009948,0.008752,0.0077,0.006774,0.00596,0.005244,0.004613,0.004059,0.003571,0.003142,0.002764,0.002432,0.002139,0.001882,0.001656,0.001457,0.001282,0.001128,0.0009922,0.0008729,0.000768,0.0006757,0.0005944,0.000523,0.0004601,0.0004048,0.0003562,0.0003133,0.0002757,0.0002425,0.0002134,0.0001877,0.0001652,0.0001453,0.0001278,0.0001125,9.896e-05,8.706e-05,7.66e-05,6.739e-05,5.929e-05,5.216e-05,4.589e-05,4.038e-05,3.552e-05,3.125e-05,2.75e-05,2.419e-05,2.128e-05,1.872e-05,1.647e-05,1.449e-05,1.275e-05,1.122e-05,9.87e-06,8.683e-06,7.64e-06,6.721e-06,5.913e-06,5.203e-06,4.577e-06,4.027e-06,3.543e-06,3.117e-06,2.742e-06,2.413e-06,2.123e-06,1.868e-06,1.643e-06,1.446e-06,1.272e-06,1.119e-06,9.844e-07,8.661e-07,7.62e-07,6.704e-07,5.898e-07,5.189e-07,4.565e-07,4.016e-07,3.534e-07,3.109e-07,2.735e-07,2.406e-07,2.117e-07,1.863e-07,1.639e-07,1.442e-07,1.268e-07,1.116e-07,9.818e-08,8.638e-08,7.6e-08,6.686e-08,5.882e-08,5.175e-08,4.553e-08,4.006e-08,3.524e-08,3.101e-08,2.728e-08,2.4e-08,2.112e-08,1.858e-08,1.634e-08,1.438e-08,1.265e-08,1.113e-08,9.793e-09]],"wait":{"known":8.193,"unsure":12.29,"ends":[3.904,30.05],"middle":{"known":5.679,"unsure":6.388}},"shift":{"hours":8.0,"known":0.6234,"unsure":0.5706,"ends":[0.2337,0.8711]},"pauses":{"on":0.3036,"wait":5.705,"shift":0.754},"spells":[{"spell":1.0,"wait":4.435,"shift":0.8546},{"spell":3.3,"wait":12.29,"shift":0.5706},{"spell":10.0,"wait":32.64,"shift":0.293},{"spell":30.0,"wait":167.1,"shift":0.08923}],"after":[0.5706,0.5642,0.558,0.5519,0.5459,0.54,0.5343,0.5286,0.5231,0.5177,0.5124,0.5072,0.5021,0.497,0.4921,0.4873,0.4825,0.4779,0.4733,0.4688,0.4644,0.4601,0.4559,0.4517,0.4476,0.4436,0.4396,0.4357,0.4319,0.4281,0.4244,0.4208,0.4172,0.4137,0.4102,0.4068,0.4035,0.4002,0.3969,0.3937,0.3906,0.3875,0.3844,0.3814,0.3785,0.3756,0.3727,0.3699,0.3671,0.3643,0.3616,0.359,0.3564,0.3538,0.3512,0.3487,0.3462,0.3438,0.3414,0.339,0.3366,0.3343,0.332,0.3298,0.3276,0.3254,0.3232,0.3211,0.319,0.3169,0.3148,0.3128,0.3108,0.3088,0.3069,0.3049,0.303,0.3011,0.2993,0.2974,0.2956,0.2938,0.2921,0.2903,0.2886,0.2869,0.2852,0.2835,0.2819,0.2802,0.2786,0.277,0.2754,0.2739,0.2723,0.2708,0.2693,0.2678,0.2663,0.2649,0.2634,0.262,0.2606,0.2592,0.2578,0.2565,0.2551,0.2538,0.2524,0.2511,0.2498,0.2485,0.2473,0.246,0.2448,0.2435,0.2423,0.2411,0.2399,0.2387,0.2375,0.2364,0.2352,0.2341,0.2329,0.2318,0.2307,0.2296,0.2285,0.2275,0.2264,0.2253,0.2243,0.2232,0.2222,0.2212,0.2202,0.2192,0.2182,0.2172,0.2162,0.2153,0.2143,0.2134,0.2124]},"basin":{"sources":336,"days":928,"same":0.4612,"empty":[{"empty":0,"days":624,"seen":362,"share":0.5801,"same":0.4586,"own":0.5553,"ends":0.5757,"memory":0.5766},{"empty":1,"days":184,"seen":53,"share":0.288,"same":0.4615,"own":0.3276,"ends":0.2791,"memory":0.2828},{"empty":2,"days":79,"seen":9,"share":0.1139,"same":0.458,"own":0.2182,"ends":0.1648,"memory":0.1254},{"empty":3,"days":32,"seen":4,"share":0.125,"same":0.4555,"own":0.1653,"ends":0.121,"memory":0.08086},{"empty":4,"days":8,"seen":0,"share":0.0,"same":0.4573,"own":0.163,"ends":0.115,"memory":0.0711},{"empty":5,"days":1,"seen":0,"share":0.0,"same":0.4417,"own":0.3012,"ends":0.2996,"memory":0.07082}],"beta":[0.4367,0.5558],"part_over":0.03711,"nats":{"same":-644.7,"own":-553.8,"ends":-549.2,"memory":-582.4},"gain":{"own":[67.63,114.2],"ends":[70.1,121.8],"memory":[42.47,81.57]},"memory":[0.7614,0.08078,0.7621],"one":{"days":8,"seen":2,"empty":6,"own":0.2709,"ends":0.03296,"memory":0.07469},"more":[-0.5465,9.952]},"well":{"looks":106,"empty":[1,2,3,4,5],"runs":[18,4,0,0,0],"expected":[17.48,3.593,0.7387,0.1518,0.03121],"chance":[0.2075,0.04308,0.00894,0.001856,0.0003851]},"level":0.9,"fewest":5}`);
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

// ---- tutorial 26.4: how long until the next leak
const D = DATA, S = D.source, LEVEL = pc(D.level, 0), dayTicks = range(0, S.hours.at(-1), 12).map((v) => [v, `${v} h`]), held = (v) => (v < 48 ? `${num(v, v < 10 ? 1 : 0)} hours` : `${num(v / 24, 1)} days`);

// the chance that nothing has come yet
function nothing(box, alt) {
  curves(box, alt, { x: S.hours, first: nearest(S.hours, 8), ticks: W2(dayTicks), xlab: "hours from now", ylab: "chance that no leak has begun yet", y: [0, 1.03], rows: shareRows, lines: () => [{ y: S.known, lo: S.band[1], hi: S.band[0], colour: "f4" }, { y: S.unsure, colour: "f1" }], keys: [["f4", `if the rate were ${num(S.rate, 1)} a day, and with the ends of its range`], ["f1", "all rates that fit, each with its chance"]], tell: (i) => [`After ${num(S.hours[i], 0)} hours: `, [pc(S.known[i], 0)], ` with one rate, and `, [pc(S.unsure[i], 0)], ` with all that fit (from ${pc(S.band[1][i], 0)} to ${pc(S.band[0][i], 0)}).`] });
  const w = S.wait; say(quiet(box), `The mean wait: `, [held(w.known)], ` with one rate, `, [held(w.unsure)], ` with all. Half of the waits are shorter than ${held(w.middle.known)} and ${held(w.middle.unsure)}.`);
}
const W2 = (t) => t.filter((_, k) => k % 2 === 0);

// your own rate and your own shift
function shift(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Leaks a day", -1, 1.3, 0.02, lg(S.rate), (v) => short(10 ** v)), b = slider(tools, "You stay", 1, 48, 1, S.shift.hours, (v) => `${v} h`), X = range(0, 48, 1), of = (r, h) => 1 - Math.exp((-r * h) / 24);
  const p = plot(box, alt, (W) => { const H = 240, f = frame(W, H, [0, 48], [0, 1.03], { yticks: [], left: 44, xticks: W2(dayTicks).filter(([v]) => v <= 48), x: "hours on site", y: "chance to see a leak begin" }), r = 10 ** a.value; return [H, f.s + rules(f, W, shareRows) + fill(area(X.map(f.X), X.map((h) => f.Y(of(S.range[0], h))), X.map((h) => f.Y(of(S.range[1], h)))), "f1", 0.14) + line(path(X.map(f.X), X.map((h) => f.Y(of(r, h)))), "f4", 2.4) + dot(f.X(b.value), f.Y(of(r, b.value)), "f4", 6)]; });
  key(box, [["f4", "your rate"], ["f1", "the range of our source"]]); const out = quiet(box), go = () => { a.put(); b.put(); p.redraw(); const r = 10 ** a.value; say(out, `${short(r)} leaks a day: one every `, [held(24 / r)], ` on average. In ${b.value} hours you see one begin with a chance of `, [pc(of(r, b.value), 0)], `, and you'd see ${short((r * b.value) / 24)} on average.`); }; for (const e of [a, b]) e.input.addEventListener("input", go); go();
  const q = S.pauses; say(quiet(box), `Our source, with every rate that fits, in ${S.shift.hours} hours: `, ...S.spells.flatMap((r, k) => [[pc(r.shift, 0)], ` if a leak lasts ${short(r.spell)} h (a mean wait of ${held(r.wait)})${k < S.spells.length - 1 ? ", " : ". "}`]), `With the middle rate, and if a leak only begins when none is on (${pc(1 - q.on, 0)} of the time): `, [pc(q.shift, 0)], ` and ${held(q.wait)}.`);
}

// the next shift, after a quiet stretch
function after(box, alt) {
  curves(box, alt, { x: S.hours, first: 0, ticks: W2(dayTicks), xlab: "hours that somebody watched, and nothing began", ylab: `a leak in the next ${S.shift.hours} hours`, y: [0, 0.72], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), lines: () => [{ y: S.hours.map(() => S.shift.known), colour: "f4" }, { y: S.after, colour: "f1" }], keys: [["f4", "one known rate: it forgets"], ["f1", "a rate we have to learn: quiet is news"]], tell: (i) => [`After ${num(S.hours[i], 0)} quiet hours the next shift sees a leak begin with `, [pc(S.shift.known, 0)], ` if the rate is known, and with `, [pc(S.after[i], 0)], ` if it isn't.`] });
}

// every source: seen again after so many empty days?
function basin(box, alt) {
  const B = D.basin, E = B.empty.filter((e) => e.days >= D.fewest), curve = (f, k, c) => line(path(E.map((e) => f.X(e.empty)), E.map((e) => f.Y(e[k]))), c, 2.4) + E.map((e) => dot(f.X(e.empty), f.Y(e[k]), c, 4)).join(""); barsOf(box, alt, () => [[E.map((e) => e.share), "f4"]], { ticks: E.map((e) => [e.empty, String(e.empty)]), xlab: "days with looks, all empty, since it was last seen", ylab: "seen on the next day with looks", top: 0.66, rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), first: 0, more: (f) => curve(f, "same", "f2") + curve(f, "own", "f1") + curve(f, "ends", "f3") + curve(f, "memory", "ink"), keys: [["f4", "what the aircraft saw", "dot"], ["f2", "one chance for all"], ["f1", "each source has its own, and keeps it"], ["f3", "… and may end for good"], ["ink", "all alike, but leaks last for days"]], tell: (i) => [`After ${E[i].empty ? some(E[i].empty, "empty day") : "a day that saw it"}: seen on `, [`${E[i].seen} of ${E[i].days}`], ` (${pc(E[i].share, 0)}). One chance for all says ${pc(E[i].same, 0)}, a chance for each source `, [pc(E[i].own, 0)], `, with an end ${pc(E[i].ends, 0)}, and leaks that last ${pc(E[i].memory, 0)}.`] });
  const N = B.nats; say(quiet(box), `${B.sources} sources, ${B.days} days. Each strip of the basin is forecast from the others. Against one chance for all, a chance of its own for each source gains `, [`${num(N.own - N.same, 0)} nats`], ` (${num(B.gain.own[0], 0)} to ${num(B.gain.own[1], 0)}). An end adds ${num(N.ends - N.own, 1)} (${num(B.more[0], 1)} to ${num(B.more[1], 1)}); ${pc(B.part_over, 0)} of the sources would end between one day with looks and the next. Sources that are all alike, with leaks that last, gain ${num(N.memory - N.same, 0)} (${num(B.gain.memory[0], 0)} to ${num(B.gain.memory[1], 0)}).`);
  const O = B.one, [stays, begins, sees] = B.memory; say(quiet(box), `The source of 26.3 has been empty on its last ${some(O.empty, "day")}. Seen on the next one: `, [pc(O.own, 0)], ` if its chance never changes, `, [pc(O.ends, 0)], ` if it may have ended, and ${pc(O.memory, 0)} if leaks last for days. The chances of a source follow a beta law with ${num(B.beta[0], 2)} and ${num(B.beta[1], 2)}. Leaks that last: on again the next day in ${pc(stays, 0)}, begun anew in ${pc(begins, 0)}, and seen in ${pc(sees, 0)}.`);
}

// empty looks in a row at a well that leaked for ten months
function well(box, alt) {
  const W3 = D.well; barsOf(box, alt, () => [[W3.runs, "f4"], [W3.expected, "f1"]], { ticks: W3.empty.map((v, k) => [k, v === 5 ? "5" : `${v}`]), xlab: "at least so many empty looks in a row", ylab: "stretches in ten months", rows: [0, 5, 10, 15].map((v) => [v, String(v)]), first: 1, keys: [["f4", "what we count", "dot"], ["f1", "if every look is empty or not on its own", "dot"]], tell: (i) => [`${some(W3.empty[i], "empty look")} in a row: `, [some(W3.runs[i], "stretch", "stretches")], ` in ${W3.looks} looks, and we'd expect ${num(W3.expected[i], 1)}. A given stretch gets that long, though the leak goes on, with a chance of `, [pc(W3.chance[i], W3.chance[i] < 0.01 ? 2 : 1)], "."] });
}

const FIGURES = { nothing, shift, after, basin, well };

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
