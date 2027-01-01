// The figures of 'ftm_next_leak.md': written by geobench's reports/ftm-persistency/draw.py.
const DATA = JSON.parse(`{"source":{"rate":2.745,"range":[0.7485,5.761],"hours":[0.0,0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,7.5,8.0,8.5,9.0,9.5,10.0,10.5,11.0,11.5,12.0,12.5,13.0,13.5,14.0,14.5,15.0,15.5,16.0,16.5,17.0,17.5,18.0,18.5,19.0,19.5,20.0,20.5,21.0,21.5,22.0,22.5,23.0,23.5,24.0,24.5,25.0,25.5,26.0,26.5,27.0,27.5,28.0,28.5,29.0,29.5,30.0,30.5,31.0,31.5,32.0,32.5,33.0,33.5,34.0,34.5,35.0,35.5,36.0,36.5,37.0,37.5,38.0,38.5,39.0,39.5,40.0,40.5,41.0,41.5,42.0,42.5,43.0,43.5,44.0,44.5,45.0,45.5,46.0,46.5,47.0,47.5,48.0,48.5,49.0,49.5,50.0,50.5,51.0,51.5,52.0,52.5,53.0,53.5,54.0,54.5,55.0,55.5,56.0,56.5,57.0,57.5,58.0,58.5,59.0,59.5,60.0,60.5,61.0,61.5,62.0,62.5,63.0,63.5,64.0,64.5,65.0,65.5,66.0,66.5,67.0,67.5,68.0,68.5,69.0,69.5,70.0,70.5,71.0,71.5,72.0],"known":[1.0,0.9444,0.8919,0.8423,0.7955,0.7513,0.7095,0.6701,0.6328,0.5977,0.5644,0.5331,0.5034,0.4754,0.449,0.4241,0.4005,0.3782,0.3572,0.3373,0.3186,0.3009,0.2842,0.2684,0.2534,0.2394,0.226,0.2135,0.2016,0.1904,0.1798,0.1698,0.1604,0.1515,0.1431,0.1351,0.1276,0.1205,0.1138,0.1075,0.1015,0.09586,0.09053,0.0855,0.08074,0.07626,0.07202,0.06801,0.06423,0.06066,0.05729,0.05411,0.0511,0.04826,0.04557,0.04304,0.04065,0.03839,0.03626,0.03424,0.03234,0.03054,0.02884,0.02724,0.02572,0.02429,0.02294,0.02167,0.02046,0.01933,0.01825,0.01724,0.01628,0.01537,0.01452,0.01371,0.01295,0.01223,0.01155,0.01091,0.0103,0.009729,0.009189,0.008678,0.008195,0.00774,0.00731,0.006903,0.006519,0.006157,0.005815,0.005492,0.005186,0.004898,0.004626,0.004369,0.004126,0.003896,0.00368,0.003475,0.003282,0.0031,0.002927,0.002765,0.002611,0.002466,0.002329,0.002199,0.002077,0.001962,0.001853,0.00175,0.001652,0.00156,0.001474,0.001392,0.001314,0.001241,0.001172,0.001107,0.001046,0.0009875,0.0009326,0.0008808,0.0008318,0.0007856,0.0007419,0.0007007,0.0006617,0.0006249,0.0005902,0.0005574,0.0005264,0.0004971,0.0004695,0.0004434,0.0004188,0.0003955,0.0003735,0.0003527,0.0003331,0.0003146,0.0002971,0.0002806,0.000265],"unsure":[1.0,0.9449,0.8938,0.8463,0.8021,0.761,0.7226,0.6867,0.6532,0.6218,0.5924,0.5649,0.539,0.5147,0.4918,0.4702,0.4499,0.4308,0.4127,0.3956,0.3794,0.3641,0.3497,0.3359,0.3229,0.3106,0.2989,0.2877,0.2771,0.267,0.2574,0.2483,0.2396,0.2313,0.2233,0.2158,0.2085,0.2016,0.195,0.1887,0.1826,0.1768,0.1712,0.1659,0.1608,0.1559,0.1512,0.1467,0.1424,0.1382,0.1342,0.1303,0.1266,0.123,0.1196,0.1163,0.1131,0.11,0.1071,0.1042,0.1015,0.0988,0.09624,0.09376,0.09136,0.08905,0.08681,0.08465,0.08256,0.08054,0.07858,0.07668,0.07485,0.07307,0.07135,0.06969,0.06807,0.06651,0.06499,0.06352,0.06209,0.0607,0.05936,0.05805,0.05678,0.05555,0.05436,0.0532,0.05207,0.05097,0.04991,0.04887,0.04786,0.04688,0.04593,0.045,0.0441,0.04322,0.04236,0.04153,0.04071,0.03992,0.03915,0.0384,0.03767,0.03696,0.03626,0.03558,0.03492,0.03428,0.03365,0.03303,0.03243,0.03185,0.03128,0.03072,0.03018,0.02965,0.02913,0.02862,0.02813,0.02764,0.02717,0.02671,0.02626,0.02581,0.02538,0.02496,0.02455,0.02414,0.02375,0.02336,0.02298,0.02261,0.02225,0.0219,0.02155,0.02121,0.02088,0.02055,0.02024,0.01992,0.01962,0.01932,0.01902],"band":[[1.0,0.9845,0.9693,0.9543,0.9395,0.925,0.9107,0.8966,0.8827,0.8691,0.8556,0.8424,0.8293,0.8165,0.8039,0.7914,0.7792,0.7671,0.7553,0.7436,0.7321,0.7208,0.7096,0.6986,0.6878,0.6772,0.6667,0.6564,0.6462,0.6362,0.6264,0.6167,0.6071,0.5978,0.5885,0.5794,0.5704,0.5616,0.5529,0.5444,0.5359,0.5276,0.5195,0.5114,0.5035,0.4957,0.4881,0.4805,0.4731,0.4658,0.4586,0.4515,0.4445,0.4376,0.4308,0.4242,0.4176,0.4111,0.4048,0.3985,0.3924,0.3863,0.3803,0.3744,0.3686,0.3629,0.3573,0.3518,0.3463,0.341,0.3357,0.3305,0.3254,0.3204,0.3154,0.3105,0.3057,0.301,0.2963,0.2917,0.2872,0.2828,0.2784,0.2741,0.2699,0.2657,0.2616,0.2575,0.2535,0.2496,0.2458,0.242,0.2382,0.2345,0.2309,0.2273,0.2238,0.2203,0.2169,0.2136,0.2103,0.207,0.2038,0.2007,0.1976,0.1945,0.1915,0.1885,0.1856,0.1827,0.1799,0.1771,0.1744,0.1717,0.169,0.1664,0.1638,0.1613,0.1588,0.1564,0.1539,0.1516,0.1492,0.1469,0.1446,0.1424,0.1402,0.138,0.1359,0.1338,0.1317,0.1297,0.1277,0.1257,0.1237,0.1218,0.1199,0.1181,0.1163,0.1145,0.1127,0.111,0.1092,0.1075,0.1059],[1.0,0.8869,0.7866,0.6976,0.6188,0.5488,0.4867,0.4317,0.3829,0.3396,0.3012,0.2671,0.2369,0.2101,0.1863,0.1653,0.1466,0.13,0.1153,0.1023,0.09069,0.08044,0.07134,0.06327,0.05612,0.04977,0.04414,0.03915,0.03472,0.0308,0.02731,0.02422,0.02148,0.01905,0.0169,0.01499,0.01329,0.01179,0.01046,0.009274,0.008225,0.007295,0.00647,0.005738,0.00509,0.004514,0.004003,0.003551,0.003149,0.002793,0.002477,0.002197,0.001949,0.001728,0.001533,0.001359,0.001206,0.001069,0.0009484,0.0008411,0.000746,0.0006616,0.0005868,0.0005204,0.0004616,0.0004094,0.0003631,0.000322,0.0002856,0.0002533,0.0002247,0.0001993,0.0001767,0.0001567,0.000139,0.0001233,0.0001093,9.698e-05,8.601e-05,7.629e-05,6.766e-05,6.001e-05,5.322e-05,4.72e-05,4.186e-05,3.713e-05,3.293e-05,2.921e-05,2.59e-05,2.297e-05,2.038e-05,1.807e-05,1.603e-05,1.422e-05,1.261e-05,1.118e-05,9.917e-06,8.796e-06,7.801e-06,6.919e-06,6.136e-06,5.442e-06,4.827e-06,4.281e-06,3.797e-06,3.367e-06,2.987e-06,2.649e-06,2.349e-06,2.084e-06,1.848e-06,1.639e-06,1.454e-06,1.289e-06,1.143e-06,1.014e-06,8.994e-07,7.977e-07,7.075e-07,6.275e-07,5.565e-07,4.936e-07,4.378e-07,3.883e-07,3.443e-07,3.054e-07,2.709e-07,2.402e-07,2.131e-07,1.89e-07,1.676e-07,1.486e-07,1.318e-07,1.169e-07,1.037e-07,9.197e-08,8.157e-08,7.235e-08,6.417e-08,5.691e-08,5.047e-08,4.477e-08,3.97e-08,3.521e-08,3.123e-08]],"wait":{"known":8.742,"unsure":13.11,"ends":[4.166,32.07],"middle":{"known":6.06,"unsure":6.817}},"shift":{"hours":8.0,"known":0.5995,"unsure":0.5501,"ends":[0.2208,0.8534]},"pauses":{"on":0.3036,"wait":6.088,"shift":0.7313},"spells":[{"spell":1.0,"wait":4.559,"shift":0.8489},{"spell":3.3,"wait":13.11,"shift":0.5501},{"spell":10.0,"wait":35.48,"shift":0.2741},{"spell":30.0,"wait":186.8,"shift":0.0804}],"after":[0.5501,0.5441,0.5383,0.5326,0.527,0.5215,0.5161,0.5108,0.5056,0.5005,0.4956,0.4907,0.4859,0.4811,0.4765,0.472,0.4675,0.4631,0.4588,0.4546,0.4505,0.4464,0.4424,0.4384,0.4346,0.4307,0.427,0.4233,0.4197,0.4161,0.4126,0.4092,0.4058,0.4025,0.3992,0.396,0.3928,0.3897,0.3866,0.3835,0.3805,0.3776,0.3747,0.3719,0.369,0.3663,0.3635,0.3608,0.3582,0.3556,0.353,0.3505,0.348,0.3455,0.343,0.3406,0.3383,0.3359,0.3336,0.3314,0.3291,0.3269,0.3247,0.3226,0.3204,0.3183,0.3163,0.3142,0.3122,0.3102,0.3082,0.3063,0.3043,0.3024,0.3006,0.2987,0.2969,0.2951,0.2933,0.2915,0.2898,0.2881,0.2864,0.2847,0.283,0.2814,0.2797,0.2781,0.2765,0.275,0.2734,0.2719,0.2704,0.2689,0.2674,0.2659,0.2644,0.263,0.2616,0.2602,0.2588,0.2574,0.256,0.2547,0.2534,0.252,0.2507,0.2494,0.2482,0.2469,0.2456,0.2444,0.2432,0.2419,0.2407,0.2395,0.2384,0.2372,0.236,0.2349,0.2337,0.2326,0.2315,0.2304,0.2293,0.2282,0.2271,0.2261,0.225,0.224,0.2229,0.2219,0.2209,0.2199,0.2189,0.2179,0.2169,0.216,0.215,0.214,0.2131,0.2122,0.2112,0.2103,0.2094]},"basin":{"sources":336,"days":928,"same":0.4612,"empty":[{"empty":0,"days":624,"seen":362,"share":0.5801,"same":0.4586,"own":0.5553,"ends":0.5757,"memory":0.5766},{"empty":1,"days":184,"seen":53,"share":0.288,"same":0.4615,"own":0.3276,"ends":0.2791,"memory":0.2828},{"empty":2,"days":79,"seen":9,"share":0.1139,"same":0.458,"own":0.2182,"ends":0.1648,"memory":0.1254},{"empty":3,"days":32,"seen":4,"share":0.125,"same":0.4555,"own":0.1653,"ends":0.121,"memory":0.08086},{"empty":4,"days":8,"seen":0,"share":0.0,"same":0.4573,"own":0.163,"ends":0.115,"memory":0.0711},{"empty":5,"days":1,"seen":0,"share":0.0,"same":0.4417,"own":0.3012,"ends":0.2996,"memory":0.07082}],"beta":[0.4367,0.5558],"part_over":0.03711,"nats":{"same":-644.7,"own":-553.8,"ends":-549.2,"memory":-582.4},"gain":{"own":[67.63,114.2],"ends":[70.1,121.8],"memory":[42.47,81.57]},"memory":[0.7614,0.08078,0.7621],"one":{"days":8,"seen":2,"empty":6,"own":0.2709,"ends":0.03296,"memory":0.07469},"more":[-0.5465,9.952]},"well":{"looks":106,"empty":[1,2,3,4,5],"runs":[18,4,0,0,0],"expected":[17.48,3.593,0.7387,0.1518,0.03121],"chance":[0.2075,0.04308,0.00894,0.001856,0.0003851]},"level":0.9,"fewest":5}`);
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
