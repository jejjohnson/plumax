// The figures of 'ftm_tip_and_cue.md': written by geobench's reports/ftm-planet-plumes/draw.py.
const DATA = JSON.parse(`{"odds":{"tanager":{"near":{"looks":[21797,810,636,587,654],"hit":[0.1124,0.3568,0.4308,0.6883,0.8364],"found":[0.2233,1.343,1.699,4.177,8.953]},"ring":{"looks":[475,411,609,1192,1505,2429,17863],"hit":[0.7726,0.747,0.6174,0.3893,0.2897,0.1894,0.08694],"found":[6.106,5.625,5.075,1.822,0.7056,0.3925,0.1596]}},"emit":{"near":{"looks":[21582,1144,876,600,313],"hit":[0.04921,0.1451,0.2591,0.395,0.6582],"found":[0.1494,0.5027,1.216,2.292,6.915]},"ring":{"looks":[137,270,600,1926,3061,4847,13674],"hit":[0.5912,0.437,0.3483,0.2222,0.09049,0.05447,0.0381],"found":[5.489,3.359,2.354,1.095,0.277,0.1693,0.1138]}}},"hunt":{"random":[[0.0,0.01003,0.01973,0.0313,0.04598,0.05475,0.06796,0.07545,0.08796,0.09832,0.1069,0.1158,0.1298,0.1378,0.1482,0.1612,0.1703,0.1791,0.1899,0.206,0.2132,0.2201,0.2284,0.2408,0.2581,0.2664,0.2763,0.2858,0.2911,0.3023,0.3069,0.3169,0.3253,0.3307,0.338,0.3483,0.3555,0.362,0.3672,0.3763,0.3847,0.3932,0.4005,0.4066,0.4109,0.418,0.4216,0.4277,0.4373,0.4459,0.4522,0.4626,0.4671,0.473,0.4779,0.4864,0.495,0.5021,0.506,0.515,0.5226],[0.0,0.004992,0.01219,0.01915,0.02866,0.03473,0.04376,0.05541,0.06333,0.07442,0.07938,0.09106,0.09628,0.1062,0.117,0.1296,0.1381,0.143,0.149,0.1578,0.1659,0.1749,0.184,0.1982,0.2072,0.2137,0.2221,0.2304,0.2396,0.2451,0.2496,0.2658,0.2782,0.2837,0.288,0.2924,0.3023,0.3138,0.3289,0.3389,0.3522,0.3581,0.3622,0.37,0.379,0.3871,0.3919,0.3955,0.4026,0.4066,0.413,0.4165,0.426,0.4357,0.444,0.4492,0.453,0.4617,0.4667,0.4716,0.4756],[0.0,0.0227,0.04176,0.05217,0.06115,0.07516,0.09315,0.1077,0.1159,0.1387,0.1473,0.1767,0.1805,0.1941,0.2046,0.2124,0.2204,0.2383,0.2525,0.2609,0.2659,0.269,0.282,0.2865,0.2927,0.3018,0.309,0.3152,0.3311,0.3402,0.3525,0.3605,0.3755,0.3865,0.3938,0.4,0.4114,0.421,0.4262,0.4427,0.45,0.4606,0.4724,0.4767,0.4829,0.4943,0.4973,0.5012,0.5053,0.5108,0.5166,0.52,0.526,0.5273,0.5332,0.5539,0.5561,0.5594,0.5619,0.5749,0.5798]],"blind":[[0.0,0.009045,0.02056,0.02927,0.03691,0.05017,0.05943,0.06743,0.07524,0.08607,0.09657,0.1034,0.1155,0.1245,0.1369,0.1489,0.1554,0.1674,0.1787,0.1862,0.2021,0.2144,0.2224,0.2278,0.2351,0.2469,0.2596,0.2657,0.2749,0.2822,0.2914,0.3061,0.3201,0.3421,0.3538,0.3676,0.3882,0.3999,0.4076,0.4204,0.4314,0.443,0.4648,0.4812,0.5006,0.5185,0.525,0.5489,0.5671,0.5827,0.5936,0.6122,0.6216,0.6354,0.6482,0.6622,0.6763,0.6893,0.7092,0.7235,0.7363],[0.0,0.002729,0.008636,0.01528,0.02003,0.02539,0.03452,0.0427,0.05266,0.0602,0.06501,0.07302,0.08307,0.09045,0.09734,0.1036,0.1139,0.1198,0.1245,0.1331,0.1414,0.1512,0.1606,0.171,0.1797,0.1832,0.1882,0.1984,0.2058,0.2104,0.2219,0.229,0.2429,0.2437,0.245,0.2457,0.247,0.2472,0.2477,0.2508,0.251,0.2525,0.2538,0.2543,0.2551,0.2554,0.2556,0.2584,0.2588,0.2594,0.2601,0.2626,0.2635,0.264,0.2648,0.2663,0.2668,0.2784,0.285,0.2945,0.3047],[0.0,0.0205,0.0351,0.04421,0.05595,0.06908,0.08088,0.08925,0.1054,0.1157,0.1274,0.1374,0.1506,0.1582,0.1668,0.1809,0.1916,0.2019,0.2168,0.2276,0.2421,0.2476,0.2633,0.2716,0.287,0.2947,0.3095,0.3279,0.3616,0.3682,0.372,0.3871,0.3979,0.406,0.4547,0.4646,0.4712,0.4903,0.501,0.5116,0.5205,0.5295,0.5437,0.5699,0.5966,0.6076,0.6112,0.6149,0.6241,0.651,0.6613,0.6713,0.6781,0.7041,0.7106,0.7155,0.726,0.739,0.752,0.7668,0.7774]],"known":[[0.0,0.1756,0.2005,0.2026,0.2252,0.2522,0.2867,0.3002,0.3161,0.3349,0.3565,0.3875,0.407,0.4229,0.4346,0.4425,0.4601,0.4733,0.482,0.491,0.4998,0.5062,0.515,0.5232,0.5361,0.5484,0.5591,0.5677,0.5725,0.5807,0.5864,0.5982,0.6156,0.6205,0.6282,0.6347,0.6376,0.6398,0.6433,0.6454,0.6466,0.6508,0.654,0.6564,0.6578,0.6603,0.6637,0.6671,0.6688,0.6725,0.6756,0.678,0.681,0.6836,0.6863,0.6884,0.6903,0.6935,0.6962,0.6995,0.7034],[0.0,0.1727,0.1957,0.1989,0.2109,0.2458,0.2786,0.2921,0.31,0.3282,0.3491,0.3718,0.3986,0.4153,0.4266,0.4331,0.4522,0.4649,0.4746,0.4832,0.4905,0.4988,0.5072,0.5166,0.5262,0.531,0.5488,0.5593,0.562,0.5644,0.5743,0.5776,0.5833,0.5903,0.6031,0.6258,0.6286,0.6301,0.6327,0.6349,0.637,0.6385,0.6389,0.641,0.6465,0.6513,0.654,0.6564,0.6595,0.6628,0.667,0.6688,0.6712,0.6747,0.6764,0.6781,0.6823,0.6845,0.687,0.6894,0.6905],[0.0,0.1788,0.2033,0.2134,0.233,0.2584,0.2932,0.3064,0.3217,0.3426,0.3645,0.3993,0.4172,0.4297,0.442,0.4506,0.47,0.4828,0.4907,0.5019,0.5077,0.5189,0.5262,0.536,0.5457,0.5603,0.5729,0.5912,0.6004,0.6147,0.6196,0.6277,0.6314,0.6365,0.6406,0.6471,0.6501,0.6527,0.6554,0.6562,0.6586,0.6595,0.6629,0.6686,0.6726,0.6741,0.6765,0.6791,0.6835,0.6846,0.6873,0.6906,0.6937,0.6966,0.6993,0.7026,0.7066,0.7093,0.7125,0.7162,0.7197]],"list":[[0.0,0.1764,0.3075,0.3896,0.4426,0.4756,0.4976,0.5201,0.5463,0.5686,0.585,0.6021,0.6268,0.6375,0.6412,0.6459,0.6522,0.6552,0.6587,0.663,0.668,0.6718,0.6756,0.6789,0.6829,0.6881,0.6938,0.6989,0.7025,0.7063,0.7097,0.7124,0.7173,0.7207,0.7253,0.731,0.7341,0.7377,0.7435,0.7467,0.752,0.7565,0.7605,0.765,0.769,0.7731,0.778,0.7818,0.7844,0.788,0.7904,0.7949,0.798,0.8007,0.8068,0.811,0.8166,0.8209,0.8253,0.8309,0.8343],[0.0,0.1683,0.2996,0.3794,0.4319,0.4656,0.4869,0.5096,0.5331,0.5588,0.5697,0.5805,0.5926,0.628,0.6307,0.6343,0.6391,0.6435,0.6463,0.6503,0.6536,0.657,0.6608,0.6648,0.6688,0.6734,0.6767,0.6832,0.6869,0.6905,0.6944,0.6972,0.701,0.7037,0.7074,0.7147,0.7172,0.722,0.7242,0.7276,0.7345,0.7378,0.7431,0.7447,0.7481,0.7503,0.7544,0.7586,0.7631,0.768,0.7704,0.7773,0.782,0.7859,0.7877,0.793,0.7969,0.7984,0.8037,0.8132,0.8184],[0.0,0.1796,0.3106,0.3991,0.4511,0.4865,0.5094,0.5311,0.5576,0.582,0.6126,0.6248,0.6392,0.6475,0.652,0.6607,0.6644,0.6683,0.6745,0.6779,0.6833,0.6878,0.6942,0.6989,0.7027,0.7069,0.7101,0.7152,0.7213,0.7243,0.7288,0.7342,0.7438,0.7461,0.7476,0.7523,0.754,0.7587,0.7629,0.7657,0.7685,0.7722,0.7757,0.7798,0.7851,0.7874,0.7921,0.7963,0.8019,0.8076,0.8118,0.8182,0.8204,0.8251,0.8279,0.833,0.8385,0.841,0.8454,0.8467,0.8525]],"clever":[[0.0,0.1034,0.221,0.3607,0.3972,0.4362,0.4918,0.5111,0.5207,0.5326,0.5467,0.5663,0.5826,0.6061,0.6171,0.6219,0.6305,0.6329,0.6368,0.6424,0.6474,0.6838,0.6893,0.6924,0.6953,0.6974,0.6995,0.7025,0.705,0.7087,0.7126,0.717,0.7213,0.7247,0.7285,0.7325,0.7351,0.7391,0.7429,0.7471,0.7514,0.756,0.7594,0.7629,0.7676,0.7715,0.7754,0.7798,0.7828,0.7866,0.7907,0.7945,0.7992,0.803,0.8068,0.8103,0.814,0.818,0.8226,0.829,0.8322],[0.0,0.0597,0.1114,0.1362,0.242,0.4088,0.4264,0.4397,0.4527,0.4841,0.5332,0.5493,0.5524,0.5658,0.5796,0.6014,0.6172,0.6212,0.6276,0.6306,0.6349,0.6395,0.6487,0.6869,0.692,0.6959,0.6981,0.7,0.7026,0.7051,0.7074,0.7099,0.7117,0.7144,0.719,0.7238,0.7274,0.7316,0.7365,0.7391,0.7397,0.7438,0.7493,0.7526,0.7554,0.7597,0.7624,0.7653,0.7688,0.7713,0.7747,0.7807,0.7832,0.7853,0.7907,0.7953,0.7989,0.8053,0.8065,0.8116,0.8152],[0.0,0.144,0.2707,0.3679,0.4083,0.4539,0.5022,0.5189,0.5341,0.5565,0.5674,0.5834,0.6045,0.6214,0.6309,0.6358,0.665,0.6716,0.6768,0.6855,0.6892,0.6906,0.6929,0.6959,0.6972,0.6981,0.7021,0.7075,0.713,0.7166,0.7198,0.726,0.7298,0.7323,0.7373,0.7418,0.7475,0.7503,0.7552,0.7581,0.7649,0.7697,0.7737,0.777,0.7789,0.7825,0.7855,0.791,0.7945,0.799,0.8036,0.806,0.8086,0.8106,0.8155,0.8207,0.8289,0.833,0.837,0.8401,0.8462]]},"census":{"random":{"middle":[0.8964,0.9261,0.9721,0.9842,0.9952],"range":[[0.4621,0.556,0.671,0.7624,0.8561],[1.876,1.579,1.397,1.274,1.161]],"off":[0.4531,0.3208,0.2275,0.1534,0.09582]},"busy":{"middle":[10.98,8.086,5.135,3.112,1.74],"range":[[9.661,7.315,4.682,2.867,1.611],[12.51,8.967,5.648,3.365,1.879]],"off":[10.05,7.131,4.161,2.121,0.7463]},"shared":{"middle":[0.9022,0.9515,0.9783,0.9917,0.9998],"range":[[0.4889,0.6156,0.7037,0.7908,0.8556],[1.857,1.554,1.396,1.238,1.142]],"off":[0.4389,0.2977,0.2128,0.1381,0.08732]},"doubt":{"middle":[0.9652,0.9803,0.9999,0.994,1.002],"range":[[0.6216,0.7124,0.8025,0.8667,0.9154],[1.514,1.361,1.226,1.143,1.089]],"off":[0.2834,0.1994,0.1323,0.08199,0.05295]}},"round":50,"budgets":[100,200,400,800,1600]}`);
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

// ---- what the figures of chapter 34 share: shares on an axis, and ticks for classes
const tenths = (a, b, step = 0.2) => range(a, b, step).map((v) => [v, pc(v, 0)]);
const named = (words) => words.map((w, k) => [k, w]);
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));

// ---- tutorial 34.4: a wide eye tells a sharp one where to look
const D = DATA, SHARP = { tanager: ["Tanager-1", "f1"], emit: ["EMIT", "f4"] };
const both = (of) => Object.entries(SHARP).map(([k, [, colour]]) => ({ y: of(D.odds[k]), colour, dots: true }));
const keysOf = Object.values(SHARP).map(([w, c]) => [c, w]);

// ---- how often a sharp look holds a plume, by what TROPOMI saw near it, and how far
function odds(box, alt) {
  const near = ["none", "1", "2 to 4", "5 to 14", "15 and more"], ring = ["5", "10", "20", "50", "100", "200", "more"];
  const one = (part, words, xlab, tell) => (h) => curves(h, alt, { x: words.map((_, k) => k), ticks: named(words.map((w) => w.replace(" to ", "–").replace(" and more", "+"))), xlab, ylab: "looks with a plume", y: [0, 1], rows: tenths(0, 1), lines: () => both((o) => o[part].hit), keys: keysOf, first: 0, tell: (i) => [tell(i), [`Tanager-1 found a plume in ${pc(D.odds.tanager[part].hit[i], 0)}`], ` of ${count(D.odds.tanager[part].looks[i])} looks, EMIT in ${pc(D.odds.emit[part].hit[i], 0)} of ${count(D.odds.emit[part].looks[i])}.`] });
  views(box, ["how many plumes near", "how far the nearest is"], 0, [
    one("near", near, "plumes of TROPOMI in 2021 within 50 km", (i) => (i ? `Where TROPOMI saw ${near[i]} plume${i > 1 ? "s" : ""}: ` : "Where TROPOMI saw none: ")),
    one("ring", ring, "km to TROPOMI's nearest plume, up to", (i) => (i < 6 ? `Nearest plume ${i ? ring[i - 1] + " to " : "within "}${ring[i]} km away: ` : "Nearest plume more than 200 km away: ")),
  ]);
}

// ---- a hunt with a limited number of looks
function hunt(box, alt) {
  const rules_ = { list: ["down TROPOMI's list", "f1"], clever: ["the most methane expected", "f3"], known: ["back to known plumes", "f2"], random: ["anywhere", "ink"] }, x = D.hunt.list[0].map((_, k) => k * D.round);
  curves(box, alt, { x, first: 4, ticks: [0, 1000, 2000, 3000].map((v) => [v, count(v)]), xlab: "looks", ylab: "methane found", y: [0, 1], rows: tenths(0, 1), lines: () => Object.entries(rules_).map(([k, [, colour]]) => ({ y: D.hunt[k][0], lo: D.hunt[k][1], hi: D.hunt[k][2], colour })), keys: Object.values(rules_).map(([w, c]) => [c, w]), tell: (i) => [`After ${count(x[i])} looks: `, [`${pc(D.hunt.list[0][i], 0)} of the methane down the list`], `, ${pc(D.hunt.clever[0][i], 0)} by the most expected, ${pc(D.hunt.known[0][i], 0)} back at known plumes and ${pc(D.hunt.random[0][i], 0)} anywhere.`] });
}

// ---- the same looks as a census
function census(box, alt) {
  const ways = { doubt: ["more looks where the gas varies most", "f1"], shared: ["each class its share", "f3"], random: ["anywhere", "ink"], busy: ["busiest places, taken for the world", "f4"] }, b = D.budgets;
  const many = b.map((v) => [v, count(v)]), off = (h) => curves(h, alt, { x: b, log: true, ticks: many, first: 1, xlab: "looks", ylab: "typical error of the total", y: [0, 0.5], rows: tenths(0, 0.5, 0.1), lines: () => ["doubt", "shared", "random"].map((k) => ({ y: D.census[k].off, colour: ways[k][1], dots: true })), keys: ["doubt", "shared", "random"].map((k) => [ways[k][1], ways[k][0]]), tell: (i) => [`With ${count(b[i])} looks the total is off by `, [`${pc(D.census.doubt.off[i], 0)} if the looks go where the gas varies most`], `, by ${pc(D.census.shared.off[i], 0)} if each class gets its share, and by ${pc(D.census.random.off[i], 0)} if they go anywhere.`] });
  const where = (h) => rowsOf(h, alt, Object.keys(ways).map((k) => ({ words: ways[k][0], half: lg(D.census[k].middle[1]), likely: D.census[k].range.map((r) => lg(r[1])), colour: ways[k][1] })), { first: 3, x: [-0.4, 1.3], ticks: [0.5, 1, 2, 5, 10, 20].map((v) => [lg(v), `${short(v)} ×`]), xlab: `total said over true total, ${count(b[1])} looks`, tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [`${num(10 ** r.half, r.half > 0.3 ? 1 : 2)} times the true total`], `. 9 of 10 tries: ${num(10 ** r.likely[0], 2)} to ${num(10 ** r.likely[1], 2)}.`] });
  views(box, ["how far off", "where it lands"], 0, [off, where]);
}

const FIGURES = { odds, hunt, census };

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
