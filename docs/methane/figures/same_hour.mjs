// The figures of 'ftm_same_hour.md': written by geobench's reports/ftm-memory/draw.py.
const DATA = JSON.parse(`{"site":{"all":{"days":70,"share":[0.4819,0.5207,0.5062,0.4302,0.4612,0.4021,0.4776,0.4419,0.4624,0.4336,0.3219,0.2598,0.2288,0.235,0.2062,0.1626,0.1705,0.2245,0.3352,0.4662,0.5355,0.5502,0.5612,0.4924],"ends":[[0.3905,0.4347,0.4176,0.3443,0.3759,0.3133,0.3938,0.3567,0.3776,0.3495,0.2436,0.1888,0.1628,0.1657,0.1417,0.106,0.1112,0.15,0.251,0.3795,0.4464,0.4624,0.4745,0.4028],[0.5691,0.6081,0.5931,0.5131,0.5412,0.4881,0.5614,0.525,0.5424,0.515,0.4,0.3314,0.2943,0.3069,0.2755,0.2236,0.2303,0.3014,0.4188,0.5567,0.6184,0.636,0.6486,0.5786]],"mean":0.3903,"tall":0.3924,"tall_ends":[0.3149,0.4836],"peak":1.836,"peak_ends":[0.8014,2.746]},"strong":[{"least":0.0,"leaks":189,"days":70,"share":[0.4355,0.4736,0.4593,0.4198,0.4071,0.3764,0.43,0.4114,0.4002,0.3769,0.2638,0.1819,0.1476,0.1121,0.1338,0.1314,0.1402,0.1912,0.3,0.4071,0.489,0.529,0.5345,0.4526],"ends":[[0.344,0.3883,0.3745,0.3388,0.3205,0.2895,0.3417,0.324,0.3157,0.2933,0.1952,0.121,0.09238,0.0631,0.07381,0.07927,0.0857,0.12,0.22,0.3205,0.4,0.4428,0.45,0.3626],[0.5314,0.569,0.551,0.5074,0.4931,0.4655,0.521,0.5033,0.489,0.465,0.3367,0.2529,0.2088,0.1686,0.1979,0.1905,0.2024,0.2676,0.3822,0.4955,0.5819,0.6195,0.625,0.5514]],"mean":0.3419,"tall":0.4986,"tall_ends":[0.4136,0.597],"peak":1.665,"peak_ends":[0.6497,2.54]},{"least":0.1,"leaks":153,"days":70,"share":[0.3162,0.3638,0.3621,0.3333,0.2869,0.2567,0.3071,0.3088,0.3295,0.3426,0.2498,0.1793,0.1476,0.1121,0.1338,0.129,0.126,0.1767,0.2695,0.3293,0.3469,0.3298,0.3352,0.304],"ends":[[0.2309,0.2802,0.279,0.2512,0.2071,0.1788,0.2233,0.2255,0.2474,0.2586,0.1786,0.1138,0.08952,0.06261,0.07429,0.07664,0.07262,0.1045,0.1914,0.2448,0.254,0.2383,0.2419,0.2076],[0.4033,0.4507,0.4486,0.4162,0.3693,0.3377,0.3919,0.394,0.4143,0.4271,0.3212,0.2507,0.21,0.1679,0.1977,0.1876,0.1819,0.2479,0.346,0.4124,0.4341,0.4186,0.4245,0.3953]],"mean":0.2657,"tall":0.3631,"tall_ends":[0.2648,0.5017],"peak":2.123,"peak_ends":[0.1877,3.799]},{"least":0.3,"leaks":104,"days":70,"share":[0.1548,0.1979,0.195,0.1564,0.1145,0.1231,0.1636,0.1929,0.2469,0.2629,0.201,0.1626,0.135,0.1121,0.1338,0.11,0.0769,0.09048,0.1345,0.1502,0.1445,0.141,0.1262,0.136],"ends":[[0.08571,0.1205,0.1219,0.0919,0.06,0.06167,0.09568,0.1233,0.1724,0.1845,0.1333,0.1007,0.07951,0.06095,0.07119,0.05808,0.04094,0.04308,0.07688,0.08976,0.084,0.07714,0.06568,0.07024],[0.2264,0.2776,0.2722,0.2255,0.1791,0.1862,0.2357,0.2657,0.325,0.3436,0.2712,0.2274,0.1931,0.17,0.1974,0.1667,0.1219,0.1474,0.1979,0.2171,0.2133,0.2068,0.1905,0.2045]],"mean":0.1526,"tall":0.2401,"tall_ends":[0.07159,0.4744],"peak":6.702,"peak_ends":[3.348,11.56]},{"least":1.0,"leaks":55,"days":70,"share":[0.05452,0.0631,0.06167,0.04548,0.02881,0.0431,0.05071,0.06833,0.139,0.174,0.1424,0.104,0.08167,0.07238,0.08952,0.03762,0.01881,0.02929,0.0469,0.04714,0.04952,0.07048,0.06238,0.04452],"ends":[[0.01429,0.02024,0.02213,0.01405,0.005476,0.01048,0.01429,0.02639,0.08023,0.1038,0.08379,0.05214,0.0338,0.0307,0.03952,0.01214,0.004762,0.0007143,0.01571,0.01548,0.01429,0.02762,0.01976,0.003333],[0.1,0.1119,0.1067,0.08333,0.06095,0.08238,0.095,0.1155,0.1986,0.2448,0.2038,0.1583,0.1369,0.121,0.1464,0.07121,0.03643,0.07143,0.085,0.08619,0.09238,0.12,0.1107,0.08738]],"mean":0.06773,"tall":0.4705,"tall_ends":[0.2517,0.7948],"peak":9.887,"peak_ends":[7.779,13.03]}],"morning":{"hours":[8,10],"week":0.1369,"weekend":0.1988},"passes":{"one":{"hours":[10.5],"share":0.3219,"ends":[0.2457,0.395]},"two":{"hours":[10.5,13.5],"share":0.2785,"ends":[0.223,0.3362]},"half_a_day":{"hours":[10.5,22.5],"share":0.4415,"ends":[0.3833,0.5004]}},"truth":{"share":0.3903,"ends":[0.3463,0.4346]},"pairs":{"tall":[0.0,0.0102,0.02041,0.03061,0.04082,0.05102,0.06122,0.07143,0.08163,0.09184,0.102,0.1122,0.1224,0.1327,0.1429,0.1531,0.1633,0.1735,0.1837,0.1939,0.2041,0.2143,0.2245,0.2347,0.2449,0.2551,0.2653,0.2755,0.2857,0.2959,0.3061,0.3163,0.3265,0.3367,0.3469,0.3571,0.3673,0.3776,0.3878,0.398,0.4082,0.4184,0.4286,0.4388,0.449,0.4592,0.4694,0.4796,0.4898,0.5,0.5102,0.5204,0.5306,0.5408,0.551,0.5612,0.5714,0.5816,0.5918,0.602,0.6122,0.6224,0.6327,0.6429,0.6531,0.6633,0.6735,0.6837,0.6939],"mean":[0.3219,0.324,0.3262,0.3284,0.3306,0.3328,0.3351,0.3374,0.3397,0.3421,0.3445,0.3469,0.3494,0.3519,0.3544,0.357,0.3596,0.3623,0.365,0.3677,0.3705,0.3733,0.3761,0.379,0.382,0.385,0.388,0.3911,0.3943,0.3974,0.4007,0.404,0.4073,0.4107,0.4142,0.4177,0.4213,0.425,0.4287,0.4324,0.4363,0.4402,0.4442,0.4482,0.4523,0.4566,0.4608,0.4652,0.4696,0.4742,0.4788,0.4835,0.4883,0.4932,0.4982,0.5033,0.5085,0.5139,0.5193,0.5248,0.5305,0.5363,0.5422,0.5483,0.5545,0.5608,0.5673,0.5739,0.5807]},"sun":{"clock":11.84,"all":0.2383,"share":[{"least":0.0,"share":0.1601},{"least":0.1,"share":0.1601},{"least":0.3,"share":0.146},{"least":1.0,"share":0.09178}]},"sees":{"night":[0.3627,0.2611,0.3395,0.3985,0.2521],"afternoon":[0.6577,0.6577,0.6984,0.406,0.5144]},"air":{"signal":[1.563,1.214,1.243,1.323,1.564,1.51,1.696,0.9714,0.7908,0.7375,0.6358,0.5171,0.4051,0.4457,0.4393,0.385,0.4138,0.4979,0.5315,0.7618,1.606,1.568,1.684,1.496],"wind":[1.391,1.75,1.805,1.634,1.598,1.547,1.44,1.173,1.406,1.773,1.78,1.75,2.191,2.375,2.35,2.249,2.284,2.006,1.824,1.119,1.29,1.519,1.545,1.401]},"rates":[{"first":0,"middle":0.1775,"leaks":74,"unknown":29},{"first":6,"middle":0.9951,"leaks":82,"unknown":33},{"first":12,"middle":0.6562,"leaks":76,"unknown":36},{"first":18,"middle":0.1363,"leaks":75,"unknown":20}]},"landfills":{"looks":1447,"sites":151,"seen":0.7001,"clock":[{"hour":8,"looks":19,"seen":0.8421},{"hour":9,"looks":503,"seen":0.7873},{"hour":10,"looks":467,"seen":0.5546},{"hour":11,"looks":15,"seen":0.2667},{"hour":12,"looks":72,"seen":0.75},{"hour":13,"looks":366,"seen":0.7732},{"hour":14,"looks":5,"seen":0.2}],"early":1004,"late":443,"used":705,"used_sites":104,"tall":0.1339,"tall_ends":[0.07427,0.1931],"winter":0.1316,"winter_ends":[0.05922,0.1896],"peak_day":354.6,"afternoon":-0.2612,"afternoon_ends":[-0.3532,-0.1675],"wind":0.0876,"wind_ends":[0.00169,0.1784],"months":{"mean":[-0.02622,0.1075,0.06481,-0.1261,-0.018,-0.16,-0.07068,-0.06345,-0.01161,0.05443,0.06107,0.06235],"error":[0.0941,0.07546,0.07696,0.06819,0.07058,0.04646,0.0685,0.06503,0.0584,0.05229,0.04903,0.04194],"looks":[40,51,46,45,38,64,52,40,60,71,94,104]},"curve":{"year":[0.0,0.02,0.04,0.06,0.08,0.1,0.12,0.14,0.16,0.18,0.2,0.22,0.24,0.26,0.28,0.3,0.32,0.34,0.36,0.38,0.4,0.42,0.44,0.46,0.48,0.5,0.52,0.54,0.56,0.58,0.6,0.62,0.64,0.66,0.68,0.7,0.72,0.74,0.76,0.78,0.8,0.82,0.84,0.86,0.88,0.9,0.92,0.94,0.96,0.98,1.0],"mean":[0.1316,0.1275,0.1214,0.1133,0.1035,0.09207,0.07917,0.06502,0.04984,0.03387,0.01737,0.0006009,-0.01618,-0.03271,-0.04872,-0.06396,-0.0782,-0.0912,-0.1028,-0.1127,-0.1209,-0.1271,-0.1314,-0.1336,-0.1336,-0.1316,-0.1275,-0.1214,-0.1133,-0.1035,-0.09207,-0.07917,-0.06502,-0.04984,-0.03387,-0.01737,-0.0006009,0.01618,0.03271,0.04872,0.06396,0.0782,0.0912,0.1028,0.1127,0.1209,0.1271,0.1314,0.1336,0.1336,0.1316],"ends":[[0.05922,0.05268,0.04511,0.03806,0.02828,0.01819,0.004016,-0.007679,-0.02016,-0.03345,-0.04748,-0.06009,-0.07411,-0.08776,-0.1018,-0.117,-0.131,-0.143,-0.154,-0.1644,-0.1742,-0.1811,-0.1863,-0.1891,-0.19,-0.1896,-0.1868,-0.181,-0.1733,-0.1639,-0.1526,-0.139,-0.1221,-0.1067,-0.09111,-0.07442,-0.05744,-0.03986,-0.0246,-0.01001,0.006125,0.02008,0.02997,0.03845,0.04914,0.05586,0.06008,0.06352,0.06314,0.06144,0.05922],[0.1896,0.1868,0.181,0.1733,0.1639,0.1526,0.139,0.1221,0.1067,0.09111,0.07442,0.05744,0.03986,0.0246,0.01001,-0.006125,-0.02008,-0.02997,-0.03845,-0.04914,-0.05586,-0.06008,-0.06352,-0.06314,-0.06144,-0.05922,-0.05268,-0.04511,-0.03806,-0.02828,-0.01819,-0.004016,0.007679,0.02016,0.03345,0.04748,0.06009,0.07411,0.08776,0.1018,0.117,0.131,0.143,0.154,0.1644,0.1742,0.1811,0.1863,0.1891,0.19,0.1896]]},"left":0.4618}}`);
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

// ---- tutorial 27.1: leaks by the hour of the day and by the season
const D = DATA, S = D.site, HOURS = range(0, 23, 1).map((h) => h + 0.5), clockTicks = [0, 6, 12, 18].map((h) => [h, `${h}:00`]), at_ = (h) => `${h}:00`, hourly = (v) => [...v], waveAt = (w, h) => w.mean * (1 + w.tall * Math.cos((2 * Math.PI * (h - w.peak)) / 24));
const someShares = (...v) => v.map((q) => [q, pc(q, 0)]);

// one look a day at an hour that you choose
function clock(box, alt) {
  const A = S.all, fine = range(0, 24, 0.5); let h = 10; const tools = make("div", box, "tools"), s = slider(tools, "The satellite passes at", 0, 23, 1, h, at_);
  const p = plot(box, alt, (W) => { const H = 260, f = frame(W, H, [0, 24], [0, 0.66], { yticks: [], left: 44, xticks: clockTicks, x: "hour of the day at the site", y: "share of the minutes with a leak" }); return [H, f.s + rules(f, W, someShares(0, 0.2, 0.4, 0.6)) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(A.mean)}" y2="${f.Y(A.mean)}" stroke="var(--ink)" stroke-dasharray="5 4"/>` + fill(area(HOURS.map(f.X), A.ends[0].map(f.Y), A.ends[1].map(f.Y)), "f4", 0.16) + line(path(HOURS.map(f.X), A.share.map(f.Y)), "f4", 2.4) + line(path(fine.map(f.X), fine.map((t) => f.Y(waveAt(A, t)))), "f1", 2) + upright(f, H, f.X(h + 0.5), "muted") + dot(f.X(h + 0.5), f.Y(A.share[h]), "f4", 6)]; });
  key(box, [["f4", `the record, ${A.days} days, and its range`], ["f1", "one wave a day"], ["ink", "the mean of all hours"]]); const out = quiet(box), go = () => { h = s.value; s.put(); p.redraw(); say(out, `A perfect satellite that comes at ${at_(h)} every day sees a leak on `, [pc(A.share[h], 0)], ` of its passes (${pc(A.ends[0][h], 0)} to ${pc(A.ends[1][h], 0)}). The site leaks `, [pc(A.mean, 0)], ` of the time.`); }; s.input.addEventListener("input", go); go();
}

// the same leak at every hour, as the sensors read it
function air(box, alt) {
  const A = S.air; curves(box, alt, { x: HOURS, first: 15, ticks: clockTicks, xlab: "hour of the day at the site", ylab: "times the mean of the day", y: [0, 2], rows: [0, 0.5, 1, 1.5, 2].map((v) => [v, v ? short(v) : "0"]), lines: () => [{ y: A.signal, colour: "f4" }, { y: A.wind.map((v) => v / (A.wind.reduce((a, b) => a + b) / 24)), colour: "f3", dash: true }], keys: [["f4", "what the sensors would read, for a leak that never changes"], ["f3", "the wind"]], tell: (i) => [`From ${at_(i)} to ${at_(i + 1)} a steady leak reads `, [`${num(A.signal[i], 1)} times`], ` its mean. The wind blows at ${num(A.wind[i], 1)} m/s.`] });
}

// only leaks above a limit
function strong(box, alt) {
  const T = S.strong; views(box, T.map((t) => (t.least ? `from ${short(t.least)} kg/h` : "all rates")), 3, T.map((t) => (host) => curves(host, alt, { x: HOURS, first: 9, ticks: clockTicks, xlab: "hour of the day at the site", ylab: "share of the minutes with such a leak", y: [0, 0.62], rows: someShares(0, 0.2, 0.4, 0.6), lines: () => [{ y: t.share, lo: t.ends[0], hi: t.ends[1], colour: "f4" }, { y: HOURS.map((h) => waveAt(t, h)), colour: "f1", width: 1.8 }], keys: [["f4", `${t.leaks} leaks, and the range`], ["f1", "one wave a day"]], tell: (i) => [`From ${at_(i)} to ${at_(i + 1)}: on `, [pc(t.share[i], 0)], ` of the time (${pc(t.ends[0][i], 0)} to ${pc(t.ends[1][i], 0)}). The mean of the day is ${pc(t.mean, 0)}, and the wave is ${pc(t.tall, 0)} of it high (${pc(t.tall_ends[0], 0)} to ${pc(t.tall_ends[1], 0)}).`] })));
}

// one pass a day can't tell a tall wave from a busy site
function pairs(box, alt) {
  const P = S.pairs, one = S.passes.one, low = P.mean.map((m) => (m * one.ends[0]) / one.share), high = P.mean.map((m) => (m * one.ends[1]) / one.share);
  curves(box, alt, { x: P.tall, first: 0, ticks: someShares(0, 0.2, 0.4, 0.6), xlab: "height of the daily wave, of the mean", ylab: "share of the time with a leak", y: [0, 0.8], rows: someShares(0, 0.25, 0.5, 0.75), lines: () => [{ y: P.mean, lo: low, hi: high, colour: "f4" }], more: (f) => dot(f.X(S.all.tall), f.Y(S.all.mean), "f1", 6), keys: [["f4", "all pairs that fit one pass a day at 10:30"], ["f1", "the truth", "dot"]], tell: (i) => [`If the wave is ${pc(P.tall[i], 0)} high, the same passes mean that the site leaks `, [pc(P.mean[i], 0)], " of the time."] });
}

// landfills by the month
function season(box, alt) {
  const L = D.landfills, M = L.months, X = range(0, 11, 1).map((m) => (m + 0.5) / 12), times = (v) => Math.exp(v), C = L.curve;
  curves(box, alt, { x: C.year, first: 0, ticks: [[0.04, "Jan"], [0.29, "Apr"], [0.54, "Jul"], [0.79, "Oct"]], xlab: "month (south of the equator, half a year later)", ylab: "rate over the landfill's own mean", y: [0.7, 1.35], rows: [0.8, 1, 1.2].map((v) => [v, short(v)]), lines: () => [{ y: C.mean.map(times), lo: C.ends[0].map(times), hi: C.ends[1].map(times), colour: "f1" }], more: (f) => M.mean.map((v, k) => `<line x1="${f.X(X[k])}" x2="${f.X(X[k])}" y1="${f.Y(times(v - 1.645 * M.error[k]))}" y2="${f.Y(times(v + 1.645 * M.error[k]))}" stroke="var(--f4)" stroke-width="2"/>` + dot(f.X(X[k]), f.Y(times(v)), "f4", 4)).join(""), keys: [["f4", "mean of each month", "dot"], ["f1", "one wave a year, and its range"]], tell: (i) => { const m = clamp(Math.floor(C.year[i] * 12), 0, 11); return [`${MONTHS[m]} (${M.looks[m]} plumes): `, [`${num(times(M.mean[m]), 2)} times`], ` a landfill's own mean. The wave says ${num(times(C.mean[i]), 2)} (${num(times(C.ends[0][i]), 2)} to ${num(times(C.ends[1][i]), 2)}).`]; } });
}

const FIGURES = { clock, air, strong, pairs, season };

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
