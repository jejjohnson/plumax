// The figures of 'ftm_two_boxes.md': written by geobench's reports/ftm-planet-boxes/draw.py.
const DATA = JSON.parse(`{"tau":9.1,"oh_share":0.89,"clock":{"years":[1995,1996,1997,1998,1999,2000,2001,2002,2003,2004,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020],"seen":[[3.6119,3.8468,4.0821,4.2846,4.4811,4.6957,4.9103,5.1231,5.3673,5.5889,5.8121,6.0522,6.3342,6.6316,6.9105,7.2161,7.4849,7.7723,8.1017,8.4412,8.7718,9.1109,9.456,9.7795,10.145,10.453],[3.3121,3.5591,3.7853,4.0139,4.2568,4.4555,4.6607,4.8711,5.0868,5.3187,5.5366,5.7689,6.0359,6.3133,6.5967,6.8696,7.1556,7.443,7.7419,8.0776,8.4176,8.7323,9.0759,9.4341,9.7761,10.108]],"fit":[[3.6126,3.8385,4.0653,4.2806,4.4868,4.6927,4.9035,5.1228,5.3495,5.5763,5.807,6.0575,6.3346,6.6246,6.9136,7.1993,7.4826,7.7789,8.1032,8.4422,8.7785,9.1171,9.4608,9.8048,10.143,10.465],[3.309,3.5612,3.8,4.028,4.2453,4.4558,4.6654,4.8785,5.098,5.322,5.5484,5.7837,6.0372,6.3098,6.592,6.8768,7.1612,7.4485,7.7508,8.0721,8.4028,8.7367,9.0755,9.4172,9.7585,10.093]],"mixing":{"mid":1.2868,"low":1.2043,"high":1.3732},"known":{"mid":1.2869,"low":1.249,"high":1.3258},"gap":0.31006},"puff":{"years":[0.0,0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.25,3.5,3.75,4.0,4.25,4.5,4.75,5.0,5.25,5.5,5.75,6.0,6.25,6.5,6.75,7.0,7.25,7.5,7.75,8.0,8.25,8.5,8.75,9.0,9.25,9.5,9.75,10.0,10.25,10.5,10.75,11.0,11.25,11.5,11.75,12.0,12.25,12.5,12.75,13.0,13.25,13.5,13.75,14.0,14.25,14.5,14.75,15.0,15.25,15.5,15.75,16.0,16.25,16.5,16.75,17.0,17.25,17.5,17.75,18.0,18.25,18.5,18.75,19.0,19.25,19.5,19.75,20.0,20.25,20.5,20.75,21.0,21.25,21.5,21.75,22.0,22.25,22.5,22.75,23.0,23.25,23.5,23.75,24.0,24.25,24.5,24.75,25.0,25.25,25.5,25.75,26.0,26.25,26.5,26.75,27.0,27.25,27.5,27.75,28.0,28.25,28.5,28.75,29.0,29.25,29.5,29.75,30.0],"north":[1.0,0.81628,0.69084,0.60396,0.54264,0.49828,0.46521,0.4397,0.41927,0.4023,0.38769,0.37474,0.36297,0.35208,0.34183,0.33211,0.3228,0.31385,0.30522,0.29686,0.28876,0.28089,0.27326,0.26583,0.25862,0.2516,0.24478,0.23814,0.23169,0.22541,0.2193,0.21336,0.20757,0.20195,0.19648,0.19115,0.18597,0.18093,0.17603,0.17126,0.16662,0.1621,0.15771,0.15344,0.14928,0.14523,0.1413,0.13747,0.13374,0.13012,0.12659,0.12316,0.11983,0.11658,0.11342,0.11035,0.10736,0.10445,0.10162,0.098862,0.096183,0.093577,0.091041,0.088574,0.086174,0.083839,0.081567,0.079356,0.077206,0.075114,0.073078,0.071098,0.069171,0.067297,0.065473,0.063699,0.061973,0.060293,0.05866,0.05707,0.055523,0.054019,0.052555,0.051131,0.049745,0.048397,0.047086,0.04581,0.044568,0.043361,0.042186,0.041042,0.03993,0.038848,0.037796,0.036771,0.035775,0.034805,0.033862,0.032945,0.032052,0.031183,0.030338,0.029516,0.028716,0.027938,0.027181,0.026444,0.025728,0.025031,0.024352,0.023692,0.02305,0.022426,0.021818,0.021227,0.020652,0.020092,0.019548,0.019018,0.018502],"south":[6.8358e-17,0.15663,0.2557,0.31692,0.35329,0.37338,0.38282,0.38535,0.38342,0.37865,0.37209,0.36445,0.35619,0.3476,0.33888,0.33016,0.32152,0.31301,0.30466,0.29649,0.28851,0.28073,0.27315,0.26576,0.25857,0.25157,0.24476,0.23813,0.23168,0.2254,0.2193,0.21335,0.20757,0.20195,0.19648,0.19115,0.18597,0.18093,0.17603,0.17126,0.16662,0.1621,0.15771,0.15344,0.14928,0.14523,0.1413,0.13747,0.13374,0.13012,0.12659,0.12316,0.11983,0.11658,0.11342,0.11035,0.10736,0.10445,0.10162,0.098862,0.096183,0.093577,0.091041,0.088574,0.086174,0.083839,0.081567,0.079356,0.077206,0.075114,0.073078,0.071098,0.069171,0.067297,0.065473,0.063699,0.061973,0.060293,0.05866,0.05707,0.055523,0.054019,0.052555,0.051131,0.049745,0.048397,0.047086,0.04581,0.044568,0.043361,0.042186,0.041042,0.03993,0.038848,0.037796,0.036771,0.035775,0.034805,0.033862,0.032945,0.032052,0.031183,0.030338,0.029516,0.028716,0.027938,0.027181,0.026444,0.025728,0.025031,0.024352,0.023692,0.02305,0.022426,0.021818,0.021227,0.020652,0.020092,0.019548,0.019018,0.018502],"times":[0.6009,9.1]},"methane":{"years":[2000,2001,2002,2003,2004,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025],"seen":[[1829.4,1829.3,1829.1,1840.2,1836.0,1836.0,1833.4,1842.6,1848.5,1855.2,1859.3,1862.4,1868.7,1875.2,1885.9,1896.2,1905.9,1912.1,1917.2,1928.5,1944.2,1960.0,1973.5,1984.0,1993.0,1996.5],[1731.8,1729.9,1731.7,1732.4,1732.7,1730.4,1731.1,1737.3,1744.8,1748.4,1754.1,1761.5,1765.1,1770.7,1779.1,1789.4,1795.5,1803.7,1815.0,1821.5,1830.2,1845.6,1864.2,1874.6,1881.8,1888.5]],"cases":{"1.0":{"north":[380.52,382.12,391.32,394.77,385.96,385.97,392.63,401.06,400.38,400.23,397.81,396.99,400.81,407.21,413.69,415.43,414.91,411.49,412.51,424.17,436.09,438.71,433.47,429.98,426.98,423.27],"south":[153.51,155.54,157.71,151.23,147.33,147.68,155.91,161.27,159.74,157.64,161.75,164.04,162.66,165.43,168.59,167.0,164.59,170.28,174.04,171.01,173.53,181.88,183.9,178.38,175.84,176.56],"range":[{"mid":[379.47,384.76,393.04,395.25,388.91,387.16,394.2,400.86,401.19,401.74,399.95,399.19,403.44,408.67,415.46,417.07,415.49,412.93,414.13,426.83,437.69,438.54,434.92,431.45,428.81,423.92],"low":[354.25,354.52,364.35,368.04,357.04,359.04,364.62,372.43,374.39,373.43,370.8,368.52,374.2,380.49,383.73,389.63,386.57,382.97,383.79,393.89,407.53,408.61,404.08,399.97,399.13,392.57],"high":[416.8,416.22,427.84,428.44,418.13,419.96,428.02,435.37,436.06,432.82,435.18,432.38,434.07,442.87,447.07,451.67,447.86,449.34,449.81,460.53,469.12,475.37,468.3,467.19,461.54,458.65]},{"mid":[153.93,157.53,159.3,151.59,147.94,147.91,157.5,163.14,161.74,158.6,161.94,164.47,164.23,165.78,170.3,167.5,164.24,170.87,175.18,171.69,174.39,183.58,185.13,179.47,176.34,177.26],"low":[125.15,128.8,134.86,125.81,124.02,121.49,130.71,134.59,134.57,133.82,133.7,137.68,139.37,139.94,139.41,142.52,137.79,143.63,147.65,145.19,146.74,156.3,157.28,150.4,148.73,146.26],"high":[189.66,189.29,192.11,187.82,180.74,183.25,195.0,196.2,194.58,191.49,198.05,197.65,196.75,202.63,205.14,200.21,202.94,206.81,211.49,209.09,207.25,219.26,220.03,218.93,212.57,216.02]}],"share":{"mid":0.71005,"low":0.68817,"high":0.73374},"early":[{"mid":388.71,"low":361.85,"high":421.51},{"mid":154.28,"low":128.84,"high":186.28}],"late":[{"mid":434.38,"low":404.04,"high":468.34},{"mid":180.18,"low":152.12,"high":213.45}],"change":[{"mid":45.605,"low":41.004,"high":49.282},{"mid":26.255,"low":22.183,"high":30.11}],"difference":{"mid":234.83,"low":218.65,"high":252.95}},"1.26":{"north":[408.83,410.43,419.64,423.18,414.39,414.38,421.03,429.55,428.98,428.92,426.58,425.81,429.72,436.23,442.86,444.76,444.38,441.08,442.19,454.01,466.16,469.02,464.0,460.67,457.8,454.14],"south":[126.73,128.77,130.93,124.43,120.53,120.89,129.11,134.4,132.76,130.58,134.61,136.8,135.34,138.03,141.07,139.33,136.8,142.37,145.97,142.82,145.19,153.33,155.09,149.38,146.72,147.38],"range":[{"mid":[407.84,409.88,418.63,421.19,412.54,412.78,420.07,428.16,426.5,426.19,425.78,424.4,429.51,434.19,441.65,444.41,441.3,441.33,441.28,451.37,465.72,467.69,463.09,461.02,456.25,452.8],"low":[376.79,380.36,390.51,394.5,381.99,382.89,394.22,400.98,400.41,398.62,397.58,394.68,400.53,406.25,411.35,414.82,411.65,409.99,411.95,422.48,435.71,437.43,433.58,429.32,424.96,420.62],"high":[449.18,445.44,458.35,461.79,451.32,454.85,457.41,464.71,466.92,468.47,467.86,464.27,465.96,472.76,479.28,483.47,485.82,479.46,481.31,491.3,506.07,509.76,500.78,502.44,496.41,497.65]},{"mid":[124.91,127.34,129.71,122.88,119.16,119.77,126.84,133.04,131.46,128.93,133.43,135.61,133.63,136.44,140.2,137.5,135.32,140.89,144.88,142.02,144.86,151.82,154.46,147.32,145.47,146.77],"low":[100.74,104.44,105.73,102.22,95.168,95.829,107.03,109.92,107.06,105.74,112.29,113.71,110.84,112.84,113.2,113.73,112.03,114.81,120.95,117.24,117.29,128.19,129.32,123.64,119.21,119.37],"high":[155.94,157.45,161.46,150.77,152.2,149.57,157.99,166.18,161.37,157.34,164.27,163.43,165.4,167.29,171.77,170.04,165.29,169.68,176.49,169.79,176.15,182.88,185.71,178.51,173.92,178.25]}],"share":{"mid":0.76237,"low":0.74026,"high":0.78533},"early":[{"mid":414.97,"low":387.91,"high":453.31},{"mid":124.43,"low":104.32,"high":153.29}],"late":[{"mid":462.1,"low":433.75,"high":501.45},{"mid":148.83,"low":125.28,"high":179.78}],"change":[{"mid":47.469,"low":43.069,"high":52.256},{"mid":23.981,"low":20.114,"high":28.859}],"difference":{"mid":290.2,"low":273.71,"high":309.97}}}},"parity":{"grid":[0.5,0.51,0.52,0.53,0.54,0.55,0.56,0.57,0.58,0.59,0.6,0.61,0.62,0.63,0.64,0.65,0.66,0.67,0.68,0.69,0.7,0.71,0.72,0.73,0.74,0.75,0.76,0.77,0.78,0.79,0.8,0.81,0.82,0.83,0.84,0.85,0.86,0.87,0.88,0.89,0.9,0.91,0.92,0.93,0.94,0.95,0.96,0.97,0.98,0.99,1.0,1.01,1.02,1.03,1.04,1.05,1.06,1.07,1.08,1.09,1.1,1.11,1.12,1.13,1.14,1.15,1.16,1.17,1.18,1.19,1.2,1.21,1.22,1.23,1.24,1.25,1.26,1.27,1.28,1.29,1.3,1.31,1.32,1.33,1.34,1.35,1.36,1.37,1.38,1.39,1.4,1.41,1.42,1.43,1.44,1.45,1.46,1.47,1.48,1.49,1.5,1.51,1.52,1.53,1.54,1.55,1.56,1.57,1.58,1.59,1.6,1.61,1.62,1.63,1.64,1.65,1.66,1.67,1.68,1.69,1.7],"chance":[3.389e-07,6.9388e-07,1.378e-06,2.6564e-06,4.9753e-06,9.0602e-06,1.6054e-05,2.7702e-05,4.658e-05,7.6382e-05,0.00012223,0.000191,0.00029167,0.0004355,0.00063625,0.00091004,0.0012751,0.0017513,0.0023589,0.003118,0.0040464,0.0051584,0.0064631,0.0079628,0.0096514,0.011514,0.013526,0.015654,0.017856,0.020082,0.022279,0.024392,0.026364,0.028145,0.029688,0.030955,0.03192,0.032565,0.032888,0.032894,0.032602,0.032036,0.031232,0.030226,0.02906,0.027772,0.026402,0.024985,0.023551,0.022125,0.02073,0.019379,0.018086,0.016856,0.015695,0.014604,0.013583,0.012631,0.011745,0.010922,0.010159,0.0094509,0.0087953,0.0081881,0.0076256,0.0071046,0.0066217,0.0061741,0.005759,0.0053738,0.0050162,0.004684,0.0043753,0.0040881,0.0038209,0.0035721,0.0033404,0.0031244,0.002923,0.0027351,0.0025597,0.002396,0.002243,0.0021001,0.0019665,0.0018416,0.0017247,0.0016154,0.0015131,0.0014173,0.0013277,0.0012437,0.0011651,0.0010915,0.0010225,0.00095783,0.00089726,0.0008405,0.00078731,0.00073746,0.00069073,0.00064694,0.00060589,0.00056741,0.00053135,0.00049755,0.00046586,0.00043616,0.00040833,0.00038224,0.00035779,0.00033488,0.00031341,0.0002933,0.00027445,0.00025679,0.00024024,0.00022474,0.00021022,0.00019663,0.00018389],"ratio":{"mid":0.92145,"low":0.7497,"high":1.2543},"years":[1998,1999,2000,2001,2002,2003,2004,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014],"seen":[3.1581,1.4807,1.0292,0.85485,1.1436,1.6725,1.9808,1.5646,2.0445,2.4569,2.4748,1.9922,0.62699,1.1961,0.84893,-0.54016,1.4513],"fit":[3.654,2.2975,2.0154,1.9575,1.9464,1.9451,1.9459,1.947,1.9483,1.9495,1.9508,1.952,1.9533,1.9545,1.9557,1.9569,1.9582],"models":[2.7342,1.3308,1.0466,0.99233,0.98511,0.98747,0.9917,0.99621,1.0007,1.0051,1.0094,1.0136,1.0176,1.0216,1.0255,1.0293,1.0329],"nats":2.2872,"leftover":[0.92492,3.7503],"lifetime":5.3915,"level":[[71.979,59.957,50.127,41.656,34.789,29.107,24.348,20.187,16.994,14.221,11.941,9.9824,8.4172,7.0201,5.858,4.8354,4.0656],[69.741,59.076,49.613,41.301,34.394,28.624,23.871,19.874,16.65,13.876,11.65,9.7855,8.3646,6.9366,5.8085,4.8616,4.007]]}}`);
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

// ---- what the figures of chapter 31 share: years, Tg, ppb, and a likely range in words
const D = DATA, yearsAt = (...v) => v.map((y) => [y, String(y)]), every = (a, b, s, f = (v) => num(v, 0)) => range(a, b, s).map((v) => [v, f(v)]);
const tg = (v) => `${num(v, 0)} Tg`, ppb = (v, d = 0) => `${num(v, d)} ppb`, more = (v, d = 0) => `${v < 0 ? "−" : "+"}${num(Math.abs(v), d)}`, permil = (v, d = 2) => `${num(v, d)} ‰`;
const dotsOf = (f, xs, ys, c, r = 2.6) => xs.map((x, k) => (ys[k] == null ? "" : dot(f.X(x), f.Y(ys[k]), c, r))).join("");
const spread = (r, d = 0) => `${num(r.low, d)} to ${num(r.high, d)}`;
// a level that runs to its rest: what is left of the gap after so many years
const toward = (from, rest, time, t) => rest + (from - rest) * Math.exp(-t / time);
// a figure that is redrawn by its sliders
const moved = (sliders, go) => { sliders.forEach((s) => s.input.addEventListener("input", () => { s.put(); go(); })); go(); };

// ---- tutorial 31.2: two boxes
const C = D.clock, P = D.puff, M = D.methane, Q = D.parity, N = ["north", "south"], years20 = yearsAt(2000, 2005, 2010, 2015, 2020, 2025);

// the record of both halves
function halves(box, alt) {
  const [n, s] = M.seen; views(box, ["both halves", "the gap"], 0, [(h) => curves(h, alt, { x: M.years, first: 20, ticks: years20, xlab: "year", ylab: "methane, ppb", y: [1690, 2030], rows: every(1700, 2000, 100), lines: () => [{ y: n, colour: "f1", dots: true }, { y: s, colour: "f4", dots: true }], keys: [["f1", "north"], ["f4", "south"]], tell: (i) => [`${M.years[i]}: `, [ppb(n[i])], ` in the north, `, [ppb(s[i])], ` in the south. The gap is ${ppb(n[i] - s[i])}.`] }),
    (h) => curves(h, "The methane of the north less that of the south, from 2000 to 2025. It grows from 98 ppb to about 110", { x: M.years, first: 20, ticks: years20, xlab: "year", ylab: "north minus south, ppb", y: [0, 130], rows: every(0, 120, 40), lines: () => [{ y: n.map((v, i) => v - s[i]), colour: "ink", dots: true }], tell: (i) => [`${M.years[i]}: the north has `, [ppb(n[i] - s[i])], ` more, ${pc((n[i] - s[i]) / s[i], 1)} of the south.`] })]);
}

// sulphur hexafluoride tells the time
function clock(box, alt) {
  const [n, s] = C.seen; curves(box, alt, { x: C.years, first: 15, ticks: yearsAt(1995, 2000, 2005, 2010, 2015, 2020), xlab: "year", ylab: "sulphur hexafluoride, parts per trillion", y: [3, 11], rows: every(4, 10, 2), lines: () => [{ y: C.fit[0], colour: "f1" }, { y: C.fit[1], colour: "f4" }], more: (f) => dotsOf(f, C.years, n, "f1") + dotsOf(f, C.years, s, "f4"), keys: [["f1", "north: dots measured, line the two boxes"], ["f4", "south"]], tell: (i) => { const back = C.years[i] - between(C.fit[0], C.years, s[i]); return [`${C.years[i]}: ${num(n[i], 2)} in the north and ${num(s[i], 2)} in the south.`, ...(s[i] < C.fit[0][0] ? [] : [" The south is where the north was ", [`${num(back, 1)} years`], " before."])]; } });
}

// a puff, shared and then cleaned away
function puff(box, alt) {
  curves(box, alt, { x: P.years, first: 8, ticks: every(0, 30, 5), xlab: "years after the puff", ylab: "share of the puff", y: [0, 1.03], rows: shareRows, lines: () => [{ y: P.north, colour: "f1" }, { y: P.south, colour: "f4" }], keys: [["f1", "still in the north"], ["f4", "in the south"]], tell: (i) => [`After ${num(P.years[i], 2)} years `, [pc(P.north[i], 0)], ` of the puff is in the north and `, [pc(P.south[i], 0)], ` in the south. ${pc(1 - P.north[i] - P.south[i], 0)} is cleaned away.`] });
}

// the taps, for two beliefs about OH
function taps(box, alt) {
  const both = [["1.0", "OH the same in both halves"], ["1.26", "26 % more OH in the north"]];
  views(box, both.map((b) => b[1]), 0, both.map(([r, w]) => (h) => { const c = M.cases[r], of = (k) => ({ lo: c.range[k].low, hi: c.range[k].high }); curves(h, `${alt} This view: ${w}`, { x: M.years, first: 20, ticks: years20, xlab: "year", ylab: "Tg of methane a year", y: [0, 560], rows: every(0, 500, 100), lines: () => [{ y: c.north, ...of(0), colour: "f1" }, { y: c.south, ...of(1), colour: "f4" }], keys: [["f1", "the tap of the north, and 9 in 10 that fit"], ["f4", "the tap of the south"]], tell: (i) => [`${M.years[i]}: `, [tg(c.north[i])], ` in the north, `, [tg(c.south[i])], " in the south."] });
    say(quiet(h), "The north has ", [pc(c.share.mid, 0)], ` of the taps (${num(100 * c.share.low, 0)} to ${num(100 * c.share.high, 0)}). From 2000–06 to 2020–24 it grew by `, [tg(c.change[0].mid)], ` (${spread(c.change[0])}), and the south by `, [tg(c.change[1].mid)], ` (${spread(c.change[1])}).`); }));
}

// two sliders that undo one another
function guess(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), E = 575, TGP = 2.75, goal = M.seen[0].reduce((s, v, i) => s + v - M.seen[1][i], 0) / M.years.length, X = range(0.7, 1.5, 0.02); let go;
  const S = slider(tools, "share of the taps in the north", 0.5, 0.95, 0.01, 0.71, (v) => pc(v, 0)), R = slider(tools, "OH, north over south", 0.7, 1.5, 0.02, 1, (v) => num(v, 2));
  const gap = (share, r) => { const k = 1 / D.tau, rest = k * (1 - D.oh_share), low = (2 * k * D.oh_share) / (1 + r), s = low + rest, n = low * r + rest, m = 1 / C.mixing.mid, a = (2 * E * share) / TGP, b = (2 * E * (1 - share)) / TGP, d = (n + m) * (s + m) - m * m; return (a * (s + m) + b * m - b * (n + m) - a * m) / d; };
  const need = X.map((r) => { let lo = 0.3, hi = 1; for (let k = 0; k < 30; k++) { const q = (lo + hi) / 2; gap(q, r) < goal ? (lo = q) : (hi = q); } return lo; });
  const p = plot(host, alt, (W) => { const H = 260, f = frame(W, H, [0.68, 1.52], [0.5, 0.95], { yticks: [], left: 44, xticks: every(0.7, 1.5, 0.2, (v) => num(v, 1)), x: "OH in the north over OH in the south", y: "share of the taps in the north" }); return [H, f.s + rules(f, W, [0.5, 0.6, 0.7, 0.8, 0.9].map((v) => [v, pc(v, 0)])) + line(path(X.map(f.X), need.map(f.Y)), "f4", 2.4) + dot(f.X(R.value), f.Y(S.value), "f1", 6)]; });
  key(host, [["f4", `every planet with the measured gap of ${ppb(goal)}`], ["f1", "your planet", "dot"]]); const out = quiet(host);
  go = () => { p.redraw(); const g = gap(S.value, R.value); say(out, "Your planet has a gap of ", [ppb(g)], `. Measured: ${ppb(goal)}. ${Math.abs(g - goal) < 6 ? "It fits, and so does every other point of the line." : g > goal ? "Too much: move a source south, or clean the north better." : "Too little: move a source north, or clean it less."}`); };
  moved([S, R], go);
}

// methyl chloroform, and the ratio of OH that it allows
function parity(box, alt) {
  const top = Math.max(...Q.chance);
  views(box, ["the ratio", "the gas behind it"], 0, [(h) => { curves(h, alt, { x: Q.grid, first: nearest(Q.grid, Q.ratio.mid), ticks: every(0.6, 1.6, 0.2, (v) => num(v, 1)), xlab: "OH in the north over OH in the south", ylab: "how well it fits, best is 100 %", y: [0, 1.08], rows: shareRows, lines: () => [{ y: Q.chance.map((v) => v / top), lo: Q.chance.map(() => 0), hi: Q.chance.map((v) => v / top), colour: "f1" }], more: (f) => `<line x1="${f.X(1.26)}" x2="${f.X(1.26)}" y1="${f.Y(0)}" y2="${f.Y(1)}" stroke="var(--f4)" stroke-width="2"/>`, keys: [["f1", "from methyl chloroform, 1998 to 2014"], ["f4", "what chemistry models say"]], tell: (i) => [`A ratio of ${num(Q.grid[i], 2)} fits `, [pc(Q.chance[i] / top, 0)], ` as well as the best one. Nine in ten: ${spread(Q.ratio, 2)}.`] }); },
    (h) => curves(h, "The gap of methyl chloroform between north and south from 1998 to 2014, in percent: measured, in the best fit, and with the ratio of the models. All fall from about three percent, and the measured one stays near one to two percent", { x: Q.years, first: 8, ticks: yearsAt(1998, 2002, 2006, 2010, 2014), xlab: "year", ylab: "methyl chloroform, north over south, %", y: [0, 4.2], rows: every(0, 4, 1, (v) => (v ? `+${v}` : "0")), lines: () => [{ y: Q.fit, colour: "f1" }, { y: Q.models, colour: "f4" }], more: (f) => dotsOf(f, Q.years, Q.seen, "ink", 3.5), keys: [["ink", "measured", "dot"], ["f1", "the best fit"], ["f4", "with 26 % more OH in the north"]], tell: (i) => [`${Q.years[i]}: the north has `, [`${num(Q.seen[i], 1)} %`], ` more. The best fit says ${num(Q.fit[i], 1)} %, the models' ratio ${num(Q.models[i], 1)} %.`] })]);
}

const FIGURES = { halves, clock, puff, taps, guess, parity };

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
