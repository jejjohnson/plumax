// The figures of 'ftm_many_sources.md': written by geobench's reports/ftm-gaussian-plume/draw.py.
const DATA = JSON.parse(`{"point":{"far":[0.6,0.6401,0.683,0.7287,0.7774,0.8294,0.8849,0.9441,1.007,1.075,1.147,1.223,1.305,1.392,1.486,1.585,1.691,1.804,1.925,2.054,2.191,2.338,2.494,2.661,2.839,3.029,3.231,3.448,3.678,3.924,4.187,4.467,4.766,5.085,5.425,5.788,6.175,6.588,7.029,7.499,8.001,8.536,9.107,9.717,10.37,11.06,11.8,12.59,13.43,14.33,15.29,16.31,17.4,18.57,19.81,21.14,22.55,24.06,25.67,27.38,29.22,31.17,33.26,35.48,37.86,40.39,43.09,45.97,49.05,52.33,55.83,59.57,63.55,67.8,72.34,77.18,82.34,87.85,93.73,100.0],"B":{"100":[0.3451,0.3433,0.3478,0.3565,0.3683,0.3827,0.3994,0.4181,0.4386,0.461,0.485,0.5104,0.5372,0.565,0.5935,0.6224,0.6512,0.6795,0.7071,0.7335,0.7585,0.7819,0.8038,0.8239,0.8423,0.8592,0.8744,0.8881,0.9005,0.9116,0.9215,0.9304,0.9383,0.9453,0.9516,0.9571,0.9621,0.9664,0.9703,0.9737,0.9767,0.9794,0.9817,0.9838,0.9857,0.9873,0.9887,0.99,0.9911,0.9921,0.993,0.9938,0.9945,0.9951,0.9956,0.9961,0.9965,0.9969,0.9973,0.9975,0.9978,0.998,0.9982,0.9984,0.9986,0.9987,0.9989,0.999,0.9991,0.9992,0.9993,0.9993,0.9994,0.9995,0.9995,0.9996,0.9996,0.9996,0.9997,0.9997],"500":[0.3411,0.3391,0.3432,0.3515,0.3628,0.3767,0.3927,0.4107,0.4305,0.452,0.4751,0.4996,0.5253,0.5521,0.5797,0.6076,0.6356,0.6633,0.6903,0.7163,0.7411,0.7645,0.7864,0.8067,0.8254,0.8426,0.8583,0.8726,0.8856,0.8973,0.9078,0.9173,0.9258,0.9335,0.9403,0.9464,0.9519,0.9569,0.9612,0.9652,0.9687,0.9718,0.9746,0.9771,0.9794,0.9814,0.9832,0.9848,0.9863,0.9876,0.9887,0.9898,0.9907,0.9916,0.9923,0.993,0.9936,0.9942,0.9947,0.9951,0.9956,0.9959,0.9963,0.9966,0.9969,0.9971,0.9973,0.9976,0.9977,0.9979,0.9981,0.9982,0.9984,0.9985,0.9986,0.9987,0.9988,0.9989,0.999,0.999],"1000":[0.3362,0.3339,0.3377,0.3455,0.3563,0.3695,0.3848,0.402,0.4209,0.4414,0.4634,0.4868,0.5114,0.5371,0.5635,0.5904,0.6174,0.6442,0.6706,0.6961,0.7206,0.7439,0.7658,0.7863,0.8054,0.823,0.8392,0.8541,0.8677,0.8801,0.8913,0.9015,0.9108,0.9191,0.9267,0.9335,0.9397,0.9453,0.9503,0.9549,0.959,0.9627,0.966,0.969,0.9717,0.9742,0.9764,0.9785,0.9803,0.982,0.9835,0.9848,0.9861,0.9872,0.9882,0.9892,0.99,0.9908,0.9915,0.9922,0.9928,0.9933,0.9938,0.9943,0.9947,0.9951,0.9955,0.9958,0.9961,0.9964,0.9966,0.9969,0.9971,0.9973,0.9975,0.9977,0.9978,0.998,0.9981,0.9982]},"D":{"100":[0.1704,0.1697,0.1722,0.1767,0.1828,0.1902,0.1988,0.2084,0.2191,0.2309,0.2438,0.2577,0.2728,0.289,0.3065,0.3252,0.3453,0.3667,0.3895,0.4136,0.4391,0.4658,0.4935,0.5221,0.5513,0.5808,0.6102,0.6393,0.6676,0.695,0.7213,0.7462,0.7696,0.7915,0.8118,0.8305,0.8477,0.8634,0.8777,0.8906,0.9023,0.9128,0.9223,0.9308,0.9384,0.9451,0.9512,0.9566,0.9614,0.9657,0.9695,0.9729,0.9759,0.9785,0.9809,0.983,0.9848,0.9865,0.988,0.9893,0.9904,0.9914,0.9923,0.9932,0.9939,0.9945,0.9951,0.9956,0.996,0.9964,0.9968,0.9971,0.9974,0.9977,0.9979,0.9981,0.9983,0.9984,0.9986,0.9987],"500":[0.1618,0.1619,0.1648,0.1696,0.1758,0.1832,0.1917,0.2011,0.2116,0.2231,0.2355,0.2489,0.2634,0.2789,0.2956,0.3133,0.3323,0.3525,0.3739,0.3965,0.4203,0.4453,0.4713,0.4981,0.5255,0.5534,0.5813,0.6091,0.6365,0.6631,0.6888,0.7135,0.7369,0.759,0.7798,0.7991,0.817,0.8336,0.8488,0.8628,0.8756,0.8872,0.8978,0.9074,0.9161,0.924,0.9312,0.9376,0.9434,0.9487,0.9534,0.9577,0.9616,0.9651,0.9682,0.9711,0.9736,0.976,0.9781,0.98,0.9817,0.9832,0.9846,0.9859,0.9871,0.9881,0.9891,0.99,0.9908,0.9915,0.9922,0.9928,0.9933,0.9938,0.9943,0.9947,0.9951,0.9955,0.9958,0.9961],"1000":[0.1543,0.1551,0.1584,0.1633,0.1696,0.1769,0.1853,0.1945,0.2047,0.2157,0.2276,0.2405,0.2542,0.2689,0.2846,0.3013,0.3191,0.3379,0.3578,0.3788,0.4008,0.4239,0.4479,0.4728,0.4983,0.5243,0.5505,0.5768,0.6028,0.6284,0.6534,0.6776,0.7008,0.7229,0.7439,0.7637,0.7823,0.7996,0.8158,0.8308,0.8446,0.8574,0.8692,0.88,0.89,0.8991,0.9074,0.915,0.922,0.9284,0.9342,0.9395,0.9444,0.9489,0.9529,0.9566,0.96,0.9631,0.966,0.9686,0.971,0.9732,0.9752,0.977,0.9787,0.9803,0.9817,0.9831,0.9843,0.9854,0.9864,0.9874,0.9883,0.9891,0.9899,0.9906,0.9912,0.9918,0.9924,0.9929]},"F":{"100":[0.08583,0.08544,0.08662,0.08884,0.09185,0.09552,0.09978,0.1046,0.1099,0.1158,0.1222,0.1292,0.1367,0.1449,0.1536,0.163,0.1731,0.1838,0.1954,0.2078,0.221,0.2351,0.2502,0.2662,0.2834,0.3017,0.3212,0.3419,0.364,0.3873,0.412,0.4378,0.4648,0.4927,0.5213,0.5504,0.5796,0.6087,0.6373,0.6653,0.6922,0.718,0.7425,0.7655,0.7871,0.8072,0.8257,0.8428,0.8584,0.8727,0.8857,0.8974,0.908,0.9176,0.9262,0.934,0.9409,0.9471,0.9527,0.9577,0.9621,0.9661,0.9696,0.9728,0.9756,0.9781,0.9804,0.9824,0.9841,0.9857,0.9872,0.9884,0.9896,0.9906,0.9915,0.9923,0.9931,0.9937,0.9943,0.9948],"500":[0.08314,0.08289,0.08412,0.08633,0.08929,0.09288,0.09702,0.1017,0.1068,0.1125,0.1186,0.1253,0.1325,0.1402,0.1485,0.1573,0.1668,0.1769,0.1877,0.1992,0.2114,0.2244,0.2381,0.2528,0.2683,0.2848,0.3022,0.3207,0.3402,0.3608,0.3824,0.4051,0.4287,0.4533,0.4785,0.5044,0.5306,0.5569,0.5832,0.6092,0.6346,0.6594,0.6833,0.7062,0.728,0.7487,0.7682,0.7864,0.8035,0.8193,0.8341,0.8477,0.8602,0.8718,0.8824,0.8921,0.9011,0.9092,0.9167,0.9236,0.9298,0.9355,0.9407,0.9455,0.9499,0.9539,0.9575,0.9608,0.9639,0.9667,0.9692,0.9716,0.9737,0.9757,0.9775,0.9792,0.9807,0.9821,0.9834,0.9846],"1000":[0.08016,0.08007,0.08136,0.08357,0.08648,0.08997,0.09398,0.09847,0.1034,0.1088,0.1147,0.121,0.1278,0.1351,0.1429,0.1512,0.16,0.1694,0.1794,0.1899,0.2011,0.213,0.2255,0.2387,0.2526,0.2673,0.2828,0.2991,0.3162,0.3342,0.353,0.3727,0.3932,0.4145,0.4365,0.4591,0.4822,0.5057,0.5293,0.553,0.5765,0.5998,0.6226,0.6448,0.6664,0.6871,0.7071,0.7261,0.7442,0.7613,0.7775,0.7927,0.8071,0.8205,0.833,0.8447,0.8557,0.8658,0.8753,0.8841,0.8923,0.8998,0.9069,0.9134,0.9195,0.9251,0.9303,0.9351,0.9396,0.9438,0.9476,0.9512,0.9545,0.9576,0.9605,0.9632,0.9656,0.9679,0.9701,0.9721]},"near":{"B100":3.678,"B500":4.187,"B1000":4.467,"D100":8.001,"D500":9.717,"D1000":11.8,"F100":17.4,"F500":22.55,"F1000":33.26}},"points":{"counts":[1,2,3,4,6,8,12,16,24,32],"rows":{"300":{"wide":23.65,"equal":[7.435,3.218,1.812,1.113,0.4499,0.1848,0.04239,0.01977,0.008208,0.004518],"gauss":[7.435,3.218,2.749,1.75,0.9734,0.5333,0.1241,0.01672,7.113e-05,5.401e-08]},"1000":{"wide":76.28,"equal":[1.618,0.3679,0.09217,0.03395,0.01299,0.00706,0.003066,0.001711,0.0007562,0.0004245],"gauss":[1.618,0.5631,0.2214,0.06541,0.003398,0.0001005,2.504e-08,1.771e-12,1.302e-15,1.737e-15]},"3000":{"wide":210.5,"equal":[0.2387,0.03843,0.01646,0.00914,0.004025,0.002257,0.001001,0.0005625,0.0002498,0.0001405],"gauss":[0.2387,0.02084,0.001232,5.449e-05,5.667e-08,3.152e-11,4.252e-16,5.669e-16,5.669e-16,8.503e-16]}}},"camera":{"rates":[500,1000,2000,4000,8000,16000],"wind":[1.139,1.087,1.062,1.111,1.174,1.235],"100":[0.9222,0.9757,0.9888,0.9896,0.9905,0.9908],"300":[0.5673,0.8599,0.9332,0.939,0.9442,0.9465],"500":[0.0,0.6958,0.8625,0.8758,0.8842,0.8907],"1000":[0.0,0.0,0.6755,0.7275,0.7457,0.7582]},"real":{"x":[-275.0,-225.0,-175.0,-125.0,-75.0,-25.0,25.0,75.0,125.0,175.0,225.0,275.0,325.0,375.0,425.0,475.0,525.0,575.0,625.0,675.0,725.0,775.0,825.0,875.0,925.0,975.0,1025.0,1075.0,1125.0,1175.0,1225.0,1275.0,1325.0,1375.0,1425.0,1475.0],"wide":[[38.94,36.73,39.39,49.32,57.64,61.44,68.59,72.65,78.67,81.74,80.53,84.65,82.48,83.74,83.49,82.89,84.87,85.75,84.12,93.04,95.26,96.56,94.67,93.98,96.22,95.6,96.55,98.55,102.2,99.87,103.3,102.3,96.78,97.43,83.64,75.54],[121.1,132.8,113.1,123.6,124.6,127.7,136.7,144.3,155.2,158.3,156.8,164.8,170.2,169.5,171.3,164.3,168.3,166.0,169.5,174.8,176.5,179.0,183.5,189.8,190.4,194.6,191.7,199.2,196.2,199.0,203.4,208.8,205.8,200.8,200.2,199.9],[305.6,311.8,297.1,289.7,292.3,283.9,294.7,307.8,321.4,320.7,320.6,328.8,337.0,332.8,337.7,351.0,362.1,374.9,365.4,369.5,387.3,390.6,386.6,391.5,394.8,396.3,384.8,390.9,408.2,389.5,398.9,409.7,410.6,408.8,421.9,418.5]],"followed":433,"at_pin":[40.0,95.85,225.0],"fit":{"source":157.2,"opens":0.1081,"says":[157.2,157.4,157.7,158.3,159.0,159.9,160.9,162.1,163.5,165.0,166.6,168.4,170.3,172.3,174.4,176.7,179.0,181.5,184.0,186.6,189.3,192.1,194.9,197.8,200.8,203.8,206.9,210.0,213.2,216.4],"x":[25.0,75.0,125.0,175.0,225.0,275.0,325.0,375.0,425.0,475.0,525.0,575.0,625.0,675.0,725.0,775.0,825.0,875.0,925.0,975.0,1025.0,1075.0,1125.0,1175.0,1225.0,1275.0,1325.0,1375.0,1425.0,1475.0]},"side":544.4,"count":930,"pins":[930,150,3],"apart":[223.0,408.2,792.6],"gaps":[0.0,0.0,105.8,123.8,158.3,159.4,173.3,177.0,209.5,209.5,211.1,212.5,213.5,214.5,218.8,223.5,228.0,230.0,234.8,247.9,249.2,251.5,252.6,260.1,270.6,274.0,280.5,287.8,290.3,292.2,313.0,315.9,316.0,318.1,320.0,321.2,322.7,327.8,327.9,328.7,329.5,332.0,332.1,333.2,333.6,334.8,339.8,341.4,342.9,346.6,356.0,361.4,362.5,366.2,370.4,372.4,374.7,375.8,378.2,378.7,379.2,382.0,382.2,382.5,388.5,391.9,392.5,392.9,397.5,398.3,399.1,399.4,400.4,401.8,406.9,409.5,410.2,418.8,422.9,423.0,428.1,430.3,431.1,435.1,436.3,436.4,442.5,444.5,444.5,447.0,447.7,450.4,453.9,454.5,455.1,455.9,475.1,477.2,478.4,479.6,486.8,488.7,489.2,491.1,492.3,501.3,502.9,503.3,522.7,524.2,533.9,548.4,549.7,560.7,583.0,589.3,591.0,592.9,594.2,596.3,599.3,602.7,622.6,625.0,625.7,640.4,650.1,665.4,674.2,676.9,712.3,718.9,723.8,787.1,792.2,795.8,853.8,874.1,877.8,918.3,946.0,946.8,1035.0,1104.0,1118.0,1164.0,1209.0,1323.0,1362.0,7643000.0],"pixel":[26.43,26.99,32.87],"sites":151},"line":500.0,"rural":{"A":[0.2199999988079071,9.999999747378752e-05,-0.5,0.20000000298023224,0.0,0.0],"B":[0.1599999964237213,9.999999747378752e-05,-0.5,0.11999999731779099,0.0,0.0],"C":[0.10999999940395355,9.999999747378752e-05,-0.5,0.07999999821186066,0.00019999999494757503,-0.5],"D":[0.07999999821186066,9.999999747378752e-05,-0.5,0.05999999865889549,0.001500000013038516,-0.5],"E":[0.05999999865889549,9.999999747378752e-05,-0.5,0.029999999329447746,0.00029999998514540493,-1.0],"F":[0.03999999910593033,9.999999747378752e-05,-0.5,0.01600000075995922,0.00029999998514540493,-1.0]}}`);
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

// ---- what the figures of chapter 3 share: the widths of a plume, and points over two axes
const RURAL = DATA.rural;   // plumax's table of Briggs' curves
const wideOf = (m, x) => { const [a, b, c] = RURAL[m]; return a * x * (1 + b * x) ** c; }, tallOf = (m, x) => { const [, , , a, b, c] = RURAL[m]; return a * x * (1 + b * x) ** c; };
const bellOf = (v, s) => Math.exp(-0.5 * (v / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
const KG = 1 / 3600, PPM = 1e6 / 0.665, PPMM = PPM;   // kg/h in kg/s; kg/m3 of methane in parts per million; kg/m2 in ppm m
// many thin lines or dots over two axes. o: x: [low, high], y, xlog, ylog, xticks, yticks (values, or [value, words]), draw: (X, Y) => svg, height, xlab, ylab, top
function sheet(box, alt, o) {
  const ax = o.xlog ? lg : (v) => v, ay = o.ylog ? lg : (v) => v, id = "s" + Math.random().toString(36).slice(2, 8), held = {};
  const marks = (t, a) => t.map((v) => (Array.isArray(v) ? [a(v[0]), v[1] ?? short(v[0])] : [a(v), short(v)]));
  const p = plot(box, alt, (W) => { const H = o.height || 290, f = frame(W, H, o.x.map(ax), o.y.map(ay), { yticks: [], left: o.left || 44, xticks: marks(o.xticks, ax), x: o.xlab, y: o.ylab }); held.f = f; const X = (v) => f.X(ax(v)), Y = (v) => f.Y(ay(v)); held.X = X; held.Y = Y; return [H, f.s + rules(f, W, marks(o.yticks, ay)) + boxed(id, f, W, H, o.draw(X, Y))]; });
  return { ...p, held };
}
// the point that is closest to the pointer, also by the arrow keys
function pointing(p, points, act) {
  let i = 0; hover(p.svg, (x, y) => { let best = Infinity; points().forEach(([a, b], k) => { const d = Math.hypot(p.held.X(a) - x, p.held.Y(b) - y); if (d < best) { best = d; i = k; } }); act(i); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, points().length - 1); act(i); });
}

// ---- tutorial 3.5: several sources, lines, areas, and a source that moves
const D = DATA, erf = (x) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)), v = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x < 0 ? -v : v; };
const upTo = (v) => 0.5 * (1 + erf(v / Math.SQRT2));

// ---- two leaks and a field next to each other
function sum(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), X = slider(tools, "distance downwind", 200, 8000, 100, 1000, (v) => `${num(v, 0)} m`), A = slider(tools, "metres between the two leaks", 50, 1000, 50, 400, (v) => num(v, 0)), y = range(-1200, 1200, 8), Q = 500 * KG / 3;
  const one = (v, c) => Q * bellOf(v - c, wideOf("D", X.value)) * PPMM, go = curves(host, alt, { x: y, first: 150, ticks: [-1000, 0, 1000].map((v) => [v, num(v, 0)]), xlab: "metres across the wind", ylab: "methane above the ground, share of the most", y: [0, 1.06], rows: [0, 0.5, 1].map((v) => [v, pc(v, 0)]), lines: () => { const a = y.map((v) => one(v, -A.value / 2)), b = y.map((v) => one(v, A.value / 2)), s = a.map((v, i) => v + b[i]), top = Math.max(...s); return [{ y: a.map((v) => v / top), colour: "f4", dash: true }, { y: b.map((v) => v / top), colour: "f3", dash: true }, { y: s.map((v) => v / top), colour: "f1" }]; }, keys: [["f4", "one leak"], ["f3", "the other"], ["f1", "both together"]], tell: () => { const w = wideOf("D", X.value), two = A.value > 2 * w; return [`The plumes are ${num(w, 0)} m wide (σ) here. The leaks are ${num(A.value / w, 1)} widths apart, and you see `, [two ? "two peaks" : "one peak"], two ? "." : ". Two equal bells melt into one when they are closer than two widths."]; } });
  [X, A].forEach((q) => q.input.addEventListener("input", () => { q.put(); go(); }));
}

// ---- a line, in closed form and with points
function strip(box, alt) {
  const R = D.points, xs = Object.keys(R.rows), size = D.line;
  views(box, ["the plume", "how many points"], 0, [(h) => { const tools = make("div", h, "tools"), host = make("div", h); let at = "300"; const N = slider(tools, "points on the line", 1, 24, 1, 6, (v) => `${v}`), y = range(-700, 700, 5), W = () => R.rows[at].wide, exact = (v) => (upTo((v + size / 2) / W()) - upTo((v - size / 2) / W())) / size, said = (v) => { let s = 0; for (let k = 0; k < N.value; k++) s += bellOf(v - ((k + 0.5) / N.value - 0.5) * size, W()) / N.value; return s; };
    const go = curves(host, alt, { x: y, first: 140, ticks: [-500, 0, 500].map((v) => [v, num(v, 0)]), xlab: "metres across the wind", ylab: "gas, share of the line's most", y: [0, 2.5], rows: [0, 1, 2].map((v) => [v, pc(v, 0)]), lines: () => { const top = exact(0); return [{ y: y.map((v) => said(v) / top), colour: "f4" }, { y: y.map((v) => exact(v) / top), colour: "f1", dash: true }]; }, keys: [["f1", `a line of ${num(size, 0)} m`], ["f4", "the same gas from points"]], tell: () => { const worst = Math.max(...y.map((v) => Math.abs(said(v) - exact(v)))) / exact(0); return [`The points are ${num(size / N.value, 0)} m apart and each plume is ${num(W(), 0)} m wide (σ). The sum is off by `, [pc(worst, worst < 0.1 ? 1 : 0)], " at its worst place."]; } });
    N.input.addEventListener("input", () => { N.put(); go(); }); pick(tools, xs.map((v) => `${num(+v, 0)} m downwind`), 0, (k) => { at = xs[k]; go(); }); },
    (h) => { const c = R.counts, tint = ["f1", "f3", "f4"]; let rule = "equal"; const tools = make("div", h, "tools"), host = make("div", h), go = curves(host, "The largest error of a sum of points against the number of points, for three distances. The further away, the fewer points are needed", { x: c, log: true, ticks: [[1], [3], [10], [30]], first: 5, xlab: "points on the line", ylab: "largest error, share of the line's most", y: [-4, 1], rows: [[-4, "0.01 %"], [-3, "0.1 %"], [-2, "1 %"], [-1, "10 %"], [0, "100 %"]], left: 52, lines: () => xs.map((x, k) => ({ y: R.rows[x][rule].map((v) => lg(Math.max(v, 1e-6))), colour: tint[k], dots: true })), keys: xs.map((x, k) => [tint[k], `${num(+x, 0)} m downwind`]), tell: (i) => [`With ${c[i]} points the worst error is `, [xs.map((x) => { const v = R.rows[x][rule][i]; return v < 0.0005 ? "under 0.1 %" : pc(v, v < 0.1 ? 1 : 0); }).join(", ")], ` at ${xs.map((v) => num(+v, 0)).join(", ")} m.`] }); pick(tools, ["equal pieces", "Gauss's points"], 0, (k) => { rule = ["equal", "gauss"][k]; go(); }); }]);
}

// ---- when will a point do?
function far(box, alt) {
  const P = D.point, tint = { B: "f1", D: "f3", F: "f4" }, words = { B: "sunny (B)", D: "windy or cloudy (D)", F: "cold night (F)" }, sizes = ["100", "500", "1000"];
  views(box, sizes.map((s) => `field of ${num(+s, 0)} m`), 1, sizes.map((s) => (h) => curves(h, alt, { x: P.far, log: true, ticks: [[1], [3], [10], [30], [100]], first: nearest(P.far, 2), xlab: "distance from the middle, in sizes of the field", ylab: "leak read as a point, over the real leak", y: [0, 1.15], rows: shareRows, lines: () => Object.keys(tint).map((m) => ({ y: P[m][s], colour: tint[m] })), keys: Object.keys(tint).map((m) => [tint[m], words[m]]), tell: (i) => [`${num(P.far[i], 1)} field sizes away (${about(P.far[i] * s)} m) you'd read `, [Object.keys(tint).map((m) => `${pc(P[m][s][i], 0)} (${m})`).join(", ")], " of the leak."] })));
}

// ---- how wide real plumes start
function real(box, alt) {
  const R = D.real, at = nearest(R.x, 0), F = R.fit, says = R.x.map((v) => (v > 0 ? F.says[nearest(F.x, v)] : null));
  views(box, ["width over distance", "how far apart two sources are"], 0, [(h) => curves(h, alt, { x: R.x, first: at, ticks: [0, 500, 1000, 1500].map((v) => [v, num(v, 0)]), xlab: "metres from the pinned source, downwind", ylab: "width σ of the plume, m", y: [0, 420], rows: [0, 100, 200, 300, 400].map((v) => [v, num(v, 0)]), lines: () => [{ y: R.wide[1], lo: R.wide[0], hi: R.wide[2], colour: "f1" }, { y: says, colour: "f4", dash: true }], keys: [["f1", `the middle one of ${num(R.followed, 0)} plumes, and 8 of 10 of them`], ["f4", "a source with a width, and a plume that opens"]], tell: (i) => [`${num(R.x[i], 0)} m from the pin the plume is `, [`${num(R.wide[1][i], 0)} m wide`], `, and 8 of 10 are between ${num(R.wide[0][i], 0)} and ${num(R.wide[2][i], 0)} m.`] }),
    (h) => { const g = R.gaps, n = g.length; curves(h, "The share of landfills with two sources against the distance between the two. Half are less than 410 m apart", { x: range(50, 2000, 25), log: true, ticks: [[50], [100], [200], [500], [1000], [2000]], first: 14, xlab: "metres between the two sources", ylab: "share of the plumes with two sources", y: [0, 1.04], rows: shareRows, lines: () => [{ y: range(50, 2000, 25).map((v) => g.filter((q) => q <= v).length / n), colour: "f1" }], tell: (i) => { const v = 50 + 25 * i; return [`In `, [pc(g.filter((q) => q <= v).length / n, 0)], ` of the ${n} plumes with two sources, the two are less than ${num(v, 0)} m apart.`]; } }); }]);
}

// ---- what a camera makes of a field
function camera(box, alt) {
  const C = D.camera, tint = { 100: "f3", 300: "f4", 500: "f1", 1000: "ink" }, sizes = Object.keys(tint), good = (s) => C[s].map((v) => (v > 0 ? v : null));
  curves(box, alt, { x: C.rates, log: true, ticks: [[500], [1000], [2000], [4000], [8000], [16000]], first: 2, xlab: "leak, kg/h", ylab: "rate from the picture, over the real rate", y: [0.5, 1.06], rows: [0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), lines: () => sizes.map((s) => ({ y: good(s), colour: tint[s], dots: true })), keys: sizes.map((s) => [tint[s], `a field of ${num(+s, 0)} m`]), tell: (i) => [`A field that leaks ${num(C.rates[i], 0)} kg/h is read as `, [sizes.map((s) => (C[s][i] > 0 ? pc(C[s][i], 0) : "nothing")).join(", ")], ` of that, for sizes of ${sizes.map((s) => num(+s, 0)).join(", ")} m.`] });
}

// ---- a source that moves
function ship(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box); const V = slider(tools, "speed of the ship", 0, 12, 0.5, 6, (v) => `${num(v, 1)} m/s`), U = slider(tools, "wind", 1, 12, 0.5, 6, (v) => `${num(v, 1)} m/s`), T = slider(tools, "course of the ship, from the wind's way", 0, 180, 5, 90, (v) => `${v}°`);
  const p = plot(host, alt, (W) => { const H = 270, cx = W / 2, cy = H / 2, r = 105, a = (T.value * Math.PI) / 180, v = [V.value * Math.cos(a), -V.value * Math.sin(a)], u = [U.value, 0], rel = [u[0] - v[0], u[1] - v[1]], speed = Math.hypot(...rel), e = speed > 0.2 ? rel.map((q) => q / speed) : [0, 0], n = [-e[1], e[0]], long = 190, dots = []; for (let k = 1; k <= 40; k++) { const s = (k / 40) * long, w = 2 + 0.085 * s; dots.push(`<circle cx="${(cx + e[0] * s).toFixed(1)}" cy="${(cy + e[1] * s).toFixed(1)}" r="${w.toFixed(1)}" fill="var(--f1)" opacity="${(0.16 * Math.min(2, 6 / Math.max(speed, 1))).toFixed(3)}"/>`); }
    const arrow = (q, c, words) => { const s = 9, x = cx + q[0] * s, y = cy + q[1] * s, l = Math.hypot(...q); if (l < 0.3) return ""; const d = q.map((z) => z / l), m = [-d[1], d[0]]; return `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="var(--${c})" stroke-width="2.6"/><path d="M${x + d[0] * 7},${y + d[1] * 7}L${x + m[0] * 5},${y + m[1] * 5}L${x - m[0] * 5},${y - m[1] * 5}Z" fill="var(--${c})"/>` + text(clamp(x + d[0] * 27, 30, W - 30), clamp(y + d[1] * 18 + 4, 12, H - 4), words, "middle", c); };
    return [H, `<g clip-path="inset(0)">${dots.join("")}</g>` + arrow(u, "f4", "wind") + arrow(v, "ink", "ship") + dot(cx, cy, "ink", 5)]; });
  const out = quiet(host), go = () => { p.redraw(); const a = (T.value * Math.PI) / 180, x = U.value - V.value * Math.cos(a), y = V.value * Math.sin(a), s = Math.hypot(x, y); say(out, s < 0.5 ? "The ship goes with the wind: its gas stays over it and piles up." : "On the deck the wind blows at ", ...(s < 0.5 ? [] : [[`${num(s, 1)} m/s`], `, ${num((Math.atan2(y, x) * 180) / Math.PI, 0)}° off the real wind. The plume holds `, [`${num(U.value / s, 2)} times`], " the gas per metre that it would have from a ship at anchor."])); };
  [V, U, T].forEach((q) => q.input.addEventListener("input", () => { q.put(); go(); })); go();
}

const FIGURES = { sum, strip, far, real, camera, ship };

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
