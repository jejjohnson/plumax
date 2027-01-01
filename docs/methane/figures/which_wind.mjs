// The figures of 'ftm_which_wind.md': written by geobench's reports/ftm-near-ground/draw.py.
const DATA = JSON.parse(`{"maps":[{"when":"2024-02-14T18","rows":[{"place":"carlsbad","at":[32.33,-104.3],"seen":[-2.561,-0.4515],"era":[2.417,3.176],"fine":[-1.708,0.5437]},{"place":"hobbs","at":[32.69,-103.2],"seen":[6.282,5.271],"era":[4.117,3.336],"fine":[5.367,2.694]},{"place":"midland","at":[31.95,-102.2],"seen":[2.55,4.417],"era":[1.948,4.365],"fine":[1.609,4.506]},{"place":"wink","at":[31.78,-103.2],"seen":null,"era":[1.173,1.697],"fine":[2.03,2.987]},{"place":"artesia","at":[32.85,-104.5],"seen":[-1.95,5.356],"era":[1.978,3.421],"fine":[-1.384,3.699]},{"place":"roswell","at":[33.31,-104.5],"seen":[0,0],"era":[0.4807,2.404],"fine":[0.1604,0.6817]},{"place":"pecos","at":[31.38,-103.5],"seen":[0,0],"era":[1.38,-0.2066],"fine":[-0.02633,1.731]},{"place":"fort_stockton","at":[30.91,-102.9],"seen":[1.149,-0.9642],"era":[2.404,-0.2476],"fine":[1.039,-1.274]},{"place":"odessa","at":[31.93,-102.4],"seen":[1.573,4.323],"era":[1.88,4.026],"fine":[1.682,4.138]},{"place":"gaines","at":[32.67,-102.7],"seen":[3.141,2.635],"era":[3.223,3.218],"fine":[3.756,3.759]}]},{"when":"2024-04-20T18","rows":[{"place":"carlsbad","at":[32.33,-104.3],"seen":[-2.3,-3.984],"era":[-4.338,-2.221],"fine":[-2.258,-3.198]},{"place":"hobbs","at":[32.69,-103.2],"seen":[-3.6,-6.235],"era":[-4.426,-3.811],"fine":[-3.852,-5.335]},{"place":"midland","at":[31.95,-102.2],"seen":[-3.1,-5.369],"era":[-4.433,-5.656],"fine":[-2.724,-6.421]},{"place":"wink","at":[31.78,-103.2],"seen":[-3.35,-5.802],"era":[-4.501,-5.248],"fine":[-3.114,-6.103]},{"place":"artesia","at":[32.85,-104.5],"seen":[-3.664,-4.366],"era":[-4.052,-0.5685],"fine":[-2.883,-3.125]},{"place":"roswell","at":[33.31,-104.5],"seen":null,"era":[-3.99,-0.08512],"fine":[-2.995,-0.8152]},{"place":"pecos","at":[31.38,-103.5],"seen":[1.249e-15,-5.1],"era":[-3.68,-4.097],"fine":[-1.584,-4.323]},{"place":"fort_stockton","at":[30.91,-102.9],"seen":[-2.463,-6.766],"era":[-2.665,-3.419],"fine":[-1.189,-4.038]},{"place":"odessa","at":[31.93,-102.4],"seen":[-3.85,-6.668],"era":[-4.611,-5.606],"fine":[-2.587,-6.42]},{"place":"gaines","at":[32.67,-102.7],"seen":[-1.95,-5.356],"era":[-4.483,-3.98],"fine":[-3.508,-5.291]}]},{"when":"2024-07-10T18","rows":[{"place":"carlsbad","at":[32.33,-104.3],"seen":[-1.231,3.383],"era":[-2.482,3.028],"fine":[-1.48,3.188]},{"place":"hobbs","at":[32.69,-103.2],"seen":[-0.6251,3.545],"era":[-1.285,2.38],"fine":[-0.9953,3.044]},{"place":"midland","at":[31.95,-102.2],"seen":null,"era":[-2.421,0.9803],"fine":[-0.6725,1.067]},{"place":"wink","at":[31.78,-103.2],"seen":null,"era":[-2.692,1.587],"fine":[-2.579,1.318]},{"place":"artesia","at":[32.85,-104.5],"seen":[-5.657,6.741],"era":[-1.878,4.15],"fine":[-1.347,4.637]},{"place":"roswell","at":[33.31,-104.5],"seen":[-6.246e-16,5.1],"era":[-1.359,4.415],"fine":[-0.3658,4.899]},{"place":"pecos","at":[31.38,-103.5],"seen":[-3.383,-1.231],"era":[-3.69,1.105],"fine":[-3.121,-0.0409]},{"place":"fort_stockton","at":[30.91,-102.9],"seen":[-8.666,1.528],"era":[-4.769,0.2632],"fine":[-4.354,-1.408]},{"place":"odessa","at":[31.93,-102.4],"seen":[-1.671,1.992],"era":[-2.369,1.148],"fine":[-1.568,1.394]},{"place":"gaines","at":[32.67,-102.7],"seen":[-0.513,1.41],"era":[-0.3508,1.339],"fine":[-0.9617,0.5474]}]},{"when":"2024-10-23T18","rows":[{"place":"carlsbad","at":[32.33,-104.3],"seen":[5.144e-16,-2.1],"era":[-0.6,-0.6868],"fine":[-0.7644,-2.9]},{"place":"hobbs","at":[32.69,-103.2],"seen":[0,0],"era":[0.7674,1.779],"fine":[0.4281,0.5669]},{"place":"midland","at":[31.95,-102.2],"seen":[-1.06,2.913],"era":[-0.4752,3.273],"fine":[-0.4011,2.209]},{"place":"wink","at":[31.78,-103.2],"seen":[-1.819,-1.05],"era":[-0.2299,1.311],"fine":[-0.3088,0.3333]},{"place":"artesia","at":[32.85,-104.5],"seen":null,"era":[-0.3635,-1.497],"fine":[-0.08946,-0.9703]},{"place":"roswell","at":[33.31,-104.5],"seen":null,"era":[-0.4554,-1.276],"fine":[0.8415,-0.02181]},{"place":"pecos","at":[31.38,-103.5],"seen":[0,0],"era":[-0.5374,-0.8272],"fine":[0.752,-1.54]},{"place":"fort_stockton","at":[30.91,-102.9],"seen":[-0.4515,-2.561],"era":[-0.2054,-0.3719],"fine":[0.7347,-1.42]},{"place":"odessa","at":[31.93,-102.4],"seen":[1.55,2.685],"era":[-0.4776,3.051],"fine":[-0.4479,1.831]},{"place":"gaines","at":[32.67,-102.7],"seen":[0,0],"era":[-0.03386,1.886],"fine":[0.7015,1.331]}]}],"models":{"era":{"mean":4.87,"bias":-0.4209,"rms":1.806,"scatter":0.3606,"fit":0.8197,"turned":24.28,"bins":[{"model":0.652,"count":518,"seen":[0.0,0.0,1.5,2.6,3.1]},{"model":1.534,"count":1464,"seen":[0.0,0.0,2.1,2.6,3.6]},{"model":2.532,"count":1954,"seen":[0.0,2.1,2.6,3.6,4.6]},{"model":3.494,"count":2474,"seen":[1.5,2.6,3.6,4.6,5.7]},{"model":4.484,"count":2479,"seen":[2.6,3.6,4.6,5.7,6.7]},{"model":5.474,"count":1976,"seen":[3.6,4.6,5.7,7.2,7.7]},{"model":6.776,"count":1997,"seen":[5.1,6.2,7.2,8.8,9.8]},{"model":8.788,"count":757,"seen":[6.7,8.2,9.8,11.3,12.4]},{"model":11.68,"count":317,"seen":[9.3,11.3,12.9,14.9,17.0]}]},"fine":{"mean":4.87,"bias":-0.3508,"rms":1.324,"scatter":0.2622,"fit":0.909,"turned":16.4,"bins":[{"model":0.6571,"count":803,"seen":[0.0,0.0,0.0,2.1,2.6]},{"model":1.52,"count":1655,"seen":[0.0,0.0,2.1,2.6,3.1]},{"model":2.503,"count":1989,"seen":[1.5,2.1,2.6,3.6,4.1]},{"model":3.51,"count":2207,"seen":[2.6,3.1,3.6,4.6,5.1]},{"model":4.485,"count":2021,"seen":[3.1,4.1,4.6,5.7,6.2]},{"model":5.494,"count":1670,"seen":[4.6,5.1,5.7,6.7,7.2]},{"model":6.84,"count":2157,"seen":[5.7,6.2,7.2,8.2,9.3]},{"model":8.882,"count":942,"seen":[7.2,8.2,9.3,10.3,11.3]},{"model":11.88,"count":492,"seen":[9.8,11.3,12.4,14.4,16.0]}]},"ahead":{"mean":4.87,"bias":-0.4062,"rms":1.938,"scatter":0.3891,"fit":0.7845,"turned":25.83,"bins":[{"model":0.6749,"count":603,"seen":[0.0,0.0,1.5,2.6,3.1]},{"model":1.539,"count":1639,"seen":[0.0,0.0,2.1,3.1,3.6]},{"model":2.503,"count":2145,"seen":[0.0,2.1,3.1,4.1,5.1]},{"model":3.497,"count":2261,"seen":[2.1,3.1,4.1,5.1,5.7]},{"model":4.486,"count":2137,"seen":[2.6,3.6,5.1,6.2,7.2]},{"model":5.48,"count":1822,"seen":[3.6,4.6,5.7,7.2,8.2]},{"model":6.844,"count":2092,"seen":[4.6,5.7,7.2,8.2,9.8]},{"model":8.8,"count":845,"seen":[5.9,7.7,9.3,10.8,12.4]},{"model":11.92,"count":392,"seen":[7.2,9.8,12.4,14.4,16.5]}]},"both":{"mean":4.87,"bias":-0.466,"rms":1.501,"scatter":0.293,"fit":0.8874,"turned":19.57,"bins":[{"model":0.6635,"count":692,"seen":[0.0,0.0,1.5,2.1,3.1]},{"model":1.528,"count":1692,"seen":[0.0,0.0,2.1,2.6,3.6]},{"model":2.515,"count":1997,"seen":[1.5,2.1,2.6,3.6,4.1]},{"model":3.51,"count":2345,"seen":[2.1,3.1,3.6,4.6,5.1]},{"model":4.491,"count":2176,"seen":[3.1,4.1,5.1,5.7,6.7]},{"model":5.478,"count":1821,"seen":[4.1,5.1,6.2,6.7,7.7]},{"model":6.823,"count":2057,"seen":[5.7,6.7,7.7,8.2,9.8]},{"model":8.86,"count":801,"seen":[7.7,8.8,9.8,10.8,12.4]},{"model":11.8,"count":355,"seen":[10.3,11.8,12.9,14.9,16.5]}]}},"follow":{"airports":{"places":["carlsbad","hobbs","midland","wink","artesia","roswell","pecos","fort_stockton","odessa","gaines"],"leads":{"fine":{"half":0.08098,"likely":[0.07374,0.09037]},"ahead":{"half":-0.04497,"likely":[-0.05269,-0.03703]}},"era":[0.7892,0.8425,0.8528,0.8391,0.8337,0.8009,0.8326,0.8198,0.8519,0.8257],"fine":[0.9102,0.9208,0.9243,0.8961,0.9251,0.9029,0.9207,0.8829,0.909,0.9062],"ahead":[0.7744,0.7961,0.7786,0.7507,0.8043,0.7834,0.7968,0.7767,0.7757,0.8017],"means":{"era":0.8288,"fine":0.9098,"ahead":0.7839}},"masts":{"places":["monahans","muleshoe","las_cruces","socorro","goodwell","bronte","stillwater_mast","stillwater_other"],"leads":{"fine":{"half":0.04454,"likely":[0.03747,0.05097]},"ahead":{"half":-0.003102,"likely":[-0.009902,0.003789]}},"era":[0.8585,0.8641,0.8453,0.7163,0.8703,0.7528,0.7475,0.5885],"fine":[0.8527,0.9073,0.8827,0.7786,0.9254,0.8232,0.7939,0.6359],"ahead":[0.7714,0.8528,0.8661,0.738,0.8577,0.755,0.7595,0.618],"means":{"era":0.7804,"fine":0.825,"ahead":0.7773}}},"gaps":{"minutes":[5,10,15,20,30,45,60,90,120,180,240,360],"places":[[0.1795,0.1931,0.201,0.2024,0.2228,0.2387,0.2588,0.2912,0.3319,0.4032,0.4436,0.4905],[0.149,0.1625,0.1643,0.1736,0.1839,0.2104,0.2321,0.2766,0.3194,0.4069,0.479,0.5191],[0.2032,0.2418,0.2521,0.308,0.3509,0.4043,0.4199,0.4997,0.5583,0.6243,0.6544,0.725],[0.2356,0.271,0.2952,0.3144,0.3312,0.3737,0.3905,0.4338,0.4678,0.5099,0.5341,0.5679],[0.1341,0.1466,0.1505,0.1627,0.1766,0.1964,0.2144,0.2551,0.2929,0.3612,0.4164,0.4421],[0.1898,0.2102,0.2217,0.2235,0.2374,0.2515,0.2727,0.3021,0.3387,0.4062,0.4478,0.4567],[0.1883,0.2079,0.2129,0.2211,0.2343,0.2475,0.2576,0.3013,0.3192,0.3783,0.4299,0.4697],[0.1954,0.2157,0.2255,0.229,0.2366,0.2554,0.2704,0.2963,0.3306,0.3972,0.457,0.4911]],"mean":[0.1844,0.2061,0.2154,0.2293,0.2467,0.2723,0.2895,0.332,0.3698,0.4359,0.4828,0.5203],"airports":{"minutes":[60,120,180,240,360],"mean":[0.3843,0.4796,0.5559,0.602,0.6326]}},"bars":{"era":{"rule":[1.019,1.384,0.2147],"levels":[0.5,0.68,0.8,0.9,0.95],"all":{"learned":[0.5202,0.693,0.8007,0.891,0.9374],"flat":[0.4176,0.5713,0.6723,0.7774,0.8393]},"weak":{"learned":[0.4726,0.6557,0.7752,0.8814,0.9352],"flat":[0.2764,0.3925,0.4868,0.6009,0.6743]},"strong":{"learned":[0.5417,0.7095,0.8113,0.8955,0.9383],"flat":[0.4724,0.6375,0.747,0.8463,0.9033]}},"fine":{"rule":[1.043,1.014,0.1317],"levels":[0.5,0.68,0.8,0.9,0.95],"all":{"learned":[0.5275,0.7021,0.8144,0.9083,0.9482],"flat":[0.5332,0.6971,0.7906,0.8617,0.8988]},"weak":{"learned":[0.4904,0.669,0.7909,0.9029,0.9485],"flat":[0.3369,0.4675,0.5691,0.6834,0.7499]},"strong":{"learned":[0.5421,0.7118,0.8273,0.9092,0.9487],"flat":[0.6312,0.803,0.8868,0.9407,0.9667]}},"ahead":{"rule":[0.9893,1.543,0.2253],"levels":[0.5,0.68,0.8,0.9,0.95],"all":{"learned":[0.5252,0.7067,0.8154,0.8986,0.9417],"flat":[0.3941,0.5413,0.6475,0.7503,0.8163]},"weak":{"learned":[0.5028,0.6708,0.7898,0.8831,0.9302],"flat":[0.2562,0.3649,0.4598,0.5607,0.6451]},"strong":{"learned":[0.5419,0.7188,0.8272,0.9068,0.9465],"flat":[0.4552,0.6191,0.7331,0.8373,0.8964]}}},"rate":1000.0,"leaks":{"era":[{"wind":1.0,"rates":[732.9,1870.0,3369.0]},{"wind":1.5,"rates":[577.0,1441.0,2521.0]},{"wind":2.0,"rates":[533.0,1270.0,2129.0]},{"wind":3.0,"rates":[555.8,1144.0,1768.0]},{"wind":4.0,"rates":[607.1,1099.0,1606.0]},{"wind":6.0,"rates":[675.9,1067.0,1463.0]},{"wind":8.0,"rates":[710.6,1056.0,1404.0]}],"fine":[{"wind":1.0,"rates":[605.9,1521.0,2677.0]},{"wind":1.5,"rates":[542.8,1265.0,2089.0]},{"wind":2.0,"rates":[568.0,1172.0,1815.0]},{"wind":3.0,"rates":[659.6,1105.0,1560.0]},{"wind":4.0,"rates":[724.4,1082.0,1442.0]},{"wind":6.0,"rates":[793.7,1065.0,1337.0]},{"wind":8.0,"rates":[826.7,1059.0,1292.0]}],"ahead":[{"wind":1.0,"rates":[791.0,2022.0,3661.0]},{"wind":1.5,"rates":[600.7,1517.0,2691.0]},{"wind":2.0,"rates":[532.5,1306.0,2241.0]},{"wind":3.0,"rates":[521.8,1145.0,1828.0]},{"wind":4.0,"rates":[560.2,1089.0,1641.0]},{"wind":6.0,"rates":[627.4,1048.0,1476.0]},{"wind":8.0,"rates":[664.4,1033.0,1407.0]}]},"helps":{"ways":{"nothing":0.6248,"near":0.4611,"era":0.3602,"fine":0.2617,"models":0.2618,"all":0.2618},"count":13242,"away":[60.97,52.35,16.99,52.97,50.62,50.62,52.97,77.06,16.99,52.35]},"many":{"era":{"days":[1,2,4,8,16,32,64],"off":[1.098,0.5445,0.3196,0.1923,0.154,0.1369,0.1309],"places":[0.8686,0.8156,0.8767,0.9469,0.8156,0.9349,1.127,0.913,0.8888,1.047],"shared":-0.07663,"own":0.09333},"fine":{"days":[1,2,4,8,16,32,64],"off":[0.727,0.3976,0.2219,0.1307,0.1087,0.09733,0.09205],"places":[0.8772,0.9059,0.9261,0.9243,0.8784,0.9392,0.9421,0.9004,0.9265,1.079],"shared":-0.07014,"own":0.05411}},"weak":3.0,"flat":0.3,"ahead":[5,6,7,8]}`);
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

// ---- tutorial 2.3: which wind?
const D = DATA, NAME = { era: "ERA5", fine: "HRRR, now", ahead: `HRRR, ${D.ahead[0]} to ${D.ahead.at(-1)} hours ahead` }, HUE = { era: "f4", fine: "f1", ahead: "f2" };
const TOWN = { carlsbad: "Carlsbad", hobbs: "Hobbs", midland: "Midland", wink: "Wink", artesia: "Artesia", roswell: "Roswell", pecos: "Pecos", fort_stockton: "Fort Stockton", odessa: "Odessa", gaines: "Seminole" };
const speed = (v) => Math.hypot(...v);

// ---- one hour on a map
function map(box, alt) {
  views(box, D.maps.map((m) => new Date(m.when + ":00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" })), 1, D.maps.map((m) => (h) => { const P = m.rows, lat = P.map((p) => p.at[0]), lon = P.map((p) => p.at[1]), c = Math.cos((32 * Math.PI) / 180), a = [Math.min(...lon) - 0.45, Math.max(...lon) + 0.7], b = [Math.min(...lat) - 0.35, Math.max(...lat) + 0.35]; let i = 2, W0;
    const spot = (p) => { const w = W0 / (a[1] - a[0]); return [(p.at[1] - a[0]) * w, ((b[1] - p.at[0]) * w) / c]; };
    const arrow = (x, y, v, colour, w) => { const k = W0 / 60, [dx, dy] = [v[0] * k, -v[1] * k], q = speed([dx, dy]); if (q < 2) return dot(x, y, colour, 3); const [ux, uy] = [dx / q, dy / q], X = x + dx, Y = y + dy; return line(`M${x.toFixed(1)},${y.toFixed(1)}L${X.toFixed(1)},${Y.toFixed(1)}M${(X - 6 * ux + 3.5 * uy).toFixed(1)},${(Y - 6 * uy - 3.5 * ux).toFixed(1)}L${X.toFixed(1)},${Y.toFixed(1)}L${(X - 6 * ux - 3.5 * uy).toFixed(1)},${(Y - 6 * uy + 3.5 * ux).toFixed(1)}`, colour, w); };
    const label = (q, x, y) => { const [dx, anchor] = { odessa: [-10, "end"], midland: [12, "start"] }[q.place] || [0, "middle"]; return `<text x="${x + dx}" y="${y + (dx ? 4 : -8)}" text-anchor="${anchor}" style="paint-order:stroke;stroke:var(--paper);stroke-width:3px">${TOWN[q.place]}</text>`; };
    const p = plot(h, alt, (W) => { W0 = W; const H = (((b[1] - b[0]) / (a[1] - a[0])) * W) / c, k = W / 60; return [H, `<rect width="${W}" height="${H}" fill="var(--panel)" opacity="0.5"/>` + P.map((q, n) => { const [x, y] = spot(q); return (n === i ? `<circle cx="${x}" cy="${y}" r="9" fill="none" stroke="var(--muted)"/>` : "") + arrow(x, y, q.era, "f4", 2.2) + arrow(x, y, q.fine, "f1", 2.2) + (q.seen ? arrow(x, y, q.seen, "ink", 2.2) : "") + label(q, x, y); }).join("") + line(`M8,${H - 10}h${10 * k}`, "ink", 2) + text(8, H - 16, "10 m/s", "start")]; });
    key(h, [["ink", "measured"], ["f4", "ERA5"], ["f1", "HRRR"]]); const out = quiet(h), go = () => { p.redraw(); const q = P[i]; say(out, `${TOWN[q.place]}: `, q.seen ? "measured " : "no direction given", ...(q.seen ? [[ms(speed(q.seen))]] : []), `, ERA5 ${ms(speed(q.era))}, HRRR ${ms(speed(q.fine))}.`); };
    hover(p.svg, (x, y) => { let best = Infinity; P.forEach((q, k) => { const [X, Y] = spot(q), d = Math.hypot(X - x, Y - y); if (d < best) { best = d; i = k; } }); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go(); }));
}

// ---- what was measured when the model says so much
function off(box, alt) {
  views(box, ["ERA5", "HRRR"], 0, ["era", "fine"].map((n) => (h) => { const M = D.models[n], B = M.bins, x = B.map((b) => b.model), q = (k) => B.map((b) => b.seen[k]); curves(h, alt, { x, first: 1, height: 290, ticks: [0, 2, 4, 6, 8, 10, 12].map((v) => [v, String(v)]), xlab: `the model's wind at 10 m, m/s`, ylab: "the airport's wind, m/s", y: [0, 18], rows: [0, 5, 10, 15].map((v) => [v, String(v)]), lines: () => [{ y: q(2), lo: q(0), hi: q(4), colour: HUE[n], dots: true }, { y: x, colour: "ink", dash: true }], keys: [[HUE[n], "the middle one of the measured winds"], [HUE[n], "8 of 10", "band"], ["ink", "the same as the model"]], tell: (i) => [`When ${n === "era" ? "ERA5" : "HRRR"} says about ${num(x[i])} m/s, 8 of 10 airports have `, [`${num(B[i].seen[0])} to ${num(B[i].seen[4])} m/s`], ` (${count(B[i].count)} hours).`] }); }));
}

// ---- judges that the model has and hasn't read
function follow(box, alt) {
  views(box, ["ten airports", "eight masts"], 0, ["airports", "masts"].map((k) => (h) => { const F = D.follow[k], rows = ["era", "fine", "ahead"].map((n) => ({ n, words: NAME[n], half: F.means[n], likely: [Math.min(...F[n]), Math.max(...F[n])], colour: HUE[n] })); rowsOf(h, alt, rows, { first: 1, x: [0.55, 1], ticks: [0.6, 0.7, 0.8, 0.9, 1].map((v) => [v, num(v)]), xlab: "correlation with the measured wind, and the range of the places", tell: (r) => [`${r.words}: `, [num(r.half, 2)], ` on average, ${num(r.likely[0], 2)} to ${num(r.likely[1], 2)} from place to place.`, ...(r.n === "era" ? [] : [` That's ${num(Math.abs(F.leads[r.n].half), 3)} ${F.leads[r.n].half < 0 ? "below" : "above"} ERA5 (8 of 10 redraws: ${num(F.leads[r.n].likely[0], 3)} to ${num(F.leads[r.n].likely[1], 3)}).`])] }); }));
}

// ---- how old may a wind be?
function gap(box, alt) {
  const G = D.gaps, x = G.minutes, all = x.map((m) => { const k = G.airports.minutes.indexOf(m); return k < 0 ? null : G.airports.mean[k]; }), flat = (n) => x.map(() => D.models[n].scatter), q = (f) => x.map((_, i) => f(...G.places.map((p) => p[i])));
  curves(box, alt, { x, log: true, first: 6, ticks: [[5, "5 min"], [15, "15"], [30, "30"], [60, "1 h"], [120, "2 h"], [360, "6 h"]], xlab: "age of the measured wind", ylab: "error, as a share of the mean wind", y: [0, 0.78], rows: [0, 0.25, 0.5, 0.75].map((v) => [v, pc(v, 0)]), lines: () => [{ y: G.mean, colour: "f3", dots: true, lo: q(Math.min), hi: q(Math.max) }, { y: all, colour: "ink", dots: true }, { y: flat("era"), colour: "f4", dash: true }, { y: flat("fine"), colour: "f1", dash: true }], keys: [["f3", "a mast's wind from a while ago, at 1.5 m"], ["f3", "the eight masts", "band"], ["ink", "an airport's, at 10 m"], ["f4", "ERA5 at the airports"], ["f1", "HRRR at the airports"]], tell: (i) => [`A wind that's ${x[i] < 60 ? `${x[i]} minutes` : `${num(x[i] / 60, x[i] % 60 ? 1 : 0)} h`} old is off by `, [pc(G.mean[i], 0)], ` at the masts${all[i] ? ` and by ${pc(all[i], 0)} at the airports` : ""}. ERA5 is off by ${pc(D.models.era.scatter, 0)}, HRRR by ${pc(D.models.fine.scatter, 0)}.`] });
}

// ---- do the bars hold?
function bar(box, alt) {
  const parts = [["all", "all hours"], ["weak", `model below ${D.weak} m/s`], ["strong", "above"]];
  views(box, ["ERA5", "HRRR", "HRRR's forecast"], 0, ["era", "fine", "ahead"].map((n) => (h) => views(h, parts.map((p) => p[1]), 1, parts.map(([k]) => (g) => { const B = D.bars[n], x = B.levels; curves(g, alt, { x, first: 2, ticks: x.map((v) => [v, pc(v, 0)]), xlab: "what the bar promises", ylab: "how often the wind is in it", y: [0.2, 1.06], rows: [0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), lines: () => [{ y: x, colour: "ink", dash: true }, { y: B[k].flat, colour: "f2", dots: true }, { y: B[k].learned, colour: "f3", dots: true }], keys: [["ink", "as promised"], ["f2", `${pc(D.flat, 0)} for every wind`], ["f3", "an unknown arrow"]], tell: (i) => [`A bar that promises ${pc(x[i], 0)}: with ${pc(D.flat, 0)} for every wind it holds `, [pc(B[k].flat[i], 0)], " of the measured winds, with the arrow ", [pc(B[k].learned[i], 0)], "."] }); }))));
}

// ---- a leak
function leak(box, alt) {
  const L = D.leaks, x = L.era.map((r) => r.wind), get = (n, k) => L[n].map((r) => r.rates[k]);
  views(box, ["ERA5", "HRRR"], 0, ["era", "fine"].map((n) => (h) => curves(h, alt, { x, first: 3, ticks: [1, 2, 3, 4, 6, 8].map((v) => [v, String(v)]), xlab: "the model's wind at 10 m, m/s", ylab: "the leak, kg/h", y: [0, 3600], rows: [0, 1000, 2000, 3000].map((v) => [v, count(v)]), lines: () => [{ y: get(n, 1), lo: get(n, 0), hi: get(n, 2), colour: HUE[n], dots: true }, { y: x.map(() => D.rate), colour: "ink", dash: true }], keys: [[HUE[n], "the middle"], [HUE[n], "8 of 10 chances", "band"], ["ink", "the leak with the model's own wind"]], tell: (i) => [`Model wind ${num(x[i])} m/s: the leak that we'd call ${count(D.rate)} kg/h is likely `, [`${about(Number(get(n, 0)[i].toPrecision(2)))} to ${about(Number(get(n, 2)[i].toPrecision(2)))} kg/h`], "."] })));
}

// ---- what helps
function helps(box, alt) {
  const H = D.helps.ways, W = { nothing: ["the mean wind of the year", "muted"], near: ["the nearest other airport", "f3"], era: ["ERA5", "f4"], fine: ["HRRR", "f1"], models: ["ERA5 and HRRR together", "f2"], all: ["both, and the nearest airport", "ink"] }, rows = Object.entries(W).map(([k, [words, colour]]) => ({ words, colour, half: H[k], likely: [H[k], H[k]] }));
  rowsOf(box, alt, rows, { first: 4, x: [0, 0.7], ticks: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), xlab: "error, as a share of the mean wind", tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: off by `, [pc(r.half)], " at an airport that had no say in the line."] });
}

// ---- many days
function many(box, alt) {
  const x = D.many.era.days, y = (n) => D.many[n].off;
  curves(box, alt, { x, log: true, first: 4, ticks: [1, 2, 4, 8, 16, 32, 64].map((v) => [v, String(v)]), xlab: "days in the mean", ylab: "error of a place's mean wind", y: [0, 1.15], rows: shareRows, lines: () => [{ y: y("era"), colour: "f4", dots: true }, { y: y("fine"), colour: "f1", dots: true }, { y: x.map((n) => y("era")[2] * Math.sqrt(4 / n)).map((v, i) => (i < 2 ? null : v)), colour: "muted", dash: true }], keys: [["f4", "ERA5"], ["f1", "HRRR"], ["muted", "if the errors were new every day"]], tell: (i) => [`The mean of ${x[i]} ${x[i] > 1 ? "days" : "day"} is off by `, [pc(y("era")[i], 0)], ` with ERA5 and by ${pc(y("fine")[i], 0)} with HRRR.`] });
}

const FIGURES = { map, off, follow, gap, bar, leak, helps, many };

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
