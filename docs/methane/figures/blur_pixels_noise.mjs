// The figures of 'ftm_blur_pixels_noise.md': written by geobench's reports/ftm-instrument/draw.py.
const DATA = JSON.parse(`{"ground":"yMrIyc3JyMfHycjIycvP0c3IyMfHy8vMzc/OzMC0tKuanbPCyMzKx8DAv8PEwcG+vsG/vrq8w8PCw8XEycnLzMrHysrKzMvJyszQz8jGx8fO0s7N0dXWyr22sqibn7C7wcHBwsHAwMTFwsC9vcXCvrq8wMLDwL7AyMrMy8jJzM7OzsvLysvLy8rKy8rQz8zR19rYy7u0raWgp7O1s7jCwsLBwcXIxsG+v8W/u7q7vcHEx8nJyczLyMfJzNDQzMrKysvKyM3S1dDJw8PP29jQv7OvqZqTpLi4rb3Gw8DBw8fJx8HAwcK9uru6u77AwsfKy8vIxsfIzdLNysnNzs3KyczPzcS+vcHP2dLMt6qqpZiUqr26tMTJxMDBxMnJxb7DxMG/u7q4u7+/v8PHzMrHxsjJzdHP0dHQ0NHOy8vJwbq/xszW1MrLwrqwpZqXt8O0t8bLxMHBxMnGvr7GxsLAu7m6v8TBwMPDzMrHxsnNz9DS1NfT0tLPzczIw8jQ1dfWyMbJx8O5usC1w720usPGxMPCxMfCur7ExcK8urq7v8PCxcPBzsvHx8vQ0M/V2tbY2dvZ1dPNzdLX2d3Tw8fNxsTHyMnMxLW1vsLDxMPExsS9vMDExL66ury9vsPEyMfI08vHyczP0M7R19nc3tzc3drX1NXW297SyMvPx8jPw7a9u7e3t8PFw8PGyMG8vsPCwb69vb6/wMTGx8vK083KzMzNz9DQ0tjf5OPg4N3b29jQy83LztDIwr+/v7/AvbiurcLHxcbIx768v8TCwcC/v8DBwcPExcjMzs3Oz8zLzdHRztXg4t3h5uHh4NfMw7/Cys3Ew8C7usbLwby4uMTHx8fJwbu9vsDBwcC/wMHDxcTExcbHz83Q083IzM7Pz9nf4Nzg3NLf39LHwsK/w8PExsK9vcDCv7/Bw8XHx8fFvrm8vcDAwb/AwsPDxMTExcXC0tHQz83LzMvN0dnd1tjc1M3d2c3HxsnFv73BxcG/wcHBwcDAxMbExMbBvLy9vb/AwL/CxcXDw8HDxsXC1dTTztDT09LT0tnZztTa1NLi3M/Iys3KwLrBxsXDwL7Bv8DBxsjEwsO/vby7vsDAv8HCxcbGxsLEycjE2tjc1NbY2dbV1dvWzdjd1tnj2tDPzsvJxb2/xcTEwsHCv7/BxMbFwr+9vLq7vsC/wMHCw8TGxcLFysjE2uDg1dvZ0tLW2NzRztvh3Nzc0s/PzsjDw8jCwsLAxcbAvr/CxsfHwLq6ubq8v76/v8HBwsPDwcLGyMXC1N3T0dza1dfc29/Q0dff29ra1M7Oz8nHy9DKvbi9xcC9v8HGyMnHvrm8urq7vb6+v8DCw8PDwcLFxMHC0dTN1N7c2t/h4d7T19re1trc08zQz8fEysvLysPHy8O7vMHFyMfBu7y9vbu7vb2+vsDCwcHCw8PEwcDB09PO2d/a2t/e2NbY4OHe1t7Z0NDSzMXExcXHzM3Jy8vAur7Ex8S6ury9vry8vry9vsDBwMDBw8TDv7/B1dPP2N7c2t7b0tLY3eDd2tvU09POyMXExMXM0tDBv8bHwb/CxMG7vLy8vr29vL2+wMHBv8DAwcLBwMPD1tDP1trX2OPe0s7N3ePa19ra2tXNyMXFxszU0sy+u7/GycfCv76/wb69vb29vb/BwsPCwMDAwcHAwMLC1NTT1c/N2uja1M3I4+fW0t7i29PLx8bGydTYzsO8wcPHys/Mwb6+vb6/v768vL7BxMXCwcDAwsHAvbu/1tvc2tHT4+nZ1M3R6eHPzNvc2NLKxsXGydjbz8K9wcXJx83LxMG9vL7Awb69vb/DxcXEwsHBwcC+vLnA0Nfc39vc4+Xd187a6dfJzdzf2NDHwsbGyNnbzcK/v8LHysvFxcTCwsC/wsG/wcHDxMTDwb/AwMDAwMDDzMrR3+DRy9PY1M7f4c/HzNvi1szMzszHx9XTxsHAwMPHy8fDyMTDw8LBwcTDx8TCw8PDwcDAwMHAwcXFzcXK28+1q7HDw8nh4tHLz9vd0cvQ0s3Ix8/Kwr+/w8TDw7/AxcTBwcLBxMbFyMjHxMLBwsLBwcLCw8bG0MfExr+3uLrAwcfb4NbQ097b1NLPzcvJyMnDvr/AxMS/u7vAwsTIw8LBwsPDx8fHxsLCwsLBwcLExcXEy8W6x8/R1tbT1NXc3tPS1tjV1dfRzcrKysjCvr2/wcC9vcDExcXFwb+8v8LExMTDxMPDwsHBwMHDxMPCurzH2dXT19rY3OPm3tLX29TP1tnRzs3Ny8fCvbu8vsC/wMLDxMLCwsPGxsjJxcPCwMLDxMLBwcLDxMPDsbjN29LT2d/e1d7h1NLZ2NLT29rQz9LTzsnBv76+wsK+vsHCwsPFyMfJysrIwsLCwL/Cw8PCwcHDxsTDxdLd18/S19nX09LMx9XU0NTd4trPz9bWzsvEwMHCw769vsHEw8HBwsTJyMXCwcDCwsLCw8LDxMPDxMXFy9Hb1c3Ftrq+zt/a097Wz9nl4tnR09XSzsvDv8HExL69vr/Bv7y7vcDDxcXDwcDCw8TEw8HCxMTDwsXHw8bX2tLUysC/yeTm4Ong19/i2tjZ29fPzMfBwMLDwLy/v8C/vry9wMTHx8XCwsPFx8bEwsLDwcLEw8THyMfX29LIycvK09/b3eXf4OPf2Nfg4NfPycTAwcTBvr7AwMDAwMHEyMrKx8PFxsfHxsbGxcPExMTFxcfKytHXy7mzu8PEx9bZ3N/Z3eTg2Nfd1dDQysXCwsW/wsXGxsbHyMfIycnFxsjKzMvLzM3KysrJysvLycvMy9fUy8TDz8u5vNXX3+Tc0drd29va08/NzM3Lx8bAys/My87MysvLxsHAxMfJzcvJycvJyMbGx8fGx8nG2dPP0M/V172tw9TU3NLEvtPh2trY0s/Oy8jIx8PCx8jHxcXDwsLBvru9v77BxsXGxsXGw8LBwsLEw8PB2crIxr/QvJabuMva17yvvdni19XNy9DNx8LDwcHGxcG/vr29vr2+vL3Bv7rAwsDCxcXHxMHCw8PEwsPD1srIxrbHsZearcbX0sTDzdja1tHNzNHLxcPCvsDDwsDBwr++vr7Av77Av8DDxMLBwsTGxcPFx8rJxMXH2s3NwbK/tLC/x9HW3tvQ0Nnc1s/T2tbNxcPAvcDBv8DBwcHAv769vsDBwMTFw8PBwcTJyMjKycrIv73D","shape":[40,60],"camera":{"step":5.0,"leak":1000.0,"wind":3.0,"plume":{"reference_width":76.0,"width_exponent":0.92,"reference_distance":1000.0},"source":[400.0,200.0],"blur":30.0,"pixel":25.0},"noise":20.46153846153846,"column":0.010426,"ppb":1900.0,"loss":0.1,"published":{"half":94.6,"spread":0.37362346474390884},"steps":{"truth":{"peak":1687.38,"kilos":92.5926},"blur":{"peak":495.442,"kilos":92.5926},"pixels":{"peak":315.583,"kilos":92.5926},"formula":674.951},"blurs":[{"blur":0,"peak":674.951,"kilos":425.923},{"blur":10,"peak":655.478,"kilos":425.923},{"blur":20,"peak":554.238,"kilos":425.923},{"blur":30,"peak":438.467,"kilos":425.923},{"blur":40,"peak":348.077,"kilos":425.923},{"blur":60,"peak":245.021,"kilos":425.923},{"blur":80,"peak":187.209,"kilos":425.923},{"blur":120,"peak":126.505,"kilos":425.923}],"sizes":[{"side":10,"formula":1687.38,"sharp":1687.38,"best":494.42,"photons":{"noise":51.1538,"best":9.66535,"whole":126.459},"read":{"noise":137.736,"best":3.58962,"whole":46.9656}},{"side":15,"formula":1124.92,"sharp":1124.92,"best":479.542,"photons":{"noise":34.1026,"best":14.0618,"whole":125.977},"read":{"noise":66.2835,"best":7.23471,"whole":64.8147}},{"side":20,"formula":843.688,"sharp":843.688,"best":459.16,"photons":{"noise":25.5769,"best":17.9521,"whole":125.377},"read":{"noise":40.9431,"best":11.2146,"whole":78.3221}},{"side":25,"formula":674.951,"sharp":674.951,"best":438.467,"photons":{"noise":20.4615,"best":21.4288,"whole":124.882},"read":{"noise":28.937,"best":15.1525,"whole":88.3047}},{"side":30,"formula":562.459,"sharp":562.459,"best":411.568,"photons":{"noise":17.0513,"best":24.1371,"whole":124.465},"read":{"noise":22.1958,"best":18.5426,"whole":95.6167}},{"side":40,"formula":421.844,"sharp":421.844,"best":357.017,"photons":{"noise":12.7885,"best":27.9171,"whole":123.721},"read":{"noise":15.0808,"best":23.6737,"whole":104.915}},{"side":50,"formula":337.475,"sharp":337.475,"best":308.037,"photons":{"noise":10.2308,"best":30.1089,"whole":122.704},"read":{"noise":11.4383,"best":26.9302,"whole":109.749}},{"side":60,"formula":281.229,"sharp":281.229,"best":267.132,"photons":{"noise":8.52564,"best":31.3327,"whole":121.371},"read":{"noise":9.23611,"best":28.9225,"whole":112.035}},{"side":80,"formula":210.922,"sharp":210.922,"best":207.05,"photons":{"noise":6.39423,"best":32.3808,"whole":118.256},"read":{"noise":6.69918,"best":30.9068,"whole":112.873}},{"side":100,"formula":168.738,"sharp":168.738,"best":167.37,"photons":{"noise":5.11538,"best":32.7189,"whole":115.103},"read":{"noise":5.27282,"best":31.742,"whole":111.667}},{"side":120,"formula":140.615,"sharp":140.615,"best":140.012,"photons":{"noise":4.26282,"best":32.8448,"whole":112.137},"read":{"noise":4.35435,"best":32.1544,"whole":109.78}},{"side":160,"formula":105.461,"sharp":105.461,"best":105.275,"photons":{"noise":3.19712,"best":32.928,"whole":106.793},"read":{"noise":3.23591,"best":32.5332,"whole":105.512}},{"side":200,"formula":84.3688,"sharp":84.3688,"best":84.2851,"photons":{"noise":2.55769,"best":32.9536,"whole":102.06},"read":{"noise":2.5776,"best":32.6991,"whole":101.272}}],"places":{"low":330.237,"high":438.239,"mean":393.224,"map":[[333.922,331.969,332.809,333.736,330.237,330.866,331.385,332.008,332.272,332.913,333.577,333.192],[364.457,362.212,362.648,363.02,360.233,361.089,361.808,362.598,362.984,363.696,364.362,363.896],[392.698,390.415,391.376,392.479,386.228,387.492,388.309,389.378,389.988,391.001,392.023,391.702],[414.96,412.817,413.9,414.953,408.804,409.793,409.417,410.698,411.515,412.739,413.934,413.821],[429.474,427.184,428.047,428.833,422.323,422.898,423.916,425.277,426.152,427.403,428.593,428.431],[438.041,435.853,437.066,438.239,431.782,432.871,431.525,433.007,433.993,435.401,436.771,436.748],[438.041,435.853,437.066,438.239,431.782,432.871,431.525,433.007,433.993,435.401,436.771,436.748],[429.474,427.184,428.047,428.833,422.323,422.898,423.916,425.277,426.152,427.403,428.593,428.431],[414.96,412.817,413.9,414.953,408.804,409.793,409.417,410.698,411.515,412.739,413.934,413.821],[392.698,390.415,391.376,392.479,386.228,387.492,388.309,389.378,389.988,391.001,392.023,391.702],[364.457,362.212,362.648,363.02,360.233,361.089,361.808,362.598,362.984,363.696,364.362,363.896],[333.922,331.969,332.809,333.736,330.237,330.866,331.385,332.008,332.272,332.913,333.577,333.192]]},"releases":{"rates":[20.0,22.8706,26.1532,29.907,34.1995,39.1082,44.7214,51.1402,58.4804,66.874,76.4724,87.4485,100.0,114.353,130.766,149.535,170.998,195.541,223.607,255.701,292.402,334.37,382.362,437.243,500.0],"found":{"best":[0.005,0.0075,0.0075,0.0025,0.0,0.01,0.01,0.01,0.015,0.015,0.025,0.035,0.075,0.0875,0.1575,0.305,0.565,0.785,0.9525,1.0,1.0,1.0,1.0,1.0,1.0],"whole":[0.225,0.2975,0.4125,0.605,0.705,0.8425,0.9125,0.9725,0.9975,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]},"line":{"best":4.41132,"whole":2.43816},"half_best":164.262,"spread_best":0.220085,"half_whole":27.5402,"spread_whole":0.363601}}`);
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

// ---- tutorial 10.2: a plume over a desert, and what a camera makes of it
const C = DATA.camera, NY = (DATA.shape[0] * 20) / C.step, NX = (DATA.shape[1] * 20) / C.step, GROUND = Float32Array.from(unpack(DATA.ground, Uint8Array), (v) => v / 200), ppb = (v) => `${v < 10 ? num(v, 1) : count(+v.toPrecision(3))} ppb`, rateOf = (v) => `${count(+v.toPrecision(2))} kg/h`;

// ---- the picture, live: plume, blur, pixels, noise
function plumeOf(rate) { const out = new Float32Array(NX * NY), P = C.plume, g = C.step; for (let i = 0; i < NX; i++) { const d = (i + 0.5) * g - C.source[1]; if (d <= 0) continue; const w = P.reference_width * (d / P.reference_distance) ** P.width_exponent * Math.SQRT2; for (let j = 0; j < NY; j++) { const c = (j + 0.5) * g - C.source[0]; out[j * NX + i] = (((rate / 3600 / C.wind) * (erf((c + g / 2) / w) - erf((c - g / 2) / w))) / (2 * g) / DATA.column) * DATA.ppb; } } return out; }
function blurOf(a, wide) { if (wide < C.step / 2) return a; const s = wide / C.step / 2.3548, r = Math.ceil(3.6 * s), k = range(-r, r, 1).map((n) => Math.exp(-0.5 * (n / s) ** 2)), sum = k.reduce((p, q) => p + q, 0), one = (b, across) => { const o = new Float32Array(b.length); for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { let v = 0; for (let n = -r; n <= r; n++) v += k[n + r] * (across ? b[j * NX + clamp(i + n, 0, NX - 1)] : b[clamp(j + n, 0, NY - 1) * NX + i]); o[j * NX + i] = v / sum; } return o; }; return one(one(a, true), false); }
function pixelsOf(a, side) { const f = Math.round(side / C.step), nx = Math.floor(NX / f), ny = Math.floor(NY / f), o = new Float32Array(nx * ny); for (let j = 0; j < ny * f; j++) for (let i = 0; i < nx * f; i++) o[Math.floor(j / f) * nx + Math.floor(i / f)] += a[j * NX + i] / f / f; return { a: o, nx, ny, side: f * C.step }; }
function chain(box, alt) {
  const SIDES = range(2, 40, 1).filter((f) => NX % f === 0 && NY % f === 0).map((f) => f * C.step); // the pixels that fill the picture without a rest
  const STEPS = [["0", "The truth"], ["1", "+ blur"], ["2", "+ pixels"], ["3", "+ noise"]], full = new Float32Array(NX * NY); for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) full[j * NX + i] = GROUND[Math.floor((j * C.step) / 20) * DATA.shape[1] + Math.floor((i * C.step) / 20)]; let k = 3, out, now;
  const show = choose(box, STEPS, "3", (v) => { k = +v; go(); }), tools = make("div", box, "tools"), rate = slider(tools, "Leak", 1.3, 4, 0.05, Math.log10(C.leak), (v) => rateOf(10 ** v)), wide = slider(tools, "Blur", 0, 120, 10, C.blur, (v) => `${v} m`), side = slider(tools, "Pixel", 0, SIDES.length - 1, 1, SIDES.indexOf(C.pixel), (v) => `${SIDES[v]} m`), one = make("div", box, "say"); one.textContent = "What the camera records: light"; const top = make("canvas", box), two = make("div", box, "say"); two.textContent = "What we work out from it: extra methane"; const low = make("canvas", box);
  top.setAttribute("role", "img"); top.setAttribute("aria-label", "The desert in the light of one band. The plume can't be seen"); low.setAttribute("role", "img"); low.setAttribute("aria-label", alt); for (const c of [top, low]) Object.assign(c.style, { width: "100%", imageRendering: "pixelated", display: "block" });
  const paint = (c, q, colour) => { c.width = q.nx; c.height = q.ny; const g = c.getContext("2d"), m = g.createImageData(q.nx, q.ny); q.a.forEach((v, n) => { const [r, gg, b] = colour(v); m.data.set([r, gg, b, 255], 4 * n); }); g.putImageData(m, 0, 0); };
  const go = () => { for (const d of [rate, wide, side]) d.put(); if (!out) return; const stage = (a) => { const b = k > 0 ? blurOf(a, wide.value) : a; return k > 1 ? pixelsOf(b, SIDES[side.value]) : { a: b, nx: NX, ny: NY, side: C.step }; }, X = plumeOf(10 ** rate.value), g = stage(full.map((v, n) => v * Math.exp((-DATA.loss * X[n]) / DATA.ppb))); now = stage(X); if (k > 0) { const beside = stage(full).a; now.a = now.a.map((_, n) => (-Math.log(g.a[n] / beside[n]) * DATA.ppb) / DATA.loss); } /* worked out from the light, with the colour beside it */ const peak = now.a.reduce((a, v) => Math.max(a, v), 0), kilos = ((now.a.reduce((a, v) => a + v, 0) * now.side ** 2) / DATA.ppb) * DATA.column, sd = DATA.noise * (C.pixel / now.side), rand = normals(7); if (k > 2) now.a = now.a.map((v) => v + sd * rand()); paint(top, g, (v) => { const q = clamp((v - 0.7) / 0.5, 0, 1); return [60 + 190 * q, 50 + 175 * q, 40 + 140 * q]; }); const dark = document.documentElement.classList.contains("dark"), P = dark ? [18, 33, 42] : [228, 236, 239], hot = [235, 104, 52], cold = [42, 120, 214], scale = k > 2 ? 5 * sd : 300; paint(low, now, (v) => { const t = clamp(Math.abs(v) / scale, 0, 1), H = v < 0 ? cold : hot; return P.map((p, n) => p + (H[n] - p) * t); }); say(out, "Best pixel ", [ppb(peak)], `, all together `, [`${num(kilos, kilos < 10 ? 1 : 0)} kg`], " of extra methane", k > 2 ? `. The noise of a pixel is ${ppb(sd)}, so the best one stands ${num(peak / sd, 1)} times above it.` : "."); };
  key(box, [["f1", "more methane", "band"], ["f4", "less", "band"]]); out = quiet(box); for (const d of [rate, wide, side]) d.input.oninput = go; new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] }); show();
}

// ---- the peak and the sum against the blur
function blurs(box, alt) {
  const B = DATA.blurs, xs = B.map((q) => q.blur), a = B.map((q) => q.peak / B[0].peak), b = B.map((q) => q.kilos / B[0].kilos); let i = 3, f;
  const p = plot(box, alt, (W) => { const H = 230; f = frame(W, H, [0, 122], [0, 1.12], { yticks: [], left: 44, xticks: [0, 30, 60, 90, 120].map((v) => [v, v]), x: "width of the blur, m", y: "share of what it is without blur" }); return [H, f.s + [0, 0.5, 1].map((v) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, pc(v), "end")).join("") + upright(f, H, f.X(xs[i])) + line(path(xs.map(f.X), b.map(f.Y)), "f3", 2.6) + line(path(xs.map(f.X), a.map(f.Y)), "f1", 2.6) + xs.map((x, n) => dot(f.X(x), f.Y(a[n]), "f1", n === i ? 6 : 3.4) + dot(f.X(x), f.Y(b[n]), "f3", n === i ? 6 : 3.4)).join("")]; });
  key(box, [["f3", "the sum over all pixels"], ["f1", "the best pixel"]]); const out = quiet(box), go = () => { p.redraw(); say(out, xs[i] ? `A blur of ${xs[i]} m: the best pixel gets ` : "No blur: the best pixel gets ", [ppb(B[i].peak)], ", and the sum is ", [`${count(B[i].kilos)} kg`], "."); };
  hover(p.svg, (x) => { i = nearest(xs, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, xs.length - 1); go(); }); go();
}

// ---- where the leak sits inside its pixel
function places(box, alt) {
  const M = DATA.places.map, n = M.length, lo = DATA.places.low, hi = DATA.places.high; let i = Math.floor(n / 2), j = 0, S = 0;
  const p = plot(box, alt, (W) => { S = Math.min(W - 40, 270); const w = S / n, L = (W - S) / 2; return [S + 40, M.map((row, a) => row.map((v, b) => `<rect x="${(L + b * w).toFixed(1)}" y="${(6 + a * w).toFixed(1)}" width="${(w + 0.3).toFixed(1)}" height="${(w + 0.3).toFixed(1)}" fill="${mix("f1", 0.12 + (0.88 * (v - lo)) / (hi - lo))}"/>`).join("")).join("") + `<rect x="${L}" y="6" width="${S}" height="${S}" fill="none" stroke="var(--ink)" stroke-width="1.5"/>` + `<circle cx="${L + (j + 0.5) * w}" cy="${6 + (i + 0.5) * w}" r="7" fill="none" stroke="var(--ink)" stroke-width="2.4"/>` + text(W / 2, S + 24, `one pixel, ${C.pixel} m wide; the wind blows to the right`)]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, "With the leak at this place, the best pixel of the picture gets ", [ppb(M[i][j])], `. Over all places it's ${ppb(lo)} to ${ppb(hi)}, for the same leak.`); }, spot = (x, y) => { const W = p.svg.clientWidth, w = S / n; j = clamp(Math.floor((x - (W - S) / 2) / w), 0, n - 1); i = clamp(Math.floor((y - 6) / w), 0, n - 1); go(); };
  hover(p.svg, spot, () => {}); arrows(p.svg, (d) => { j = (j + d + n) % n; go(); }); go();
}

// ---- signal over noise against the size of a pixel
function sizes(box, alt) {
  const T = DATA.sizes, xs = T.map((q) => lg(q.side)); let kind = "photons", i = 3, f, p, out;
  const show = choose(box, [["photons", "Only the noise of light"], ["read", "Plus the electronics"]], kind, (v) => { kind = v; go(); }), go = () => { if (!out) return; p.redraw(); const q = T[i]; say(out, `Pixels of ${q.side} m: the best one stands `, [`${num(q[kind].best, 0)} times`], " above the noise, the whole plume ", [`${num(q[kind].whole, 0)} times`], `. One pixel gets ${ppb(q.best)}, with a noise of ${ppb(q[kind].noise)}.`); };
  p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, [1, 2.31], [0, 160], { yticks: [0, 50, 100, 150], left: 40, xticks: [10, 20, 50, 100, 200].map((v) => [lg(v), v]), x: "pixel, m, log scale", y: "signal over noise" }); const L = (get, c) => line(path(xs.map(f.X), T.map((q) => f.Y(get(q)))), c, 2.6) + T.map((q, n) => dot(f.X(xs[n]), f.Y(get(q)), c, n === i ? 6 : 3.2)).join(""); return [H, f.s + upright(f, H, f.X(xs[i])) + L((q) => q[kind].whole, "f3") + L((q) => q[kind].best, "f1")]; });
  key(box, [["f3", "the whole plume"], ["f1", "the best pixel"]]); out = quiet(box); hover(p.svg, (x) => { i = nearest(xs, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, T.length - 1); go(); }); show();
}

// ---- the share of leaks that are seen
function releases(box, alt) {
  const R = DATA.releases, xs = R.rates.map(lg), pub = (q) => (1 + erf(Math.log(q / DATA.published.half) / DATA.published.spread / Math.SQRT2)) / 2; let i = nearest(xs, 2), f;
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, [lg(20), lg(500)], [0, 1.03], { yticks: [], left: 40, xticks: [20, 50, 100, 200, 500].map((v) => [lg(v), v]), x: "leak, kg/h, log scale", y: "share that is seen" }); return [H, f.s + [0, 0.5, 1].map((v) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, pc(v), "end")).join("") + upright(f, H, f.X(xs[i])) + line(path(xs.map(f.X), R.rates.map((q) => f.Y(pub(q)))), "ink", 2.4, 'stroke-dasharray="6 4"') + line(path(xs.map(f.X), R.found.best.map(f.Y)), "f1", 2.6) + line(path(xs.map(f.X), R.found.whole.map(f.Y)), "f3", 2.6)]; });
  key(box, [["f3", "place and wind are known: weigh the whole plume"], ["ink", "GHGSat's releases (dashed)"], ["f1", "nothing is known: look for one bright pixel"]]); const out = quiet(box), go = () => { p.redraw(); say(out, `A leak of ${rateOf(R.rates[i])} is seen in `, [pc(R.found.whole[i])], " of the pictures by the whole plume, and in ", [pc(R.found.best[i])], ` by its best pixel. GHGSat's own curve says ${pc(pub(R.rates[i]))}.`); };
  hover(p.svg, (x) => { i = nearest(xs, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, xs.length - 1); go(); }); go();
}

const FIGURES = { chain, blurs, places, sizes, releases };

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
