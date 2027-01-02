// The figures of 'ftm_between_passes.md': written by geobench's reports/ftm-memory/draw.py.
const DATA = JSON.parse(`{"looks":{"days":[0.0,2.966,13.0,19.0,25.0,25.99,32.0,38.0,63.99,151.0,152.0,158.0,170.0,173.0,174.0,176.0,183.0,183.0,209.0,217.0,218.0,235.0,251.0,252.0,288.0,305.0,305.0,321.0,329.0,330.0,353.0,356.0,363.0,365.0,377.0,382.0,397.0,422.0,428.0,452.9,460.0,462.1,470.1,470.1,476.0,478.1,484.0,491.1,497.1,499.1,505.1,507.0,515.1,517.0,526.1,539.1,542.1,544.1,545.0,565.0,567.1,570.1,595.1,599.1,601.1,604.0,607.1],"rate":[42.94,18.16,26.03,15.85,20.68,25.13,9.688,20.79,31.5,17.3,18.14,20.64,13.48,10.23,23.13,13.79,17.49,19.58,19.61,20.99,11.22,16.28,19.52,15.58,14.33,24.08,12.86,20.71,15.64,39.14,27.61,17.92,23.98,22.19,13.17,19.72,16.61,36.24,29.27,26.23,23.54,38.04,33.8,40.95,53.61,17.08,77.03,28.37,14.61,15.09,14.04,44.12,23.65,26.42,13.45,10.48,9.898,13.64,17.08,25.22,23.87,19.39,8.644,11.12,16.99,14.23,12.07],"error":[0.5223,0.3233,0.4083,0.3353,0.3104,0.3641,0.4461,0.3334,0.3936,0.2908,0.3392,0.3079,0.2394,0.8326,0.4153,0.3452,0.3822,0.4223,0.3126,0.4228,0.5275,0.3149,0.368,0.3179,0.3395,0.342,0.3636,0.2971,0.2649,0.6462,0.3638,0.5643,0.386,0.2579,0.312,0.4548,0.3011,0.5858,0.3325,0.2718,0.349,0.307,0.3887,0.37,0.3554,0.2516,0.5356,0.214,0.3098,0.3242,0.5364,0.2845,0.3709,0.3313,0.4085,0.3604,0.3917,0.2576,0.2252,0.4565,0.2553,0.2799,0.4801,0.4379,0.3587,0.2981,0.3666],"first":"2021-04-16"},"grid":[0.5,0.7071,1.0,1.414,2.0,2.828,4.0,5.657,8.0,11.31,16.0,22.63,32.0,45.25,64.0,90.51,128.0,181.0,256.0,362.0,512.0],"fit":{"best":{"last":45.25,"spread":0.2378,"fault":0.8909},"ends":{"last":[5.657,64.0,512.0],"spread":[0.1,0.2378,0.4757],"fault":[0.7937,1.0,1.122]},"by_last":[0.002993,0.003083,0.003306,0.003778,0.004734,0.006654,0.01041,0.01727,0.02842,0.04396,0.0623,0.08053,0.09513,0.1028,0.102,0.09456,0.08404,0.07382,0.06554,0.05945,0.0552],"gain":4.29},"common":{"best":{"last":64.0,"spread":0.2,"fault":1.0},"ends":{"last":[22.63,90.51,512.0],"spread":[0.1414,0.2378,0.3364],"fault":[1.0,1.0,1.122]},"by_last":[0.0001791,0.000216,0.0002818,0.0004048,0.0006583,0.001205,0.002271,0.004,0.00671,0.01174,0.02224,0.04305,0.07599,0.1112,0.1317,0.1319,0.1194,0.1033,0.08864,0.07693,0.0681],"sites":23,"looks":472},"curve":{"days":[0.0,3.0,6.0,9.0,12.0,15.0,18.0,21.0,24.0,27.0,30.0,33.0,36.0,39.0,42.0,45.0,48.0,51.0,54.0,57.0,60.0,63.0,66.0,69.0,72.0,75.0,78.0,81.0,84.0,87.0,90.0,93.0,96.0,99.0,102.0,105.0,108.0,111.0,114.0,117.0,120.0,123.0,126.0,129.0,132.0,135.0,138.0,141.0,144.0,147.0,150.0,153.0,156.0,159.0,162.0,165.0,168.0,171.0,174.0,177.0,180.0,183.0,186.0,189.0,192.0,195.0,198.0,201.0,204.0,207.0,210.0,213.0,216.0,219.0,222.0,225.0,228.0,231.0,234.0,237.0,240.0,243.0,246.0,249.0,252.0,255.0,258.0,261.0,264.0,267.0,270.0,273.0,276.0,279.0,282.0,285.0,288.0,291.0,294.0,297.0,300.0,303.0,306.0,309.0,312.0,315.0,318.0,321.0,324.0,327.0,330.0,333.0,336.0,339.0,342.0,345.0,348.0,351.0,354.0,357.0,360.0,363.0,366.0,369.0,372.0,375.0,378.0,381.0,384.0,387.0,390.0,393.0,396.0,399.0,402.0,405.0,408.0,411.0,414.0,417.0,420.0,423.0,426.0,429.0,432.0,435.0,438.0,441.0,444.0,447.0,450.0,453.0,456.0,459.0,462.0,465.0,468.0,471.0,474.0,477.0,480.0,483.0,486.0,489.0,492.0,495.0,498.0,501.0,504.0,507.0,510.0,513.0,516.0,519.0,522.0,525.0,528.0,531.0,534.0,537.0,540.0,543.0,546.0,549.0,552.0,555.0,558.0,561.0,564.0,567.0,570.0,573.0,576.0,579.0,582.0,585.0,588.0,591.0,594.0,597.0,600.0,603.0,606.0],"low":[16.42,16.27,16.18,16.21,16.33,16.17,16.01,16.08,16.21,15.98,15.49,15.21,15.15,15.23,15.25,15.28,15.43,15.44,15.57,15.68,15.9,16.04,16.07,15.43,15.09,14.92,14.81,14.56,14.3,14.16,14.22,14.03,14.23,13.77,13.88,13.75,13.62,13.55,13.45,13.44,13.34,13.41,13.39,13.87,13.61,13.58,13.58,13.51,13.78,14.03,14.4,14.3,14.3,14.07,13.76,13.8,13.45,13.4,13.6,13.6,13.65,13.91,13.63,13.5,13.51,13.48,13.55,13.46,13.57,13.77,14.0,13.72,13.69,13.42,13.45,13.62,13.36,13.42,13.46,13.33,13.35,13.41,13.64,13.61,13.7,13.42,13.13,13.05,12.86,12.76,12.89,12.69,12.74,12.89,12.97,12.93,13.17,13.23,13.37,13.57,13.71,14.19,14.29,14.29,14.48,14.67,14.9,15.38,15.25,15.31,15.25,15.3,15.2,15.25,15.38,15.43,15.91,16.22,16.38,16.38,16.05,16.45,16.12,15.49,15.16,14.78,14.6,14.46,14.7,14.72,14.39,14.64,14.79,14.91,15.11,15.29,15.64,16.0,16.41,17.17,17.58,18.12,18.48,19.23,19.35,19.14,19.28,19.5,19.77,20.14,20.32,21.55,22.17,22.29,23.37,23.36,23.48,23.26,23.31,22.64,22.1,21.84,21.24,20.84,20.23,18.93,18.26,18.26,18.51,19.39,18.77,17.95,17.49,16.67,15.59,14.82,14.22,13.67,13.13,13.06,12.82,12.84,13.32,13.22,13.61,13.99,14.09,14.55,15.2,15.5,15.08,14.51,14.03,13.45,12.92,12.7,12.43,12.14,11.8,11.95,11.99,12.09,11.89],"middle":[21.4,20.97,20.79,20.66,20.66,20.49,20.04,19.88,19.87,19.66,19.32,19.28,19.57,19.63,19.87,20.11,20.48,20.67,20.9,21.38,21.62,21.9,21.82,21.67,21.47,21.13,21.08,20.97,20.73,20.49,20.43,20.44,20.22,20.1,19.8,19.67,19.65,19.44,19.47,19.31,19.36,19.1,18.98,18.79,18.71,18.57,18.36,18.36,18.42,18.09,17.92,17.92,17.92,17.69,17.43,17.01,16.67,16.44,16.69,16.82,16.99,17.43,17.47,17.3,17.47,17.62,17.7,17.78,17.84,17.85,17.94,17.9,17.73,17.62,17.68,17.62,17.59,17.55,17.35,17.34,17.38,17.36,17.44,17.31,17.26,17.27,17.42,17.36,17.37,17.42,17.44,17.36,17.46,17.35,17.4,17.31,17.3,17.39,17.47,17.74,17.84,18.12,18.16,18.36,18.44,18.66,18.85,19.08,18.99,19.02,19.25,19.5,19.7,19.78,20.02,20.22,20.26,20.52,20.62,20.65,20.5,20.54,20.22,19.74,19.29,18.8,18.54,18.82,18.93,19.09,19.2,19.31,19.34,19.55,19.99,20.69,21.19,21.79,22.53,23.11,23.52,23.93,24.46,24.74,25.02,25.34,25.53,25.6,25.82,25.94,26.21,26.65,27.2,27.56,28.59,28.86,28.92,28.87,28.36,27.27,26.66,26.82,26.19,25.47,24.43,23.13,22.12,22.42,22.95,23.76,23.04,22.37,21.61,20.73,19.71,18.7,18.02,17.29,16.79,16.12,15.65,15.66,16.09,16.49,16.91,17.35,17.79,18.35,18.84,19.2,18.87,18.34,17.95,17.37,16.97,16.62,16.19,15.74,15.22,15.03,14.95,15.01,15.02],"high":[28.45,27.26,27.05,26.87,26.51,25.75,25.18,24.63,24.79,24.46,24.52,24.32,25.12,25.61,26.09,27.01,27.75,28.15,28.84,29.21,29.39,29.06,29.66,29.43,29.9,29.84,29.42,29.9,29.53,29.63,29.63,29.78,29.36,29.66,29.65,29.36,28.88,28.65,28.49,27.96,27.41,27.61,27.22,27.3,27.1,26.86,25.71,24.93,24.35,23.67,22.89,22.37,22.41,22.08,21.56,21.25,20.4,19.96,20.16,20.53,21.16,21.8,22.03,22.63,23.08,23.12,23.29,23.5,23.13,23.13,22.94,23.17,22.82,22.64,22.92,22.56,22.72,22.74,22.23,22.34,22.23,22.55,22.36,22.37,21.93,22.74,22.57,22.88,22.76,22.88,22.95,23.34,23.3,23.08,22.86,22.46,22.69,22.65,23.04,23.33,23.3,23.15,23.4,23.25,23.49,23.87,23.75,23.84,23.74,23.82,23.65,24.85,25.78,26.32,26.54,27.06,26.74,26.5,26.61,25.83,25.51,25.42,24.85,24.68,24.62,23.91,23.61,24.09,24.91,24.95,25.45,25.58,25.14,25.75,26.76,27.84,28.94,29.41,30.15,30.99,31.7,32.28,32.71,33.23,33.81,34.31,34.58,34.01,34.28,33.93,33.36,33.52,34.2,34.33,34.87,35.37,36.09,35.69,34.94,33.17,32.77,32.84,32.01,30.88,29.65,28.21,26.98,27.74,28.02,29.33,28.6,27.67,26.83,26.26,24.82,23.86,22.68,21.97,21.29,20.03,19.34,18.84,19.64,20.63,21.24,22.09,22.43,23.13,23.73,23.42,23.43,23.4,22.86,22.63,21.95,21.57,21.08,20.69,19.56,19.19,18.8,18.66,18.72],"some":[[19.48,19.59,18.62,17.1,17.89,17.32,18.13,17.79,17.34,17.0,18.78,20.4,18.43,17.53,18.93,22.17,23.35,24.62,24.83,24.82,25.88,25.52,24.22,24.37,28.7,28.95,26.52,21.84,19.84,16.02,14.9,14.99,16.95,19.92,19.89,19.09,18.26,16.84,17.16,17.32,17.47,16.35,16.87,18.67,18.46,17.44,17.17,19.07,22.36,22.26,19.45,20.92,20.53,21.0,20.94,19.3,20.77,22.05,21.43,21.06,21.9,21.89,21.92,19.65,19.15,15.61,17.22,14.88,14.12,13.57,13.46,13.23,13.94,15.15,15.84,16.41,15.39,15.63,13.9,14.88,13.57,14.15,13.88,13.46,13.46,13.97,13.34,14.65,12.5,15.22,14.43,15.74,15.15,13.2,12.93,15.16,14.63,15.29,13.57,11.62,12.9,12.58,12.51,13.26,15.31,14.91,14.08,13.98,15.25,14.58,15.68,16.95,15.94,15.25,16.77,17.81,17.63,17.05,18.62,18.78,18.79,19.58,19.97,20.6,19.64,19.34,18.69,17.0,18.66,18.64,19.7,18.22,17.49,18.97,18.9,23.07,20.06,19.63,20.83,21.81,21.58,17.64,18.61,22.13,21.66,20.35,24.36,22.66,25.62,28.52,27.9,24.4,23.78,26.31,25.44,30.28,22.17,22.61,21.04,22.18,23.76,21.69,23.95,23.19,23.61,22.01,23.23,21.06,21.63,25.75,24.3,24.27,22.78,24.55,23.71,18.82,21.73,20.56,18.6,17.17,17.27,17.8,18.21,16.11,17.67,17.63,17.53,19.49,18.85,18.0,19.34,18.73,18.82,16.86,17.98,21.73,21.01,18.09,17.16,17.1,15.36,16.91,15.51],[22.78,20.6,20.99,20.29,17.02,17.21,15.97,14.69,15.65,17.18,17.03,15.02,15.72,19.49,16.66,18.85,18.74,17.53,18.49,18.86,20.05,21.92,24.16,24.69,21.52,21.67,20.38,20.02,22.64,21.28,23.53,22.37,22.81,24.48,20.81,21.3,19.6,19.81,21.18,16.97,19.36,21.43,20.64,18.46,17.99,20.18,18.55,17.83,20.15,20.27,19.28,20.09,21.71,18.09,18.38,17.3,16.59,15.12,16.01,15.2,14.38,12.72,12.43,11.41,12.13,11.35,10.92,12.64,14.18,14.02,13.13,13.02,15.74,17.63,18.5,15.78,17.33,17.12,19.55,17.85,21.47,21.79,21.85,21.93,18.55,17.27,19.61,20.16,20.91,18.72,20.54,21.12,20.53,21.09,19.91,17.93,17.73,16.19,16.89,17.03,14.13,15.61,15.77,15.41,17.76,16.69,17.88,19.89,18.64,17.03,17.89,17.44,16.41,18.42,20.54,22.11,23.98,25.35,24.99,20.91,22.3,21.17,17.08,18.64,20.9,19.31,20.05,21.04,21.67,20.66,19.35,21.21,23.0,26.91,29.5,26.34,26.41,26.22,27.12,23.55,21.48,20.04,21.74,23.53,25.13,23.29,24.62,24.92,26.37,27.78,31.37,31.4,34.35,33.2,35.62,33.5,29.46,27.86,24.0,24.45,27.24,27.93,30.04,28.16,23.26,17.93,17.83,20.55,23.48,25.73,23.74,23.2,22.29,22.7,25.12,26.53,23.11,22.87,20.38,18.62,18.44,16.88,17.95,17.98,18.08,18.36,16.52,20.41,22.74,24.52,24.32,24.33,23.76,22.66,22.98,22.98,19.88,18.52,19.25,19.97,17.94,16.48,15.81],[19.18,21.43,22.73,23.85,21.95,20.14,18.15,19.64,20.99,18.03,17.54,14.81,15.3,16.3,16.66,15.73,15.6,18.88,20.5,20.04,22.83,24.16,24.98,20.26,22.8,22.74,22.65,23.36,21.54,21.4,19.18,18.8,15.5,15.33,16.88,16.0,15.97,16.76,20.42,21.18,20.77,19.92,20.39,20.51,18.32,21.26,17.99,17.02,18.68,18.1,19.12,18.57,17.37,16.85,18.51,18.38,17.77,16.82,19.22,18.66,18.29,17.61,18.78,17.2,18.12,19.53,21.99,19.71,21.61,23.72,23.26,23.02,25.59,29.76,24.13,24.6,22.42,20.36,17.16,15.8,15.26,16.18,16.81,15.85,16.71,17.14,16.63,18.29,20.02,18.37,16.66,16.7,17.9,16.5,17.57,17.78,17.23,16.21,16.74,17.49,19.51,21.54,19.08,15.74,16.54,17.2,18.54,19.31,18.46,19.26,19.05,18.84,19.23,20.35,22.37,22.81,24.57,27.32,25.9,25.02,24.64,25.14,26.23,26.35,23.75,20.99,21.0,19.78,17.2,20.95,21.35,21.23,21.88,19.81,19.4,21.02,26.08,28.47,27.52,24.04,23.48,22.31,23.0,20.77,21.82,21.21,20.44,18.92,22.57,24.45,24.44,27.48,25.72,25.45,25.75,23.83,25.89,28.2,31.36,29.38,31.41,29.96,27.49,26.76,25.5,24.07,20.99,21.86,21.47,23.34,28.63,25.05,25.14,23.98,22.88,20.33,22.23,21.4,20.3,21.42,19.15,18.84,17.01,17.57,16.38,17.1,16.0,16.42,17.41,18.26,21.11,20.9,19.42,18.71,18.12,21.06,18.72,18.85,17.51,15.64,15.63,14.78,15.13]]},"year":{"curve":[18.55,19.96,21.72],"looks":22.0,"scatter":2.308},"ahead":{"days":[0.5,1.0,2.0,3.0,5.0,7.0,10.0,14.0,21.0,30.0,45.0,60.0,90.0,120.0,180.0],"error":0.3109,"usual":0.2378,"left":[0.1901,0.1913,0.1935,0.1956,0.1996,0.2031,0.2077,0.2129,0.2198,0.2259,0.2318,0.2347,0.237,0.2376,0.2378]},"rivals":{"score":{"filter":{"error":0.421,"log":-29.47,"held":0.8772,"looks":57},"last":{"error":0.4986,"log":-42.54,"held":0.8947,"looks":57},"mean":{"error":0.4459,"log":-36.47,"held":0.807,"looks":57}}},"few":[{"passes":6,"plan":"spread","held":{"scatter":0.825,"curve":0.9},"wide":{"scatter":0.4833,"curve":0.498}},{"passes":6,"plan":"bunch","held":{"scatter":0.6975,"curve":0.9025},"wide":{"scatter":0.4139,"curve":0.6672}},{"passes":12,"plan":"spread","held":{"scatter":0.8775,"curve":0.9025},"wide":{"scatter":0.3506,"curve":0.3403}},{"passes":12,"plan":"bunch","held":{"scatter":0.605,"curve":0.9025},"wide":{"scatter":0.3094,"curve":0.585}},{"passes":24,"plan":"spread","held":{"scatter":0.895,"curve":0.865},"wide":{"scatter":0.2647,"curve":0.2337}},{"passes":24,"plan":"bunch","held":{"scatter":0.4975,"curve":0.855},"wide":{"scatter":0.2405,"curve":0.5453}},{"passes":48,"plan":"spread","held":{"scatter":0.87,"curve":0.8825},"wide":{"scatter":0.1894,"curve":0.1602}},{"passes":48,"plan":"bunch","held":{"scatter":0.37,"curve":0.8875},"wide":{"scatter":0.1721,"curve":0.5176}}]}`);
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

// ---- tutorial 27.6: the emission between two passes
const D = DATA, L = D.looks, FIRST = since(L.first.replaceAll("-", "")), when = (d) => { const t = new Date((FIRST + d) * 864e5); return `${t.getUTCDate()} ${MONTHS[t.getUTCMonth()]} ${t.getUTCFullYear()}`; }, factor = (s) => Math.exp(1.645 * s), daysOf = (d) => (d < 1 ? "half a day" : some(num(d, 0) * 1, "day"));

// the curve through the looks
function curve(box, alt) {
  const C = D.curve, names = ["the range", "three that fit"]; let w = 0, go = () => {}; const tools = make("div", box, "tools"), y = (v) => lg(clamp(v, 5, 120)), cols = ["f1", "f2", "f3"]; pick(tools, names, 0, (k) => { w = k; go(); });
  go = curves(box, alt, { x: C.days, first: 160, ticks: monthTicks(FIRST, FIRST + C.days.at(-1), 1).map(([v, m]) => [v - FIRST, m]).filter((_, k) => k % 4 === 0), xlab: "2021 to 2022", ylab: "t/h from the landfill", y: [lg(6), lg(110)], rows: [10, 20, 50, 100].map((v) => [lg(v), String(v)]), lines: () => (w ? C.some.map((s, k) => ({ y: s.map(y), colour: cols[k], width: 1.5 })) : [{ y: C.middle.map(y), lo: C.low.map(y), hi: C.high.map(y), colour: "f1" }]), more: (f) => L.days.map((d, k) => `<line x1="${f.X(d)}" x2="${f.X(d)}" y1="${f.Y(y(L.rate[k] / factor(L.error[k])))}" y2="${f.Y(y(L.rate[k] * factor(L.error[k])))}" stroke="var(--f4)" opacity="0.35"/>` + dot(f.X(d), f.Y(y(L.rate[k])), "f4", 3)).join(""), keys: [["f4", "each look, with its error", "dot"], ["f1", "the emission between them"]], tell: (i) => [`${when(C.days[i])}: `, [`${num(C.middle[i], 0)} t/h`], ` (${num(C.low[i], 0)} to ${num(C.high[i], 0)}).`] });
}

// how soon a look is old
function ahead(box, alt) {
  const A = D.ahead, up = (s) => factor(s) - 1; curves(box, alt, { x: A.days, log: true, first: 5, ticks: [[1, "1 day"], [7, "a week"], [30, "30"], [90, "90"]], xlab: "days since the last pass", ylab: "how far off the emission may be (90 %)", y: [0, 0.72], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, `± ${pc(v, 0)}`]), lines: () => [{ y: A.left.map(up), colour: "f1", dots: true }, { y: A.days.map(() => up(A.usual)), colour: "muted", dash: true }, { y: A.days.map(() => up(A.error)), colour: "f4", dash: true }], keys: [["f1", "after one look, if we know the mean"], ["muted", "without any look"], ["f4", "the look alone"]], tell: (i) => [`${daysOf(A.days[i])} after a look the emission is within a factor of `, [num(factor(A.left[i]), 2)], ` of the best guess. Without the look it's ${num(factor(A.usual), 2)}.`] });
}

// what the looks say about the memory
function memory(box, alt) {
  const G = D.grid, top = Math.max(...D.fit.by_last, ...D.common.by_last) * 1.15, r = (f) => `${num(f.ends.last[0], 0)} to ${num(f.ends.last[2], 0)}`; curves(box, alt, { x: G, log: true, first: 13, ticks: [[1, "1 day"], [7, "a week"], [30, "30"], [90, "90"], [365, "a year"]], xlab: "days that the emission remembers", ylab: "chance", y: [0, top], rows: [], lines: () => [{ y: D.fit.by_last, colour: "f4" }, { y: D.common.by_last, colour: "f1" }], keys: [["f4", `our landfill, ${L.days.length} looks`], ["f1", `${D.common.sites} others together, ${D.common.looks} looks`]], tell: (i) => [`${daysOf(G[i])}: ${pc(D.fit.by_last[i], 1)} from our landfill, `, [pc(D.common.by_last[i], 1)], ` from the others. Their ranges: ${r(D.fit)} days, and ${r(D.common)}. The grid ends at 512.`] });
}

// the mean of a year from a few passes
function few(box, alt) {
  const F = D.few, of = (plan) => F.filter((r) => r.plan === plan), names = ["spread over the year", "in two months"]; views(box, names, 1, ["spread", "bunch"].map((plan, j) => (host) => { const R = of(plan); barsOf(host, alt, () => [[R.map((r) => r.held.scatter), "f2"], [R.map((r) => r.held.curve), "f1"]], { ticks: R.map((r, k) => [k, String(r.passes)]), xlab: "looks at the landfill", ylab: "the range holds the year's true mean", top: 1.04, rows: shareRows, first: 3, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0.9)}" y2="${f.Y(0.9)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`, keys: [["f2", "from the scatter of the looks", "dot"], ["f1", "from the curve that forgets", "dot"], ["ink", "what it should be"]], tell: (i) => [`${R[i].passes} looks ${names[j]}: the scatter's range holds the truth in `, [pc(R[i].held.scatter, 0)], ` of the made years, and is ${pc(R[i].wide.scatter, 0)} of it wide. The curve's: `, [pc(R[i].held.curve, 0)], `, ${pc(R[i].wide.curve, 0)} wide.`] }); }));
}

const FIGURES = { curve, ahead, memory, few };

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
