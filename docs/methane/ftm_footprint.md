---
title: "24.1 · Run the air backwards"
subtitle: "Follow the methane · whose?"
short_title: "24.1 Footprints"
description: "Which ground does a pixel listen to? Release particles of air at the pixel, run the wind backwards, and count where they touch the ground. That map is called a footprint, and the rest of this chapter is built on it."
label: "ftm-footprint"
date: "2027-01-01"
keywords: ["methane", "footprint", "Lagrangian particles", "backward run", "source attribution"]
---

+++ {"part": "abstract"}

We've found gas and we've weighed it. Now somebody asks the awkward question: whose is it? The air above a pixel came from somewhere, and on its way it brushed over some ground. So we let it run backwards and write down where it touched. What you get is a map for one pixel, called its *footprint*: how much each patch of ground counts. One such run covers every site upwind, the ones on your list and the ones you've never heard of.

+++

(ftm-footprint-problem)=
## The problem

Up to now this series went one way: here's a leak, where does its gas go? This chapter goes the other way: here's the gas, where was the leak?

You know this trick from the sea. Somebody finds a drifting buoy, or a patch of oil, on a beach. Nobody starts by simulating every ship in the Atlantic. You take the beach, run the currents *backwards*, and see which waters it could have come from.

**Which ground does a pixel listen to, and how much does each patch of it count?**

### Running example: ten by ten kilometres of the Permian

For the whole chapter we stay in one square of the Permian basin, in Texas and New Mexico. It has 182 oil and gas sites: pads, tanks and plants. Their places are real, from an open map[^overture]. The detector of chapter 22 has looked at another corner of this basin, so here we take the open map, and ask the detector for help in [24.4](#ftm-nobody-step-4).

The leaks are simulated, because then we know who did it. A plume from the torn worlds of [19.5](#ftm-broken-plumes) starts at a site, and a satellite sees it in cells of 200 m with a noise of 93 mg/m². That's about EMIT's noise, averaged over the 11 pixels of a cell as if they had nothing to do with each other. Over patchy ground the real one is larger.

[^overture]: Places: © OpenStreetMap contributors, Overture Maps Foundation (release 2026-12-16). Sites that lie within 200 m of each other are one site here.

(ftm-footprint-idea)=
## The idea

**ELI5: toast.** You smell toast in a house with ten kitchens. You could walk to every kitchen and wave the smell towards your nose. Or you stand still, feel where the draught comes from, and follow it back. One walk instead of ten.

The gas above pixel $i$ is a sum over all the ground, and each patch $j$ has a weight:

$$
y_i = \sum_j H_{ij}\, q_j + \varepsilon_i
$$

$q_j$ is the leak of patch $j$ in kg/h, $y_i$ is the gas above the pixel in mg/m², and $\varepsilon_i$ is the noise. $H_{ij}$ is what one kg/h at $j$ adds to the pixel. A row of $\mathbf{H}$ is the footprint of one pixel. A *column* is the plume of one leak. Same table, read two ways.

So how do we get a row? We release particles at the pixel and count:

$$
H_{ij} \propto \frac{\text{time near the ground at } j}{\text{depth of that layer}}
$$

Air that never came near the ground at $j$ can't have picked up anything there. Air that lingered there picked up a lot.

:::{prf:algorithm} The footprint of a pixel
:label: ftm-footprint-alg

**Input:** the wind and the turbulence, a pixel, and a grid on the ground.

1. Release particles at the pixel, at all heights, and run time backwards ([Step 1](#ftm-footprint-step-1)).
2. Count the time that they spend near the ground in each cell, and turn it into mg/m² for a kg/h ([Step 2](#ftm-footprint-step-2)).
3. Use enough particles ([Step 3](#ftm-footprint-step-3)).
4. Check it against a run forwards ([Step 4](#ftm-footprint-step-4)).
5. Remember that a real plume is torn ([Step 5](#ftm-footprint-step-5)).
:::

(ftm-footprint-run)=
## Run it

(ftm-footprint-step-1)=
### Step 1: Ninety particles

A satellite looks through the whole column of air. So we release particles at all heights above the pixel, and not only at the ground. The wind is 3 m/s at 10 m and faster higher up. On top of it come the random kicks of a sunny afternoon.

::::{figure}
:label: fig-ftm-footprint-film

:::{anywidget} figures/footprint.mjs
:css: figures/start.css

{
  "figure": "film",
  "alt": "Ninety particles seen from the side. Backwards in time they drift away from the pixel against the wind. Those below 40 metres turn orange and leave a mark on the ground"
}
:::

Press play. Time runs backwards, so the air moves *against* the wind.
::::

After 18 minutes this air is about 4 km upwind. Most particles are somewhere high up, and only a few are near the ground at any moment. Those are the ones that count. Each leaves a mark below it, and where the marks are dense, the pixel listens well.

(ftm-footprint-step-2)=
### Step 2: The ground that a pixel listens to

Now with 156,000 particles and on our map. Tap anywhere to move the pixel.

::::{figure}
:label: fig-ftm-footprint-pixel

:::{anywidget} figures/footprint.mjs
:css: figures/start.css

{
  "figure": "pixel",
  "alt": "A square of 10 by 10 kilometres with 182 sites. From the pixel a cone of orange ground stretches upwind, strong and narrow close by, wide and weak far away. Three sites with the largest weight have a ring. Sliders turn the wind and change its speed"
}
:::

Tap to move the pixel, and turn the wind.
::::

It's a plume that points the wrong way: narrow and strong close to the pixel, wide and faint further upwind. Of our 182 sites only 17 can reach the first pixel at all. The one that counts most is 5.2 km away, and 1,000 kg/h there would add 67 mg/m². That's *less* than the noise of a cell. So a single cell will hardly ever tell you who it was. All the cells of a plume together can, and that's [24.2](#ftm-which).

Try a faster wind. The whole cone fades, because the same leak is spread over more air.

(ftm-footprint-step-3)=
### Step 3: How many particles?

It's a count of random things, so it has noise of its own.

::::{figure}
:label: fig-ftm-footprint-noise

:::{anywidget} figures/footprint.mjs
:css: figures/start.css

{
  "figure": "noise",
  "alt": "The error from chance over the number of particles from each of 13 heights, for ground 500 metres, 2 and 5 kilometres upwind. With 100 particles 5, 16 and 45 percent, with 3,000 particles 2, 3 and 9 percent"
}
:::

Four runs for each number, each run with other particles. That's few, so the curves wobble.
::::

Close by, a hundred particles from each height are plenty: 5 % off. At 5 km the same run is off by 45 %, because the few particles are spread over a lot of ground. So decide first how *far* you need to see. We use 12,000 from each of 13 heights. And we need to do it only once for each wind speed, since our wind is the same everywhere: for another pixel, just slide the footprint over.

(ftm-footprint-check)=
## Can we trust it?

(ftm-footprint-step-4)=
### Step 4: Forwards and backwards

There's a clean test. Put a leak on the ground, run it *forwards*, and look at the gas above each pixel. That's the same $H_{ij}$, reached from the other end.

::::{figure}
:label: fig-ftm-footprint-both

:::{anywidget} figures/footprint.mjs
:css: figures/start.css

{
  "figure": "both",
  "alt": "Two maps that look the same, one from particles run backwards from a pixel and one from particles run forwards from a leak. As curves along the middle line they lie on top of each other, 136 against 134 milligrams per square metre at 1.9 kilometres"
}
:::

Two views. In the second one you can read off how well they agree.
::::

They lie on top of each other: 136 backwards and 134 forwards at 1.9 km. So why go backwards at all? Count the runs. Forwards you need one for each *site*, backwards one for each *pixel* or sensor. With one sensor and a hundred sites, go backwards. For a whole picture it's the other way round, and in our square it doesn't matter, because the wind is the same everywhere and one run can be slid around. But forward runs only know the sites that you *put in*. The backward run also covers the ground where you have no site, and in [24.4](#ftm-nobody) that's exactly where the leak will be.

Does it matter that we look from space? Very much. Here's the same pixel heard by a sensor on a mast of 10 m.

::::{figure}
:label: fig-ftm-footprint-mast

:::{anywidget} figures/footprint.mjs
:css: figures/start.css

{
  "figure": "mast",
  "alt": "The share of the footprint that lies closer than a distance. For a mast 41 percent lies within 900 metres, for a satellite 8 percent. The satellite's curve is a straight line"
}
:::

The share of the footprint within a distance, out to 14 km.
::::

The mast hears its neighbours: 41 % of its footprint lies within 900 m. For the satellite it's 8 %, and its curve is a straight line. Why straight? Because gas that has left the ground is still in the column. It mixes upwards and sideways, but the satellite sees it all the same. Every kilometre of ground counts as much as the next one. That's good news for finding leaks, and bad news for finding *whose*.

(ftm-footprint-step-5)=
### Step 5: A real plume is torn

One thing is missing. Our particles each got their own random kicks, so the footprint is an average over all the afternoons that could have been. A satellite sees one of them.

::::{figure}
:label: fig-ftm-footprint-torn

:::{anywidget} figures/footprint.mjs
:css: figures/start.css

{
  "figure": "torn",
  "alt": "Three maps of gas from the same leak: one torn plume with clumps and gaps, the mean of 114 torn plumes, and the smooth footprint. The mean and the footprint look alike, and on the middle line at 2 kilometres the mean holds 0.74 times the gas"
}
:::

One afternoon, the mean of 114 afternoons, and the footprint.
::::

The mean of 114 torn plumes looks a lot like the footprint. It's somewhat wider, so on the middle line it holds only 0.74 times as much at 2 km. But no *single* plume looks like either of them. It has clumps, gaps and bends. Keep that in mind for the next pages: when we compare a picture with a footprint, much of the difference isn't noise. It's weather.

(ftm-footprint-code)=
## The code

`compute_footprint` in `plumax.lagrangian` does one point in the air. For a satellite we call it at ten heights and average. This version has the same wind at all heights, to keep it short.

:::{dropdown} The footprint of a satellite's pixel
```python
import numpy as np
from plumax.lagrangian import HannaTurbulence, compute_footprint
from tracerax.velocity import uniform

WIND, DEPTH, CELL = 3.0, 1000.0, 200.0           # m/s, depth of the mixed layer in m, size of a cell in m
air = HannaTurbulence(u_star=0.25, pbl_height=DEPTH, obukhov_length=-40.0, w_star=1.0)   # a sunny day
along, aside = (0.0, 8000.0, 40), (-2000.0, 2000.0, 20)                 # the ground upwind, in cells

# the pixel sees a whole column of air, so start particles at ten heights and take the mean
heights = (np.arange(10) + 0.5) / 10 * DEPTH
runs = [
    compute_footprint(
        (0.0, 0.0, z), air, along, aside,
        wind=uniform([-WIND, 0.0, 0.0]),         # blows towards -x, so upwind is +x
        n_particles=3000, t_back=3600.0, dt=5.0,
        pbl_height=DEPTH, pbl_fraction=0.05,     # below 50 m counts as near the ground
        seed=k,
    )[0]
    for k, z in enumerate(heights)
]
# from a share of the air to gas above 1 m2, for a leak of 1 kg/h in one cell
H = np.mean(runs, 0) * 1.2 * DEPTH / CELL**2 / 3600 * 1e6                # mg m-2 for each kg/h

for name, upwind, side in [("A", 1000, 0), ("B", 5000, 0), ("C", 1000, 1000)]:
    counts = H[int(upwind / CELL), int((side - aside[0]) / CELL)]
    print(f"site {name}, {upwind} m upwind and {side} m aside: 1,000 kg/h adds {1000 * counts:5.1f} mg/m2")
across = H.sum(1) * CELL                         # all the gas on a line across the wind, mg per metre
print("1, 3, 5 and 7 km upwind, summed across the wind:", np.round(across[[5, 15, 25, 35]], 1))
print("the leak over the wind:", round(1e6 / 3600 / WIND, 1))
```
:::

Site A is 1 km upwind and adds 181 mg/m² for 1,000 kg/h. B is five times as far away, and it still adds 78: less than half, and not a fifth or a twenty-fifth. C is as close as A, but 1,000 m to the side, and it adds nothing. Direction matters a lot more than distance.

The last two lines are a check that you can do in your head. All the gas that crosses a line must be the leak over the wind, whatever the distance. 1 kg/h over 3 m/s is 92.6 mg for each metre, and the particles say 90 to 93.

(ftm-footprint-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one wind everywhere | hills, a coast, a front | the cone bends, and points at the wrong site | give `compute_footprint` the wind of a weather model on its grid |
| the wind hasn't changed | a pixel that looks back for an hour | the far part of the cone is in the wrong place | a wind that turns, as in [24.7](#ftm-emulator) |
| we know the wind | nearly always | a sharp cone, a little to the side | [24.6](#ftm-winds): many winds |
| gas comes from the ground | a tall flare stack | near the stack the footprint is too strong or too weak | count the time near the height of the stack |
| the average of many afternoons | every single picture | clumps where the footprint is smooth | let each cell be off by a share of its own gas ([24.2](#ftm-which)) |

If you remember one thing: **a footprint is a plume that runs backwards.** One run, and you know how much every patch of ground counts.

So now we have a weight for every site. Let's blame somebody: [24.2](#ftm-which).

(ftm-footprint-words)=
## Words and symbols

:::{dropdown} Words

- **Footprint**: for one pixel, how much each patch of ground counts.
- **$y_i$**: the gas above pixel $i$, in mg/m².
- **$q_j$**: the leak of patch $j$, in kg/h.
- **$H_{ij}$**: what 1 kg/h at $j$ adds to pixel $i$. All of them together are $\mathbf{H}$.
- **$\varepsilon_i$**: the noise of pixel $i$.
- **Particle**: a bit of air that we follow. It goes with the wind and gets random kicks.
- **Column**: all the air above a patch of ground, from the bottom to the top.
- **Upwind**: where the wind comes from.
:::

The runs and the drawing code are in GeoBench, in [`reports/ftm-attribution/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-attribution).
