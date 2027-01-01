---
title: "19.1 · What the mask costs"
subtitle: "Follow the methane · how much?"
short_title: "19.1 What the mask costs"
description: "To weigh a plume you add up its pixels, so somebody has to say which pixels are plume. We put leaks of a known size into a real desert and count what the mask throws away, and what it picks up from the ground."
label: "ftm-mask-cost"
date: "2027-01-01"
keywords: ["methane", "plume mask", "threshold", "connected pixels", "mass", "detection bias", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

The mass of a plume is a sum over pixels, and the mask decides which ones. We let simulated leaks loose over a real desert, so we know where the gas is. Without any mask, the ground drowns the gas: the sum over a circle of 3.8 km is off by 240 kg, more than half of what a leak of 1,500 kg/h puts there. With a good mask, 80 % of the gas is kept and 12 % of false gas comes in. And the smaller the leak, the more of it is lost: 84 % is kept at 2,000 kg/h and 27 % at 200.

+++

(ftm-mask-cost-problem)=
## The problem

The last parts found a plume and drew its outline. Now somebody asks the only question that counts for the climate: **how much methane comes out of there?** In kg per hour, please.

The first step is to weigh the gas in the picture. Each pixel says how much gas is above it, so add up the pixels. But which ones? Take too few and you lose gas. Take too many and you weigh the desert.

If you've ever computed the volume of an eddy, you know this. Where does the eddy end? At the closed contour, at zero vorticity, at 1 cm of sea level? Each answer gives you another volume, and none of them is the eddy's fault.

**So what does the mask cost, in kilograms?**

### Running example: a leak at a compressor station

A compressor station in the desert near Deir ez-Zor leaks 1,500 kg/h, in a wind of 3 m/s. The ground is real: it's the Tanager-1 scene of [chapter 12](#ftm-matched-filter), read by the filter of [chapter 13](#ftm-clusters). The leak is ours. We simulate the plume, and put its gas through the same filter.

That way we know the answer. The simulation is a simple one: little packets of gas that ride on random eddies, in a wind that grows with height. The eddies are made by hand and not solved from the equations of motion, as a large-eddy simulation would do. They make plumes that meander, tear and clump, and that's what matters here.

(ftm-mask-cost-idea)=
## The idea

**ELI5: sweeping up sugar.** You spill sugar on a sandy floor, and want to know how much it was. Sweep only the white heap, and you miss the grains that flew off. Sweep the whole room, and you weigh sand. There's no perfect sweep. But if you've spilled a known cup of sugar before, on the same floor, you know how wrong your sweep is.

:::{prf:algorithm} Weigh a plume
:label: ftm-mask-cost-alg

**Input:** a map of gas in ppm m, its noise, and the place of the leak.

1. Turn ppm m into kg for one pixel ([Step 1](#ftm-mask-cost-step-1)).
2. Blur the map a little, and keep the pixels above a line ([Step 2](#ftm-mask-cost-step-2)).
3. Keep the group that touches the leak ([Step 3](#ftm-mask-cost-step-3)).
4. Add up the **unblurred** map inside ([Step 3](#ftm-mask-cost-step-3)).
5. Do the same with leaks that you know, and see what goes missing ([Step 4](#ftm-mask-cost-step-4)).
:::

(ftm-mask-cost-sum)=
## The sum

(ftm-mask-cost-step-1)=
### Step 1: One pixel, in kilograms

The map is in ppm m: how thick a layer of air with one part per million of extra methane would be. Times the density of methane, that's a mass per area. Times the area of a pixel, it's a mass:

$$
M = a \sum_{i \in \mathcal{M}} \Delta X_i
$$

$\mathcal{M}$ is the mask, $a$ the area of a pixel and $\Delta X_i$ the extra gas above pixel $i$, in kg per m². Our pixels are 39.2 m wide. Then a handy rule comes out: **1,000 ppm m in one pixel is 1 kg of methane.** The densest pixel near our leak has almost 8 kg.

The noise of one pixel is 199 ppm m, so 0.2 kg. That doesn't sound like much. So do we need a mask at all?

::::{figure}
:label: fig-ftm-mask-cost-circle

:::{anywidget} figures/mask_cost.mjs
:css: figures/start.css

{
  "figure": "circle",
  "alt": "The sum of the map in growing circles around the leak. The true gas grows to 450 kilograms at 4 kilometres and the sum of the map follows it roughly. The error from clean ground grows to about 250 kilograms, ten times more than if each pixel had an error of its own"
}
:::

The sum of all pixels in a circle around the leak, with no mask. The blue line is what the same circle gives on clean ground, typically.
::::

We do. In a circle of 2 km there are 274 kg of gas, and clean ground alone would be off by 122 kg. At 3.8 km it's 240 kg. (The picture ends 300 m upwind of the leak and 2.3 km to each side, so the large circles are cut there.)

Look at the dashed blue line: it says 21 kg. That's what you'd get if each of the 11,900 pixels had an error of its own. Independent errors mostly cancel in a sum. But the ground's errors change slowly, over a kilometre and more: one part of the map sits a little too high, another a little too low. Whole neighbourhoods are wrong *together*, and then they don't cancel. We saw the same in [14.6](#ftm-error-into-gas). **If you multiply the noise of a pixel by the square root of their number, your error bar is ten times too small here.**

(ftm-mask-cost-step-2)=
### Step 2: Draw a line

So keep only pixels where there's clearly something. That needs a line. Move it:

::::{figure}
:label: fig-ftm-mask-cost-mask

:::{anywidget} figures/mask_cost.mjs
:css: figures/start.css

{
  "figure": "mask",
  "alt": "A plume of methane over the desert that drifts to the right, with the outline of a mask. At two noises the mask holds 576 pixels and follows the plume for 3 kilometres, and a cloud further away is left out"
}
:::

Our leak of 1,500 kg/h. The mask is the group of pixels above the line that touches the leak. Look at the true gas to see what it misses.
::::

Two things happen as you move the line up. The mask gets thinner, so it loses the faint edges. And at some point it snaps: a faint stretch falls under the line, and everything behind it is gone at once.

At two noises the mask reads 384 kg. The true gas under it is 355 kg, so 29 kg are desert. And the picture holds 678 kg in all. The cloud on the right, 4 km from the leak, is ours too, but it has come loose.

Do we need that cloud? No! That's the good news of this chapter. You don't need *all* the gas. You need the gas **and the time it took to get there**, and [19.2](#ftm-mass-enhancement) shows that they go together. What hurts is gas that's missing *in the middle* of the part that you do use. So from here on we count the gas within 2.5 km of the leak.

(ftm-mask-cost-recipe)=
## Which mask?

(ftm-mask-cost-step-3)=
### Step 3: Blur, touch, and then add up the sharp map

The figure below splits what the mask reads into two parts: real gas, and ground that was read as gas.

::::{figure}
:label: fig-ftm-mask-cost-line

:::{anywidget} figures/mask_cost.mjs
:css: figures/start.css

{
  "figure": "line",
  "alt": "The share of the gas that a mask keeps and the share that the ground adds, against the height of the line. For a leak of 1,500 kilograms an hour the mask keeps 90 percent at one noise and 72 at three, and the ground adds 29 percent at one noise and 5 at three"
}
:::

The average of 24 plumes, on 24 pieces of clean desert.
::::

Here are the recipes at a line of two noises:

| Recipe | 1,500 kg/h: gas kept | ground added | 500 kg/h: gas kept | ground added |
|---|---|---|---|---|
| every pixel above the line | 84 % | 28 % | 61 % | 82 % |
| only the group that touches the leak | 55 % | 4 % | 29 % | 5 % |
| blur first, then the group that touches | 80 % | 12 % | 54 % | 25 % |
| the same, and two pixels wider | 82 % | 13 % | 57 % | 29 % |

- **Every pixel** keeps the most gas and the most desert. For the small leak, more than half of the "gas" is ground.
- **Touching only** is clean, but a plume in noise is full of holes, and it falls apart.
- **Blurring first** closes the holes. We blur with a width of one pixel. The noise of the blurred map is 84 ppm m and not 199, so the line can be lower too.
- **Widening** the mask hardly helps. The missing gas isn't at the edge. It sits in the parts that have come off.

One trap: use the blurred map to *draw* the mask, and the sharp one to *add up*. Otherwise the blur carries gas over the edge and out of your sum.

**Why does the ground always add gas, and never take it away?** Because of how a pixel gets in. At the edge of the plume, a pixel gets over the line if the ground below it happens to look a bit like methane. If it looks like the opposite, it stays out. So the mask picks the lucky ones. Statisticians call it the winner's curse. It's the same reason that the strongest of ten storms was probably also a bit overestimated.

The two errors pull in opposite directions. At 1.5 noises they happen to cancel: 87 % and 16 %, together 103 %. Nice, but don't tune your line for that. It holds for these plumes on this ground, and single plumes still scatter by 33 %.

(ftm-mask-cost-step-4)=
### Step 4: Try it with leaks you know

::::{figure}
:label: fig-ftm-mask-cost-size

:::{anywidget} figures/mask_cost.mjs
:css: figures/start.css

{
  "figure": "size",
  "alt": "The share of the gas that the mask keeps against the size of the leak. It grows from 27 percent at 200 kilograms an hour to about 90 percent above 3,000, and drops a little at 20,000"
}
:::

The mask of this chapter: blurred, two noises, touching the leak.
::::

A leak of 200 kg/h keeps 27 % of its gas, one of 630 kg/h 59 %, one of 2,000 kg/h 84 %. Above that it's about 90 %.

It never gets to 100 %, for two reasons. There's always a part that has come loose. And very dense gas reads low, since its lines take so much light that more gas hardly changes anything ([8.2](#ftm-where-it-bends)). Our filter reads 9,330 of 10,000 ppm m and 24,980 of 30,000. That's why the curve bends down again at 20,000 kg/h.

And it's an average! At 630 kg/h the reading is 79 %, give or take 51. The same leak on another piece of desert, or in another puff of wind, can read a third, or a third too much. At this size the ground matters more than the wind.

This matters beyond one plume. Say you add up 300 leaks of a basin. The small ones are read too low, and the smallest ones aren't found at all. So the sum is too small, and it's too small in a way that depends on your camera.

(ftm-mask-cost-zero)=
### The zero, once more

There's a cheaper way to be wrong: a zero that's a bit off. Let the whole map be 10 ppm m too high. That's a twentieth of the noise, and nobody would see it. Over our 576 pixels it adds 5.7 kg, or 1.5 %. Over the 2.5 km circle with no mask, it would be about 72 kg. A tight mask protects you from that as well.

(ftm-mask-cost-code)=
## The code

`PlumeMask` and `ColumnToMass` in plumax do the steps. The plume and the noise are made up, so that the block runs on its own.

:::{dropdown} What a mask keeps and what it picks up
```python
import numpy as np
from affine import Affine
from geoarray import GeoArray
from plumax.geo import ColumnToMass, PlumeMask
from scipy.ndimage import gaussian_filter, label

SIZE, SHAPE, LEAK = 39.2, (60, 120), (30, 5)                       # m, pixels, pixel
rng = np.random.default_rng(0)


def on_map(values):
    """A picture whose pixels have a size in metres."""
    step = Affine(SIZE, 0, 0, 0, -SIZE, 0)
    return GeoArray(values, transform=step, crs="EPSG:32637", fill_value=None, dims=("y", "x"))


# 1,500 kg/h in 3 m/s: Q/U kg on each metre of way, in a plume that widens and meanders
x = (np.arange(SHAPE[1]) - LEAK[1] + 0.5) * SIZE
y = (np.arange(SHAPE[0]) - LEAK[0])[:, None] * SIZE
width, bend = 40 + 0.08 * np.maximum(x, 0), 120 * np.sin(np.maximum(x, 0) / 500)
gas = np.exp(-0.5 * ((y - bend) / width) ** 2) / (np.sqrt(2 * np.pi) * width) * (x > 0)
gas *= 1500 / 3600 / 3                                              # kg m-2
ppm_m = float(ColumnToMass(units_in="ppm_m")(on_map(np.ones(SHAPE))).data[0, 0])
ground = rng.normal(0, 199, SHAPE) * ppm_m                          # kg m-2, calm ground
noise = gaussian_filter(rng.normal(0, 199, (500, 500)), 1).std() * ppm_m

for line in (1, 2, 3, 5):
    soft = on_map(gaussian_filter(gas + ground, 1))                 # blur to draw the mask
    mask = np.asarray(PlumeMask(threshold=line * noise, min_area_px=5)(soft).data)
    names, _ = label(mask, np.ones((3, 3)))
    near = names[LEAK[0] - 4 : LEAK[0] + 5, LEAK[1] - 4 : LEAK[1] + 5]
    mask = np.isin(names, near[near > 0])                           # what touches the leak
    kg = lambda m: m[mask].sum() * SIZE**2                          # add up the sharp map
    print(f"line {line}: {mask.sum():4d} pixels, {kg(gas) / (gas.sum() * SIZE**2):4.0%} of the gas,"
          f" and the ground adds {kg(ground) / (gas.sum() * SIZE**2):4.0%}")
```
:::

(ftm-mask-cost-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know where the leak is | the plume has no clear head | the wrong group is kept | the source search of [chapter 17](#ftm-ch17) |
| the plume is one group | always, in a gusty wind | the mask ends too early | [19.5](#ftm-broken-plumes) |
| the desert is calm ground | cities, fields, solar farms | more false gas gets in | measure it with leaks in *your* ground, as in [16.1](#ftm-implant) |
| the filter knows the clean ground | it learned from the plume too | the gas reads low everywhere | two passes, [13.4](#ftm-two-passes) |
| our plumes look like real ones | always, a little | the numbers shift by some percent | a better simulation, or releases of known size |

If you remember one thing: **a mask is a bet. It loses the pieces that have come loose, and picks up ground that looks like gas. Put leaks of a known size into your own scene, and you know how much.**

Next: you have the kilograms. To get kilograms *per hour* you need a clock, and the wind is the only one around. That's [19.2](#ftm-mass-enhancement).

(ftm-mask-cost-words)=
## Words and symbols

:::{dropdown} Words

- **Mask, $\mathcal{M}$**: the pixels that we count as plume.
- **Line**: a pixel counts if it's above it. In noises of the blurred map.
- **Noise**: the standard deviation of clean ground, 199 ppm m for a sharp pixel and 84 for a blurred one.
- **$\Delta X$**: the extra methane above a pixel, in ppm m or in kg per m².
- **$a$**: the area of a pixel, 39.2 m times 39.2 m.
- **Winner's curse**: what gets over a line was partly lucky, so it reads too high.
- **kg/h**: the size of a leak, always in a wind of 3 m/s on this page.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-mass-balance/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-mass-balance). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
