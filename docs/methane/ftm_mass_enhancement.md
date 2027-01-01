---
title: "19.2 · Integrated mass enhancement"
subtitle: "Follow the methane · how much?"
short_title: "19.2 Mass over time (IME)"
description: "A leak is a mass divided by a time, and the time is a length divided by a wind. Three common lengths for the same plume give 1,230, 1,400 and 4,410 kg/h. We show why, and weigh twelve published plumes again."
label: "ftm-mass-enhancement"
date: "2027-01-01"
keywords: ["methane", "integrated mass enhancement", "IME", "plume length", "residence time", "emission rate", "Carbon Mapper"]
abbreviations:
  IME: integrated mass enhancement, the kilograms of extra methane in the mask
---

+++ {"part": "abstract"}

A picture shows kilograms, and a leak is kilograms per hour. The time in between is how long the gas needs to cross the mask: its length over the wind. But a ragged blob has no single length. For our leak of 1,500 kg/h, the circle around the leak gives 1,400 kg/h, the longest way across 1,230, and the square root of the area 4,410. Nobody made a mistake. The third one just needs another wind. Then we weigh the twelve plumes that Carbon Mapper published in this scene, find their recipe back to the last digit, and get masses within 7 % for the four plumes that have an outline of their own.

+++

(ftm-mass-enhancement-problem)=
## The problem

In [19.1](#ftm-mask-cost) we weighed a plume: 384 kg. Great. But the leak didn't put it there in an instant. It's been running for days, and the wind carried most of it away. The picture only shows what's still there.

So 384 kg per *what*?

An oceanographer meets this with tracers. You find so much dye in a bay. To say how much flows in per day, you need to know how long the water stays. Mass over residence time is the flux. Here the bay is the plume, and the wind does the flushing.

**How long does the gas stay in the mask?**

### Running example: a leak at a compressor station

The same one: 1,500 kg/h, a wind of 3 m/s at 10 m, the real desert below. We also use 400 more simulated leaks between 500 and 8,000 kg/h. Each has a wind of its own, between 1.5 and 8 m/s, and its own piece of desert.

(ftm-mass-enhancement-idea)=
## The idea

**ELI5: a photo of a corridor.** You want to know how many people an hour enter a long corridor, and you have one photo. Count the people in it. Then divide by the time that it takes to walk through. Sixty people, and two minutes to walk it? Then 30 people a minute come in. You need three things: a count, the corridor's length, and how fast people walk.

:::{prf:algorithm} From mass to rate
:label: ftm-mass-enhancement-alg

**Input:** a mask, its mass $M$, and a wind.

1. Pick **one** definition of the length $\ell$ ([Step 2](#ftm-mass-enhancement-step-2)).
2. Take the wind $U$ that belongs to that length ([19.4](#ftm-effective-wind)).
3. Divide: $Q = U M / \ell$ ([Step 1](#ftm-mass-enhancement-step-1)).
4. Write down which length and which wind you used ([Step 4](#ftm-mass-enhancement-step-4)).
:::

(ftm-mass-enhancement-time)=
## Mass over time

(ftm-mass-enhancement-step-1)=
### Step 1: The mass grows with the distance

Let the leak run at $Q$ kg per second, and the gas drift off at $U$ metres per second. In one second it lets out $Q$ kg, and they are spread over $U$ metres. So each metre of plume holds $Q/U$ kilograms, and a piece of length $\ell$ holds

$$
M = \frac{Q}{U} \, \ell
\quad \Longrightarrow \quad
Q = \frac{U M}{\ell}
$$

That's all there is to it. Check the units: m/s times kg over m is kg/s. And $\ell / U$ is the time that we were looking for.

::::{figure}
:label: fig-ftm-mass-enhancement-sofar

:::{anywidget} figures/mass_enhancement.mjs
:css: figures/start.css

{
  "figure": "sofar",
  "alt": "The gas between the leak and a point downwind, against the distance of that point. It grows along a nearly straight line, from nothing to about 700 kilograms at 5.5 kilometres, with steps where the plume is clumpy"
}
:::

How much gas lies between the leak and a point downwind. The dashed line is $Q/U$ times the distance.
::::

The mass climbs along a straight line, with bumps where the plume is clumpy. Its slope is $Q/U$. Within 2 km there are 273 kg. At 3 m/s, the gas needs 11 minutes for that, and that makes 1,470 kg/h.

Move the pointer. In the first kilometre the answer swings up to 2,200, because of one thick clump. From 2 km on it stays between 1,150 and 1,500, though at 2 km more than half of the gas still lies further out. **You don't need the whole plume. You need the mass and the length of the same piece.** That's why the lost cloud of 19.1 did no harm.

(ftm-mass-enhancement-step-2)=
### Step 2: How long is a blob?

On paper, $\ell$ is the way along the wind. But you have a mask, and it's a ragged blob. Three definitions are in use:

- **The square root of the area**, $(a \vert\mathcal{M}\vert)^{1/2}$, where $\vert\mathcal{M}\vert$ is the number of pixels. Easy to compute and hard to get wrong. Varon and others [@varon2018] use it, and so do many after them.
- **The longest way across**: the two pixels of the mask that are farthest apart.
- **A circle around the leak**: everything up to 2.5 km, say, or to the end of the mask if that comes first. The mass is then only what's in the circle. Carbon Mapper does it in this way, with the longest way across inside the circle [@carbonmapper2026].

::::{figure}
:label: fig-ftm-mass-enhancement-length

:::{anywidget} figures/mass_enhancement.mjs
:css: figures/start.css

{
  "figure": "length",
  "alt": "The same mask with three lengths drawn on it. The square of the same area has sides of 941 metres, the longest way across is 3,370 metres, and the circle around the leak has a radius of 2,500 metres"
}
:::

The same plume, the same wind of 3 m/s, and three lengths.
::::

| Length | Mass | Length | Time | Leak |
|---|---|---|---|---|
| square root of the area | 384 kg | 941 m | 5 min | **4,410** kg/h |
| longest way across | 384 kg | 3,370 m | 19 min | **1,230** kg/h |
| circle around the leak | 324 kg | 2,500 m | 14 min | **1,400** kg/h |

The truth is 1,500. One of these is three times too high. Is it wrong?

Not really. $(a \vert\mathcal{M}\vert)^{1/2}$ isn't the length of anything. A plume is long and thin, and the square of the same area is short. If you put a short length into the formula, you need a slow wind to go with it. Not the wind at 10 m, but a number that you find from simulated plumes. People call it the **effective wind**, and it gets a page of its own, [19.4](#ftm-effective-wind).

This isn't about ragged plumes either. Take a perfectly smooth one: 1,000 kg/h, 6 km long, with 98 % of its gas in the mask. Its length along the wind gives 980 kg/h. The square root of its area gives 2,500.

(ftm-mass-enhancement-many)=
## Many plumes

(ftm-mass-enhancement-step-3)=
### Step 3: Don't judge by one

::::{figure}
:label: fig-ftm-mass-enhancement-ensemble

:::{anywidget} figures/mass_enhancement.mjs
:css: figures/start.css

{
  "figure": "ensemble",
  "alt": "The estimated leak over the true one for 400 plumes with the wind at 10 metres. The square root of the area gives 2.57 in the middle, the longest way across 0.89 and the circle 0.97"
}
:::

The 400 leaks, all with the wind at 10 m. The bar holds 8 of 10 plumes.
::::

With the wind at 10 m, the circle gives 0.97 times the true leak in the middle, and the longest way across 0.89. So for these two the plain wind is nearly the right one. That's luck of a useful kind: two errors cancel, as [19.3](#ftm-flux-lines) shows.

The square root of the area gives 2.57. Could we just divide by 2.57? Try the other two buttons. In a weak wind it's 2.1, in a strong one 2.9. So no, **a single factor won't do**. The factor has to depend on the wind.

And look at the bars. Even for the circle, 8 of 10 plumes lie between 0.79 and 1.34. That's with the *true* wind at 10 m, no error in it. It's the eddies, the mask and the desert. For small leaks one picture can't do much better. Above 2,000 kg/h the scatter is about half as large.

(ftm-mass-enhancement-step-4)=
### Step 4: Weigh the published plumes again

Twelve plumes were published for this scene. Each comes with a mass, a wind, a length and a rate. So we can check two things.

**The recipe.** Wind times mass over length gives exactly the published rate, for all twelve. And the wind is the one at 10 m, with no effective wind in between. (Their lengths are about 20 % shorter than the longest way across that we measure in the published outlines, so they may have used another mask for it.) With their kind of length that's fair, as you've just seen.

**The mass.** We take their outline, and add up our own map inside:

::::{figure}
:label: fig-ftm-mass-enhancement-published

:::{anywidget} figures/mass_enhancement.mjs
:css: figures/start.css

{
  "figure": "published",
  "alt": "Our mass against the published mass for twelve plumes, on logarithmic axes. The four plumes with an outline of their own lie on the diagonal. The smallest ones and plume I lie above it"
}
:::

Our filter and theirs, in the same outlines.
::::

Four plumes have an outline of their own and aren't tiny. All four agree within 7 %: 38 and 41 kg for A, 145 and 147 for B, 445 and 458 for D, 66 and 70 for G. That's two filters, written by two groups, on the same light. Not bad!

The others agree less. For C, J and L we find between 1.7 and 3.3 times as much. We don't know why. To explain it with a wrong zero, the zero would have to be 100 to 200 ppm m off, as much as the noise of a pixel. So it's more likely that they added up fewer pixels than the published outline holds, but that's a guess. And for I we find 580 kg and they have 229. It shares its outline with another plume, H, and we can't say how they split it. [19.5](#ftm-broken-plumes) comes back to it.

Here's a number that I like: mass over rate is the time that the gas needs to cross the piece that was counted. For these twelve it's between 1.4 and 11 minutes. **So each rate is a mean over the last ten minutes or less.** Whatever the leak did an hour ago isn't in it.

(ftm-mass-enhancement-code)=
## The code

`IMEEstimate` in plumax measures the longest way across, and takes the wind that you give it. The other two lengths are one line each.

:::{dropdown} One plume, three lengths
```python
import numpy as np
from affine import Affine
from geoarray import GeoArray
from plumax.geo import IMEEstimate, PlumeMask

SIZE, WIND, RATE = 39.2, 3.0, 1500 / 3600                           # m, m/s, kg/s
step = Affine(SIZE, 0, 0, 0, -SIZE, 0)
on_map = lambda v: GeoArray(v, transform=step, crs="EPSG:32637", fill_value=None, dims=("y", "x"))

# a plume that widens and meanders, with Q/U kg on each metre of way
x, y = (np.arange(90) + 0.5) * SIZE, (np.arange(61) - 30)[:, None] * SIZE
width, bend = 40 + 0.08 * x, 120 * np.sin(x / 500)
gas = RATE / WIND * np.exp(-0.5 * ((y - bend) / width) ** 2) / (np.sqrt(2 * np.pi) * width)
mask = PlumeMask(threshold=5e-5, min_area_px=5)(on_map(gas))        # kg m-2

plumax_says = IMEEstimate(wind_speed=WIND, length_method="max_axis")(on_map(gas), mask)
inside = np.asarray(mask.data).astype(bool)
mass = gas[inside].sum() * SIZE**2
way = np.hypot(x, y)                                                # from the leak, m
circle = inside & (way <= 2500)
pairs = {
    "square root of the area": (mass, np.sqrt(inside.sum()) * SIZE),
    "longest way across": (mass, plumax_says["length_m"]),
    "circle around the leak": (gas[circle].sum() * SIZE**2, min(2500, way[inside].max())),
}
for name, (kg, long) in pairs.items():
    print(f"{name:24s} {kg:4.0f} kg over {long:5.0f} m: {WIND * kg / long * 3600:5.0f} kg/h")
print(f"{'plumax':24s} {plumax_says['emission_rate_kg_s'] * 3600:29.0f} kg/h   (true: 1500)")
```
:::

(ftm-mass-enhancement-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the leak is steady | it started three minutes ago | the plume is short, and there's no gas further out | use the length that the plume has. It still works |
| the wind is steady | it dropped to nearly nothing | gas piles up, and the leak reads too high | don't trust rates below 1.5 or 2 m/s |
| the mask holds the gas | small leaks | the rate is too low, as in [19.1](#ftm-mask-cost-step-4) | the same leaks in the calibration, [19.4](#ftm-effective-wind) |
| the gas moves as fast as the wind that you have | always a bit wrong | one factor for all your rates | [19.4](#ftm-effective-wind) |

If you remember one thing: **a leak is wind times mass over length, and the length and the wind come as a pair. A rate without its length and its wind can't be checked.**

Next: one length for the whole plume hides where the trouble is. Cut the plume into slices and look at each, in [19.3](#ftm-flux-lines).

(ftm-mass-enhancement-words)=
## Words and symbols

:::{dropdown} Words

- **$Q$**: the leak, in kg/h. Also called rate or emission rate.
- **$M$**: the integrated mass enhancement, or IME. The kilograms of extra methane in the mask.
- **$\ell$**: the length that goes with the mass, in m.
- **$U$**: the wind that goes with the length, in m/s. $U_{10}$ is the wind at 10 m above the ground.
- **Residence time**: $\ell / U$, how long the gas stays in the mask.
- **Fetch**: how far from the leak the gas is counted.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-mass-balance/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-mass-balance). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The published plumes, their outlines and their winds are by Carbon Mapper and come with Planet's scenes [@duren2025].
