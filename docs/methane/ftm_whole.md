---
title: "18.10 · Vet a whole scene"
subtitle: "Follow the methane · is it real?"
short_title: "18.10 Vet a whole scene"
description: "67 candidates in one desert scene, and every test of this chapter on each of them. Two tests together drop all 30 that touch no published plume. They keep eight of the ten published plumes that the filter found."
label: "ftm-whole"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "PlumeVetting", "scene", "operator", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

The filter's line gives 67 candidates in a desert scene in Syria. 37 of them touch gas that Carbon Mapper published, and 30 don't. We run the tests of this chapter on all 67 and put the answers into one table. The shape of the absorption, compared with places that the filter nearly chose, drops 28 of the 30. The two that are left lie across the wind. So both tests together drop all 30, with some luck, and keep the bodies of eight published plumes. `PlumeVetting` in plumax does the spectral part in one call. It needs about 0.1 seconds for each outline that it tests.

+++

(ftm-whole-problem)=
## The problem

We've doubted candidates one by one, each with its own test. In real work there's a scene, and a list, and an hour. You want to run everything at once, and then look only at what's left.

It's like the quality flags of an Argo profile. Each test is simple: a spike, a wrong place, a density that goes the wrong way. Nobody trusts one alone. But a profile that passes them all goes into the database, and a person looks at the rest.

**How many of the 67 candidates survive, and are they the right ones?**

### Running example: all of the desert

320 by 607 pixels of Syria, with 12 published sources. The line is at 2.10 noises with five touching pixels, which gives us 30 false finds. (Two of the 67 lie right at the rim of a published outline. Pages 18.5 and 18.6 look only at outlines and sort these two differently.) It's a low line on purpose: we'd rather throw away later than miss now.

(ftm-whole-idea)=
## The idea

**ELI5: airport security.** There's a gate for metal, a scanner for the bag, and somebody who looks at your passport. Each one lets some wrong people through. But the one who fools the metal gate usually doesn't also have a false passport. Tests help each other if they look at **different things**.

Our tests look at three things.

1. **The light**: is the misfit under 0.3 ([18.3](#ftm-ratio))? Or is it better than that of other places, random ones or nearly chosen ones ([18.4](#ftm-null))?
2. **The wind**: is the long axis within 45° of it ([18.6](#ftm-wind))? We saw there that 30° costs half of the real pieces, so we take a wider limit here.
3. **The outline**: size and shape ([18.5](#ftm-shape)). We saw there that it says little for small candidates, so here it only goes into the table.

(ftm-whole-scene)=
## Everything on one map

::::{figure}
:label: fig-ftm-whole-scene

:::{anywidget} figures/whole.mjs
:css: figures/start.css

{
  "figure": "scene",
  "alt": "The filter's map of the desert with 67 circles, green for candidates that touch published gas and purple for the others. Below the map, the tests of the chosen candidate. Plume D has the best fit, with a misfit of 0.09, and passes all"
}
:::

Tap a circle, or go through them from the best fit to the worst.
::::

Go through the first twelve. They're all green: D, I, E, H, G, B, J, A, and then a few smaller pieces. At the end of the list come mostly purple ones with misfits near 1, and among them both pieces of plume C.

(ftm-whole-counts)=
## What does each test keep?

::::{figure}
:label: fig-ftm-whole-counts

:::{anywidget} figures/whole.mjs
:css: figures/start.css

{
  "figure": "counts",
  "alt": "What passes. Misfit under 0.3: 6 of 37 known and 0 of 30 others. p of random places: 29 and 18. p of nearly chosen places: 16 and 2. Along the wind: 23 and 13. The last two together: 12 and 0"
}
:::

Green is what you want to keep.
::::

- **A misfit under 0.3** keeps 6 pieces of 37, and no others. These six are the plumes that you'd have seen without any test.
- **Random places** keep 29, and 18 of the others. Too kind.
- **Nearly chosen places** keep 16, and 2 of the others.
- **The wind alone** keeps 23, and 13 of the others. By chance half of all axes lie within 45°, so 15 of 30 was to be expected. The wind alone can't throw much away.
- **Nearly chosen and wind together** keep 12, and **none** of the others.

Look at how the last one works. The two impostors with a good p-value have 5 and 8 pixels, and lie at 82° and 74° to the wind. The wind test is weak, hardly better than chance for small pieces. But it looks at something else, so it can catch what's left. With only two of them it's also luck: two coins would both fall right once in four tries. With a limit of 30° the numbers are the same, 12 and none.

There's a fair rival, too. A stricter line on the misfit alone, just under 0.54, keeps 14 pieces and none of the others. So in this scene the wind wasn't needed. But we only know where to put that line because we know the answers. The two tests didn't need them.

And what did we lose? 25 of 37 pieces sounds bad. But most pieces are crumbs, rims and tails of a few large clouds. Count **plumes**: ten of the 12 published ones have a candidate of their own. (F shares its outline with E, and the filter finds nothing of L.) Nine of these pass the spectral test, and eight pass the wind as well. Plume C has 174 kg/h and fails the spectral test, and K lies at 50° to the wind, next to J.

(ftm-whole-cloud)=
## The one we can't decide

In [16.2](#ftm-unet) a network found two large faint clouds that nobody had published. The filter sees only crumbs of them. The largest crumb has 22 pixels at 3.8 noises. What does our table say?

- Misfit 0.63. Not under 0.3.
- p from random places: 0.01. Good.
- p from nearly chosen places: **0.08**. Not good enough.
- 34° from the wind. Fine.

So it fails, by a little. It's on the list of 30 "false" ones, and maybe it shouldn't be there. Our test isn't made for it: a cloud of a thousand pixels with little gas in each looks like nothing if you take 22 of them. If you test the network's whole outline, you use more pixels, and the noise goes down. We haven't tried that. We'd do it before we call the cloud false.

That's the honest end of vetting. There's a pile that you believe, a pile that you don't, and a few where you write **"look again"**.

(ftm-whole-call)=
## One call

All the spectral steps are in one operator, `PlumeVetting` in `plumax.geo`. You give it the light, the filter's map and the outlines, and get a table with one row per candidate. We ran it on a piece of the scene with six candidates, and compared it with our own steps:

::::{figure}
:label: fig-ftm-whole-same

:::{anywidget} figures/whole.mjs
:css: figures/start.css

{
  "figure": "same",
  "alt": "The misfit of six candidates from PlumeVetting and from our own steps. They differ by less than 0.04: 0.604 and 0.618, 0.99 and 0.95, 0.93 and 0.94, 0.087 and 0.089, and two that are equal"
}
:::

The same test twice, with small differences in the pairs.
::::

They agree to 0.04. They aren't equal, and the reason is probably the pool. The operator saw only a piece of the scene, so near its rim the box for the pool is cut off.

Time is the catch. Six outlines and 20 copies of each took about 14 seconds on our machine, so 0.11 seconds per outline. For 67 candidates with 100 copies that's about 13 minutes. It's fine for one scene. For a thousand, first throw out what's clearly nothing, with the score of [18.7](#ftm-area).

:::{note} Count the candidate too
The operator's `p_null` is the plain share of copies, so it says 0.00 for plume D. With 20 copies the smallest honest value is 1/21 = 0.048. And the copies lie in random places. For the stricter p-value, give it the outlines of nearly chosen places as candidates, and compare misfits yourself.
:::

(ftm-whole-code)=
## The code

A small made-up scene with a plume and a stain that the filter likes as much. It needs plumax with its `geo` extra.

:::{dropdown} A scene in, a table out
```python
import jax
import numpy as np
from affine import Affine
from geoarray import GeoArray
from plumax.geo import PlumeVetting
from radtrax.retrieval.absorption import AbsorptionWindow

rng = np.random.default_rng(0)
free, nm = np.linspace(900, 1600, 15), np.linspace(2110, 2390, 41)
# A stand-in for methane, per 1,000 ppm m
k = 0.018 * np.exp(-(((nm - 2330) / 45) ** 2)) * (1 + 0.6 * np.cos(2 * np.pi * nm / 23))
grid = np.linspace(0, 10, 201)                                    # 1,000 ppm m
size = 80
bright = 1 + 0.1 * rng.normal(size=(size, size, 1))               # the ground
gas, plume, stain = (np.zeros((size, size)) for _ in range(3))
plume[30:36, 15:35] = 1
stain[55:61, 40:60] = 1
gas = 2.0 * plume                                                 # 2,000 ppm m
light = np.concatenate([np.repeat(bright, free.size, 2), bright * np.exp(-gas[..., None] * k)], 2)
light[..., free.size:] *= 1 - 0.04 * stain[..., None] * np.exp(-(((nm - 2330) / 60) ** 2))
light *= 1 + 0.004 * rng.normal(size=light.shape)
first = 2.0 * (plume + stain) + 0.3 * rng.normal(size=gas.shape)  # the filter likes both

about = dict(crs="EPSG:32637")
place = Affine(30.0, 0, 0, 0, -30.0, 0)
op = PlumeVetting(
    window=AbsorptionWindow(
        "CH4", fit_nm=((2100.0, 2400.0),), absorbing_nm=((2100.0, 2400.0),), mf_background_mol_m2=0.6
    ),
    table=np.exp(-grid[:, None] * k), delta_grid=grid, n_null=20, key=jax.random.key(0), degree=7, box=20,
)
table = op(
    GeoArray(np.moveaxis(light, -1, 0), place, dims=("band", "y", "x"),
             attrs={"wavelengths": np.r_[free, nm]}, **about),
    GeoArray(first, place, dims=("y", "x"), **about),
    np.stack([plume, stain]).astype(bool),
)
for i, words in enumerate(("a plume", "a stain")):
    p = (1 + 20 * float(table["p_null"][i])) / 21                 # count the candidate too
    print(f"{words}: misfit {float(table['d_norm'][i]):.2f}, p {p:.2f}, "
          f"{1000 * float(table['delta_x_mol_m2'][i]):.0f} ppm m")
```
:::

(ftm-whole-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the tests are independent | small candidates fail all of them | weak leaks vanish | say from which size on your list is complete |
| published means true, the rest is false | faint clouds, small leaks | a "false" find with a good fit | look again another day |
| the wind is known | calm air, old wind data | good plumes at 80° | skip the wind under 1 m/s |
| one scene tells how good we are | another ground | 30 false finds become 300 | repeat with the city |
| a piece is a plume | large clouds fall into crumbs | 37 pieces of 12 plumes | join pieces before you count |

If you remember one thing: **a second test should look at something that the first one didn't see.**

That's the chapter. What survives here is a plume, as far as one picture can tell. In chapter 19 we ask how much comes out of it every hour.

(ftm-whole-words)=
## Words and symbols

:::{dropdown} Words

- **Candidate**: a connected piece above the filter's line.
- **Known**: it touches, or nearly touches, an outline that Carbon Mapper published. In this chapter that's our truth, and it isn't perfect.
- **Nearly chosen**: places that pass a line at 80 % of the candidates' line, but not the line itself, [18.4](#ftm-null).
- **Operator**: in plumax, an object that holds all settings of a step. You call it with data, and it gives data back.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The published plumes are by Carbon Mapper and come with Planet's scenes. The wind comes with them, from the IFS model of ECMWF.
