---
title: "18.3 · The absorption-shape test"
subtitle: "Follow the methane · is it real?"
short_title: "18.3 Absorption-shape test"
description: "Divide the light of a candidate by the light of the same ground next to it. What's left is a smooth curve and the fingerprint of the gas, if there's any. One number says how well the fingerprint fits. Under 0.3 we found no false one, but most real leaks don't get there either."
label: "ftm-ratio"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "ratio spectrum", "absorption", "Legendre polynomials", "Tanager-1", "EMIT"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A filter asks how much. This test asks what. It pairs pixels of a candidate with pixels of the same ground beside it, divides one by the other, and fits a smooth curve times methane's absorption. The misfit is 0 if the rest looks like methane and 1 if it doesn't. In three scenes none of 90 false finds comes below 0.3, which is the line that EMIT's vetting uses. So it's a very clean test. But only 184 of 533 finds of our own leaks come below it, and in the fields 33 of 151. The smoothness of the curve decides how much gas you read: a stiff one gives 20,000 ppm·m in a solar park.

+++

(ftm-ratio-problem)=
## The problem

In [18.2](#ftm-seeds) we chose two groups of pixels. The **seeds** are the strongest pixels of the candidate, and the **pool** is calm ground next to it. Now we want to know if the difference between them is methane.

The filter has looked at this already. But it can only say how far a pixel goes in the *direction* of methane. A dark roof goes far in every direction, so it also goes a bit in this one. It's like a water mass and its salinity: 35.2 alone doesn't tell you where the water comes from. You need the temperature too, and best of all the whole profile.

**Does what's missing in the light have methane's shape, in all 56 or 57 channels?**

### Running example: two plumes and three impostors

Plume D in the Syrian desert is strong, 180 pixels. The faint cloud around plume H has 362 pixels and less than a third of the gas. Against them stand crushed stone in the desert, dark water in the city, and the solar park in the fields. You know them from [18.1](#ftm-fools).

(ftm-ratio-idea)=
## The idea

**ELI5: two photos of the same wall.** Somebody hung a thin curtain in front of a wall. You have a photo with the curtain and one without, and the wall has an ugly pattern. Divide one photo by the other. The pattern is gone, and you see only the curtain. But the two photos must show the *same* wall. If they don't, you see the difference between two walls.

:::{important} The ratio and what it's made of

$$
\mathbf{r} = \frac{\langle \mathbf{y}_i \rangle_{i \in \mathcal{I}}}{\langle \mathbf{y}_j \rangle_{j \in \mathcal{O}}}
\approx \mathbf{p} \odot \mathbf{t}(\Delta X)
$$ (ftm-ratio-eq-model)

$\mathbf{y}$ is light, $\mathbf{p}$ is a smooth curve for what the two grounds don't share, and $\mathbf{t}$ is the share of light that methane lets through.
:::

The Sun, the water vapour and the methane that's always in the air are in both lines of the fraction. They cancel. That's why this test needs no model of the air, except for $\mathbf{t}$ itself.

::::{figure}
:label: fig-ftm-ratio-test

:::{anywidget} figures/ratio.mjs
:css: figures/start.css

{
  "figure": "test",
  "alt": "Above, a ratio spectrum and the smooth curve. Below, the ratio over the curve and the gas that fits best. For plume D they lie on top of each other, with a misfit of 0.09. For the solar park the ratio wiggles and the gas doesn't follow, 0.90"
}
:::

Go from plume D to the solar park.
::::

Plume D is a textbook case. Every dip of methane is there, at the right place and with the right depth, and that's with 52 pairs of pixels. The faint cloud has 1,110 ppm·m and it's still clear.

Now the solar park. Its ratio moves *more* than plume D's, which is why the filter liked it. But the ups and downs are at the wrong wavelengths. Some of them overlap with methane, and still no amount of methane makes the whole pattern.

(ftm-ratio-steps)=
## Step by step

:::{prf:algorithm} The absorption-shape test
:label: ftm-ratio-alg

**Input:** seeds $\mathcal{I}$, pool $\mathcal{O}$, the light, and a table of $\mathbf{t}$ for many amounts of gas.

1. Pair each seed with the pool pixel that looks most like it, in the channels **without** methane. Each pool pixel is used once.
2. Keep the better half of the pairs.
3. Add up both sides and divide: $\mathbf{r}$.
4. For each amount of gas in the table, find the best smooth curve. Keep the amount with the smallest squared misfit.
5. Take out the curve, $\mathbf{q} = \mathbf{r} \oslash \mathbf{p}$, and compute the misfit.
:::

$$
D = \frac{\langle\, | \mathbf{q} - \mathbf{t}(\hat{\Delta X}) | \,\rangle}{\langle\, | \mathbf{q} - \bar{q} | \,\rangle}
$$ (ftm-ratio-eq-misfit)

Below the line is how much the ratio moves at all. Above it is how much is left when the gas is taken out. So $D$ is the **share that methane doesn't explain**. It's 0 for a perfect plume. If no gas helps, $D$ is 1.

In the original work it's called $D_\text{norm}$ [@xiang2024], and EMIT's automatic search uses it with a line at 0.3 [@ruzicka2026]. In radtrax the steps are `pair_pixels`, `ratio_spectrum`, `fit_transmittance` and `d_norm`, and `vet_candidate` in `plumax.vetting` runs them all.

(ftm-ratio-pairs)=
### Why pair?

You could divide the mean of the seeds by the mean of any pool pixels. To see what pairing is good for, we take places **without gas** and do both. A perfect ratio would be flat there.

::::{figure}
:label: fig-ftm-ratio-pairs

:::{anywidget} figures/ratio.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "How much a ratio without gas scatters from channel to channel, after the smooth curve. Desert 0.14 percent with pairs that look alike and 0.20 by lot. City 0.29 and 0.35. Fields 0.42 and 0.55"
}
:::

The dot is the middle place, the bar holds half of them.
::::

Pairs that look alike leave 0.14 % in the desert, and pairs by lot 0.20 %. It's better everywhere, by 16 to 27 %. That's less than we'd hoped. The reason is the smooth curve: it has already repaired most of what bad pairs do. *Before* the curve, the pairs win by a factor of 2.4 in the desert and 4.4 in the fields.

Compare that with the signal: 1,000 ppm·m takes about 2 % of the light in the deepest channel. So in the desert the ground isn't the problem any more. In the fields, every small plume has to fight against it.

(ftm-ratio-dip)=
## How much gas?

::::{figure}
:label: fig-ftm-ratio-dip

:::{anywidget} figures/ratio.mjs
:css: figures/start.css

{
  "figure": "dip",
  "alt": "The squared misfit for each amount of gas, over the misfit without gas. Plume D has a deep valley at 3,790 ppm m. For crushed stone the curve rises almost from the start"
}
:::

A deep valley means that this amount of gas is much better than none.
::::

Plume D has a valley that goes down to 5 %. For crushed stone the best amount makes the fit better by 0.4 %, and from there it's a hill.

One warning about the amounts. The test reads 3,790 ppm·m, and that's the mean of some of the *strongest* pixels. It isn't the plume's mean, and you can't make an emission rate out of it. That's the job of chapters [19](https://jejjohnson.github.io/plumax/tutorials/#ftm-ch19) and up.

(ftm-ratio-curve)=
## How smooth is smooth?

Here's the one setting that matters. The curve is a polynomial, and its degree says how wavy it may be. Degree 1 is a straight line, and each step allows one more bend. EMIT's code uses degree 2, a parabola. EMIT fits other channels than we do. For our window from 2,110 to 2,390 nm, a parabola is too stiff.

Go back to [the first figure](#fig-ftm-ratio-test), take the solar park and press *degree 2*. The best amount is **19,970 ppm·m**, the end of our table. The park's light bends more than a parabola can, and methane is the only other bent thing in the fit. So methane has to do the bending.

::::{figure}
:label: fig-ftm-ratio-kinds

:::{anywidget} figures/ratio.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "The misfit of every candidate in three scenes. All but two of the false finds lie between 0.5 and 1. In the desert and the city most of our strong leaks lie under 0.3, in the fields many don't, and weak ones are spread from 0.3 to 1. Published pieces lie anywhere between 0.1 and 1"
}
:::

Each stroke is a candidate. The dashed line is at 0.3.
::::

With degree 2, a leak has a lower misfit than a false find in 86 % of the pairs in the desert, 85 % in the city and 87 % in the fields. With degree 7 it's 90, 91 and 91 %. Between 4 and 10 nothing much changes, so we stay with 7.

Why not 20? Because at some point the curve can draw methane's dips by itself. Then a real plume looks like "no gas needed".

(ftm-ratio-clean)=
## Clean, and strict

Now look at the strokes themselves. These are all candidates of three scenes, with 533 finds of our leaks.

- **No false find is under 0.3**, out of 90. But it's close: the lowest ones have 0.36 and 0.40. After that it's 0.54.
- **Strong leaks often are.** Of the finds of 1,190 kg/h, 46 of 55 pass in the desert, 38 of 61 in the city and 29 of 77 in the fields.
- **Most weak leaks aren't.** At 344 kg/h it's 8 of 68, 3 of 25 and 0 of 16.

So if a candidate is under 0.3, that's strong evidence. Between 0.6 and 0.7 the test says **nothing**: 12 % of our leaks lie there, and 12 % of the false finds. Above 0.9 it speaks against methane, with 3 % of the leaks and 40 % of the false finds.

And the published plumes? Only 6 of 37 pieces in the desert pass. The pieces are often rims and tails of large clouds, with little gas. The bodies of D, E, G, H and I pass, and B does by a hair.

Where does the 0.3 come from? It was chosen for EMIT, with its noise, its pixels and its channels. There's no reason why it should fit this instrument. The next page finds a line from the scene itself.

(ftm-ratio-code)=
## The code

We build two grounds that don't share the same curve, and put gas over one. Then we fit with a stiff curve and a flexible one. It needs radtrax.

:::{dropdown} Gas or curve?
```python
import jax.numpy as jnp
import numpy as np
from radtrax.retrieval.absorption import d_norm, fit_transmittance

nm = np.linspace(2110, 2390, 57)
x = (nm - nm.mean()) / (nm[-1] - nm[0]) * 2             # from -1 to 1
# A stand-in for methane: two broad bands and narrow lines on top, per 1,000 ppm m
k = 0.006 * np.exp(-(((nm - 2200) / 20) ** 2)) + 0.018 * np.exp(-(((nm - 2330) / 45) ** 2))
k = k * (1 + 0.6 * np.cos(2 * np.pi * nm / 23))
grid = np.linspace(0, 20, 401)                            # 1,000 ppm m
table = np.exp(-grid[:, None] * k)

rng = np.random.default_rng(0)
bent = 1 + 0.02 * x - 0.06 * np.exp(-(((nm - 2330) / 60) ** 2))  # the two grounds differ like this
for words, gas in (("no gas", 0.0), ("1,500 ppm m", 1.5)):
    ratio = bent * np.exp(-gas * k) + 0.002 * rng.normal(size=nm.size)
    for degree in (2, 7):
        fit = fit_transmittance(jnp.asarray(ratio), table, grid, nm, degree=degree)
        print(f"{words:12s} degree {degree}: {1000 * float(fit.delta):6.0f} ppm m, "
              f"misfit {float(d_norm(ratio, fit)):.2f}")
```
:::

(ftm-ratio-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| seeds and pool show the same ground | the source is on a pad, a roof or a road | a ratio with features of concrete | pair more strictly, keep fewer pairs |
| the rest is smooth | carbonates, plastics, plants: narrow dips of their own | a misfit near 1, though there's gas | fit that material too |
| the pool has no gas | a plume in a cloud of old gas | amounts that are too low | a larger box, all candidates left out |
| only methane absorbs | flares, water, CO₂ from the same stack | wiggles that aren't methane's | fit the other gas along, [13.7](#ftm-several-gases) |
| 0.3 is the line | other sensors, other noise | real leaks thrown away | [18.4](#ftm-null) and [18.9](#ftm-decide) |

If you remember one thing: **a low misfit is strong evidence for methane, a middling one says little.**

Next, in [18.4](#ftm-null), we ask the scene how often nothing looks like something.

(ftm-ratio-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathcal{I}, \mathcal{O}$ | the seeds and the pool, in pairs | — | — |
| $\mathbf{y}$ | the light of a pixel | $\mathbb{R}^{D_b}$ | W m⁻² sr⁻¹ µm⁻¹ |
| $\mathbf{r}$ | the ratio | $\mathbb{R}^{D_b}$ | — |
| $\mathbf{p}$ | the smooth curve, Legendre polynomials | $\mathbb{R}^{D_b}$ | — |
| $\mathbf{t}(\Delta X)$ | the share of light that the gas lets through | $(0, 1]^{D_b}$ | — |
| $\mathbf{q}$ | the ratio without the curve | $\mathbb{R}^{D_b}$ | — |
| $D$ | the misfit, $D_\text{norm}$ in the papers | $\mathbb{R}_{\ge 0}$ | — |

:::

:::{dropdown} Words

- **Ratio spectrum**: light over the candidate, divided by light over the same ground without it, for each channel.
- **Degree**: how many bends the smooth curve may have.
- **Legendre polynomials**: a set of curves from flat to wavy that don't get in each other's way in a fit.
:::

There's more on the theory on [plumax's vetting page](../theory/plume_vetting.md) and [radtrax's page on the absorption test](https://jejjohnson.github.io/radtrax/absorption-test/). An older notebook vets [a small simulated scene](../notebooks/vetting/01_vetting_one_scene.ipynb) with the same functions. The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes are by Carbon Mapper and come with Planet's scenes.
