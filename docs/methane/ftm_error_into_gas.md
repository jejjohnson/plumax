---
title: "14.6 · Carry the background's error into the gas"
subtitle: "Follow the methane · find the gas"
short_title: "14.6 The error in the gas"
description: "The background is a guess, and its error goes straight into the gas. With the camera's noise alone, a third of the 95 % ranges hold the truth. With the background's error, 93 % do. But neighbours err together, so the kilograms of a whole plume are three times less sure than the sum of its pixels says: ± 40 kg and not ± 15."
label: "ftm-error-into-gas"
date: "2027-01-01"
keywords: ["methane", "uncertainty", "error propagation", "covariance", "spatial correlation", "calibration", "integrated mass enhancement", "Tanager-1", "Flevoland"]
---

+++ {"part": "abstract"}

A background is never right. What it misses is read as gas, in every pixel. This page follows that error from the light to the kilograms, over fields where there's no leak, so that everything we read is error. First one pixel. If you count only the camera's noise, your error bar is six times too small. Put the background's error next to it, as another day shows it, and it nearly fits. Then a whole plume of 1,700 pixels. If every pixel erred on its own, most of it would average out. But neighbouring pixels have the same ground, so they err together, and the total is three times less sure than the usual sum says. We can measure how far the errors reach on another day, and then the error bar holds.

+++

(ftm-error-into-gas-problem)=
## The problem

Somebody reads your map and asks two questions. Is there gas in this pixel? And how many kilograms are in the plume?

Both answers need an error bar. In [14.2](#ftm-other-bands) the background was off by 1.7 % of the light, and a strong plume takes a few percent in its best bands. So the background isn't a detail. **How does an error in the light of the ground become an error in kilograms of gas?**

You've met this question if you ever computed the transport of a current from a section of moorings. The error of each speed is easy. The error of the sum isn't, because one eddy can sit on three moorings at once, and then all three are wrong in the same direction.

### Running example: a leak that isn't there

The fields of Flevoland on 26 April 2025, with the background of [14.2](#ftm-other-bands): forty patterns and a straight line. We know of no leak, so the true excess is zero, and any gas is false. 83,466 pixels, and 400 places where we lay the outline of a plume and add up what's inside. We also have the same fields a week later, on 3 May. From that day we learn how large the errors are, so that we don't test an error bar on the pixels that made it.

(ftm-error-into-gas-idea)=
## The idea

**ELI5: guessing the weight of apples.** You guess the weight of a hundred apples by eye. Sometimes you're 10 g too high, sometimes 10 g too low. Add them all up and the errors nearly cancel. But what if you don't know that this sort is heavier than the one at home? Then you're too low for *every* apple, and nothing cancels. A hundred apples don't make you any surer than one.

The camera's noise is the first kind of error. The background is partly the second kind. All pixels of a field have the same soil, and the background gets them wrong together.

:::{prf:algorithm} From the background's error to the kilograms
:label: ftm-error-into-gas-alg

**Input:** the background's error on clean pixels, and the fingerprint $\mathbf{t}$ of methane.

1. Add the background's covariance to the camera's noise, and get the error of one pixel ([Step 1](#ftm-error-into-gas-step-1)).
2. Measure how the false gas of two pixels goes together, by their distance ([Step 2](#ftm-error-into-gas-step-2)).
3. Check it on squares of pixels ([Step 3](#ftm-error-into-gas-step-3)).
4. Add up over every pair of pixels in the plume ([Step 4](#ftm-error-into-gas-step-4)).
:::

(ftm-error-into-gas-pixel)=
## One pixel

(ftm-error-into-gas-step-1)=
### Step 1: Two errors, one error bar

What's left of the light after the background has two errors in it. The camera's noise has the covariance $\mathbf{R}$. It's different in every band, and the bands don't know of each other. The error of the background has the covariance $\mathbf{V}$, and its bands go wrong together.

::::{figure}
:label: fig-ftm-error-into-gas-bands

:::{anywidget} figures/error_into_gas.mjs
:css: figures/start.css

{
  "figure": "bands",
  "alt": "The typical error in the 36 bands from 2,196 to 2,374 nanometres. All that the background misses rises from 0.9 to 3.0 percent of the light. The camera's noise alone rises from 0.8 to 2.7. Below, how the error at 2,320 nanometres goes together with the other bands: little with those at 2,200, and about 0.6 with all bands beyond 2,270"
}
:::

Point at a band to see which others err with it.
::::

The matched filter of [12.1](#ftm-matched-filter-step-4) takes both, and its variance comes for free:

:::{important} The error of the gas in one pixel

$$
\begin{aligned}
\sigma_\alpha^2 &= \left( \mathbf{t}^\top (\mathbf{R} + \mathbf{V})^{-1} \mathbf{t} \right)^{-1}
\end{aligned}
$$ (ftm-error-into-gas-eq-pixel)

$\mathbf{R}$ is the camera's noise and $\mathbf{V}$ the error of the background. On clean pixels you can't see them apart. You measure their sum, the covariance of what's left over. In [14.1](#ftm-four-backgrounds-step-2) and [14.2](#ftm-other-bands) we called that sum $\mathbf{V}$, and it's what every filter of this chapter uses.
:::

We try three error bars. The first knows only $\mathbf{R}$. The second has one $\mathbf{R} + \mathbf{V}$ for the whole scene, measured on 3 May. The third has one for each pixel, from the Gaussian process of [14.2](#ftm-other-bands-step-3).

::::{figure}
:label: fig-ftm-error-into-gas-bar

:::{anywidget} figures/error_into_gas.mjs
:css: figures/start.css

{
  "figure": "bar",
  "alt": "The false gas against the error bar, for ten groups of pixels. With the noise alone the error bar says 100 to 440 parts per million metre, and the false gas is 500 to 2,000. With one error bar for the scene all groups say 567 and the false gas runs from 330 to 1,160. With an error bar for each pixel the groups lie close to the diagonal"
}
:::

On the dashed line, the error bar is honest. Try all three.
::::

| The error bar knows | It says, ppm·m | The false gas is, ppm·m | In the 95 % range | Above 3 error bars |
|:--|--:|--:|--:|--:|
| the noise | ± 219 | ± 1,343 | 33 % | 1 in 4 |
| noise and background | ± 567 | ± 621 | 93 % | 1 in 115 |
| the same, pixel by pixel | ± 506 | ± 569 | 92 % | 1 in 140 |

**Look at the first row.** The error bar is six times too small. And something else has happened: the false gas itself has doubled. The weights of the filter come from the covariance too. Without $\mathbf{V}$ the filter doesn't know that the bands go wrong together, so it mistakes a brighter field for less gas. A wrong covariance gives you a worse answer *and* more trust in it.

**And the last column?** A normal law has 1 pixel in 740 above three error bars. We have five or six times as many. They're the roads and roofs of [14.4](#ftm-learned-ground-step-2). So don't read a single loud pixel as a leak, not even with a good error bar.

(ftm-error-into-gas-plume)=
## A whole plume

(ftm-error-into-gas-step-2)=
### Step 2: False gas has neighbours

Now many pixels. If their errors had nothing to do with each other, the mean of $n$ pixels would be $\sqrt{n}$ times surer than one. So: do they?

::::{figure}
:label: fig-ftm-error-into-gas-reach

:::{anywidget} figures/error_into_gas.mjs
:css: figures/start.css

{
  "figure": "reach",
  "alt": "A map of false gas with a visible road, some parcels and weak vertical lines. Below it, how the false gas of two pixels goes together against their distance. It drops from 1 to 0.15 for pixels side by side and 0.24 for pixels one above the other, then falls slowly and reaches about 0.02 after 300 metres. On 3 May the curves are nearly the same"
}
:::

Compare the two days.
::::

Two pixels side by side share 15 % of their error, and two pixels one above the other share 24 %. After 300 m it's 2 or 3 %. That looks harmless, doesn't it? Most of the error is the pixel's own.

Look at the second day. The crops have grown for a week, the Sun stands a bit higher, and the curves are nearly the same. So we can learn the reach on one day, and use it on another.

(ftm-error-into-gas-step-3)=
### Step 3: Does the mean get better?

We cut the scene into squares and take the mean of the false gas in each. If errors were alone, the line would fall like $1/\sqrt{n}$.

::::{figure}
:label: fig-ftm-error-into-gas-squares

:::{anywidget} figures/error_into_gas.mjs
:css: figures/start.css

{
  "figure": "squares",
  "alt": "The false gas in the mean of a square, against the side of the square, from 30 to 600 metres. It falls from 621 parts per million metre to 114. If every pixel erred on its own it would fall to 31. The line computed from the reach of the errors on 3 May lies on top of the measured one"
}
:::

Walk along the sides, from one pixel to 600 m.
::::

With squares of 600 m, 400 pixels, the mean should be off by 31 ppm·m. It's off by 114. **So 400 pixels are worth about as much as 30 independent ones.**

How can 15 and 24 % do that? Each pair of pixels adds only a little. But a square of 400 pixels has 80,000 pairs, and most of the little bits have the same sign. So a weak correlation that reaches far costs more than a strong one that stops at the next pixel.

(ftm-error-into-gas-step-4)=
### Step 4: The kilograms

The gas in a plume is the sum over its outline. Chapter 19 turns that sum into kilograms an hour. Its error needs every pair of pixels in the outline:

:::{important} The error of a sum

$$
\begin{aligned}
\sigma_M^2 &= (m A)^2 \sum_{i} \sum_{j} C(i - j)
\end{aligned}
$$ (ftm-error-into-gas-eq-sum)

$C(i - j)$ is the mean product of the false gas of two pixels that far apart, $A$ the area of a pixel, and $m$ the kilograms of methane on a square metre for 1 ppm·m. If $C$ is zero except for $i = j$, you get the usual $\sqrt{n}$.
:::

We lay the outline of the plume of [14.1](#ftm-four-backgrounds) at 400 places. That's a leak of 3,000 kg an hour, with 940 kg of methane in 1,700 pixels. But we don't put any gas in. We just add up what we'd read there.

::::{figure}
:label: fig-ftm-error-into-gas-total

:::{anywidget} figures/error_into_gas.mjs
:css: figures/start.css

{
  "figure": "total",
  "alt": "A histogram of the false gas summed over the plume's outline at 400 places. It spreads over 120 kilograms to both sides. The narrow curve for pixels that err on their own covers only the middle. The wide curve with the reach of the errors covers all of it, and is a bit too wide"
}
:::

400 plumes that aren't there.
::::

| | Error of the total | Places inside the 95 % range |
|:--|--:|--:|
| what it is | ± 40 kg | |
| every pixel on its own | ± 15 kg | 52 % |
| with the reach, learned on 3 May | ± 54 kg | 99 % |

The usual sum says ± 15 kg. It's wrong by a factor of three, and only half of its ranges hold the truth. With the reach it's ± 54, a bit too careful. But take the 40 with a grain of salt as well. Only about fifty of these outlines fit into the scene side by side, so the 400 places overlap a lot.

**Does it matter?** For this leak, no: 40 kg are 4 % of 940. Now take a leak ten times smaller, 300 kg an hour. In the same pixels it has 94 kg. With ± 15 you'd call it certain, more than six error bars. With ± 40 it's a bit more than two. One is a phone call to the operator. The other is a second look.

The error bar for each pixel doesn't save you here. Summed up as if they were alone, the error bars of the Gaussian process say ± 12 kg, and the truth is ± 40. It knows *which* pixels are bad, but not that they're bad together.

(ftm-error-into-gas-code)=
## The code

A made-up map of false gas, the products at each distance with a Fourier transform, and the sum over an outline.

:::{dropdown} The error of a sum, with neighbours
```python
import numpy as np

rng = np.random.default_rng(0)
side = 256                                                    # pixels of 30 m

# a made-up map of false gas: errors with a reach of a few pixels, and noise of each pixel
k = np.hypot(np.fft.fftfreq(side)[:, None], np.fft.fftfreq(side))
draw = lambda: np.fft.ifft2(np.fft.fft2(rng.normal(size=(side, side))) * np.exp(-0.5 * (k * 2 * np.pi * 4) ** 2)).real
ground = draw()
gas = 400 * ground / ground.std() + 450 * rng.normal(size=(side, side))            # ppm m

# 1. how the errors of two pixels go together, by their distance
f = np.fft.fft2(gas - gas.mean())
products = np.fft.ifft2(abs(f) ** 2).real / side**2           # at lag (row, column)
print("one pixel: ±", round(gas.std()), "ppm m; the next pixel shares", round(products[0, 1] / products[0, 0], 2))

# 2. the sum over an outline, 5 pixels wide and 40 long
row, column = np.indices((5, 40)).reshape(2, -1)
n = row.size
alone = np.sqrt(n) * gas.std()
together = np.sqrt(products[row[:, None] - row, column[:, None] - column].sum())

# 3. what the sum really does, on many empty places
sums = [gas[r : r + 5, c : c + 40].sum() for r in range(0, side - 5, 5) for c in range(0, side - 40, 40)]
kg = 30.0**2 * 6.5e-7                                         # one pixel with 1 ppm m holds that much methane
print(f"each pixel on its own: ± {kg * alone:.0f} kg,  with their reach: ± {kg * together:.0f} kg,  in truth: ± {kg * np.std(sums):.0f} kg")
```
:::

It prints ± 602 ppm·m for one pixel, and 0.43 for the neighbour. Each pixel on its own would give ± 5 kg, and with the reach of the errors it's ± 25. In truth it's ± 26.

(ftm-error-into-gas-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| clean pixels tell the error under the plume | the plume lies over a town in the middle of fields | too small an error bar | learn it on similar ground, or from the process |
| the errors have the same reach everywhere | large parcels here, gardens there | some totals far off | a reach for each kind of ground |
| the day to learn from is like today | another season, snow, a flood | the squares of Step 3 don't fit | learn it on today's clean part |
| the reader is right on average | the background has eaten the gas, as in [14.1](#ftm-four-backgrounds-step-4) | a good error bar around a wrong number | test with implanted plumes |
| the outline is known | always: you draw it on the noisy map | the sum is too large, because loud pixels get in | [chapter 17](#ftm-ch17) |

If you remember one thing: **noise averages out. A wrong background doesn't.**

With that, the background is done. You can make one in four ways, keep the gas out of it, and say what its error costs in kilograms. [Chapter 17](#ftm-ch17) draws the outline, and [chapter 19](#ftm-ch19) turns the kilograms into a leak.

(ftm-error-into-gas-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{t}$ | the fingerprint of methane: how the logarithm of the light falls with the gas | $(36,)$ | (ppm·m)⁻¹ |
| $\mathbf{R}$ | the covariance of the camera's noise | $(36, 36)$ | — |
| $\mathbf{V}$ | the covariance of the background's error | $(36, 36)$ | — |
| $\sigma_\alpha$ | the error of the gas in a pixel | scalar | ppm·m |
| $C(i - j)$ | the mean product of the false gas of two pixels, by their distance | scalar | (ppm·m)² |
| $A$ | the area of a pixel, 900 m² | scalar | m² |
| $m$ | the methane in 1 ppm·m, $6.5 \times 10^{-7}$ | scalar | kg m⁻² (ppm·m)⁻¹ |
| $\sigma_M$ | the error of the total | scalar | kg |

:::

:::{dropdown} Words

- **False gas**: gas that is read where there isn't any. We give its standard deviation.
- **Error bar**: how far off we think we are. Here always one standard deviation.
- **95 % range**: 1.96 error bars to each side.
- **Reach**: the distance over which two pixels still err together.
- **Outline**: the pixels where the made-up plume has more than 500 ppm·m.
- **Honest (calibrated)**: an error bar that is as large as the errors turn out to be.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-background/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background). The scenes are Tanager-1 open data, © Planet Labs PBC, CC BY 4.0.
