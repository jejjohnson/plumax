---
title: "13.3 · Local windows, and one filter per detector column"
subtitle: "Follow the methane · find the gas"
short_title: "13.3 Windows and columns"
description: "Sort the pixels by where they are: a window that moves, or a background for each column of the detector. Over Dutch fields the columns help, the windows don't, and sorting by kind beats both. A window also sees part of the plume as ground, and we measure how much."
label: "ftm-local-windows"
date: "2027-01-01"
keywords: ["methane", "matched filter", "moving window", "detector column", "stripes", "push broom", "farmland", "Tanager-1", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

Ground near a pixel is often like the pixel, so why not learn the background from its neighbours? Over the fields of Flevoland we tried it in every way we could think of. A window of 15 by 15 pixels takes 42 % of a plume's gas away, and finds *fewer* leaks than one average for the scene. Detector columns are different: there the reason is the instrument, and a zero for each column takes the leak we find from 757 to 583 kg/h. Sort by the kinds of ground from 13.1 on top of the zeros, and it's 285. The best gives every kind its own zero in each column, 259. Here it matters more *what* the ground is than where.

+++

(ftm-local-windows-problem)=
## The problem

[13.1](#ftm-clusters) sorted pixels by their colours. You can also sort them by **place**, in two ways.

**By neighbourhood.** Soil changes across a region, haze thickens towards the coast. So compare a pixel only with the ones around it. It's what you do when you take a running mean of 300 km off a map of sea level to see the eddies.

**By detector column.** Tanager-1 is a push broom: a row of detector elements, each of which draws one column of the picture as the satellite flies. Every element has its own small errors, and they show up as stripes along the flight.

**Does a background from nearby pixels beat one from similar pixels?**

### Running example: fields in Flevoland

Tanager-1 saw Flevoland in the Netherlands on 26 April 2025: 300 by 300 pixels, with dark wet soil next to bright crops, sharp edges, and few clouds. There's no leak that we know of. It's the worst case for one background, because the fields differ so much, and we chose it for that.

(ftm-local-windows-idea)=
## The idea

**ELI5: is this house expensive?** Compare it with the whole country, and every house in the city looks expensive. Compare it with its street, and you see the odd one out. But if the rich family owns half of the street, they look normal. And if the street crosses from the old town to the harbour, the average of both tells you about neither.

The first "but" is a plume in its own window. The second is a window on the edge of two fields.

:::{prf:algorithm} A background by place
:label: ftm-local-windows-alg

**Input:** ln(light) of a scene, and methane's fingerprint.

1. Take a zero for each detector column away ([Step 1](#ftm-local-windows-step-1)).
2. Take the mean of each pixel's window away, if at all ([Step 2](#ftm-local-windows-step-2)).
3. Check how much of a plume the window takes with it ([Step 3](#ftm-local-windows-step-3)).
4. Compare with kinds of ground, on leaks that you put in ([Step 4](#ftm-local-windows-step-4)).
:::

(ftm-local-windows-place)=
## Columns and windows

(ftm-local-windows-step-1)=
### Step 1: A zero for each column

Subtract from each column its own mean, channel by channel. That's 300 means, one for each column of the cut, each from 300 pixels.

:::{important} A zero per column, a mean per window

$$
\begin{aligned}
\mathbf{x}'_{rc} &= \mathbf{x}_{rc} - \frac{1}{D_r} \sum_{r'} \mathbf{x}_{r'c}
\\
\mathbf{x}''_{rc} &= \mathbf{x}'_{rc} - \frac{1}{|\mathcal{W}|} \sum_{(r', c') \in \mathcal{W}(r, c)} \mathbf{x}'_{r'c'}
\end{aligned}
$$ (ftm-local-windows-eq-means)

The first line is the zero of the column, the second the mean of the window. $r$ is the row and $c$ the column, and $D_r$ is the number of rows. $\mathcal{W}(r, c)$ is the square of pixels around $(r, c)$. In both cases one covariance is learned from everything that's left.
:::

::::{figure}
:label: fig-ftm-local-windows-maps

:::{anywidget} figures/local_windows.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "A photo of fields above a map of scores. With one filter the map has stripes along the flight and some fields stand out. With zeros per column the stripes are gone. With a window the edges of roads and fields remain. With kinds of ground the fields vanish. With kinds and zeros the map is nearly even"
}
:::

Step through the five ways. None of what you see is methane that we know of.
::::

Read each column's zero with the filter's weights, and the stripes have a spread of 527 ppm·m. The zeros take them out, and the leak that we find half of the time goes from 757 to 583 kg/h.

**Why not a whole filter for each column?** Then every column has its own covariance, from 300 pixels and for 57 channels. We did it, with the instrument's noise added as [12.3](#ftm-covariance) recommends, and it gets 546. One filter for every 10 columns gets 574, for every 50 columns 595. So the extra covariances bring a little here, where in the desert they brought nothing. Most of the gain is still in the zeros.

(ftm-local-windows-step-2)=
### Step 2: A window that moves

Now take the mean of each pixel's neighbours away. Move the window along, and you have a background that follows the landscape.

Look at the map again. The fields fade, but their edges don't. At the edge, the window holds two fields, and its mean is a field that doesn't exist. And fields in Flevoland are a few hundred metres wide: ten pixels or so. Nearly every window sees an edge.

(ftm-local-windows-step-3)=
### Step 3: The plume in its own window

The window's mean contains the plume. That's the loss $n/N$ of [13.2](#ftm-how-many-clusters), for each pixel anew.

::::{figure}
:label: fig-ftm-local-windows-window

:::{anywidget} figures/local_windows.mjs
:css: figures/start.css

{
  "figure": "window",
  "alt": "The share of a plume's gas that is left against the width of the window. It is 19 percent for 5 pixels, 58 for 15, 81 for 31 and 88 for 61. Without the 9 by 9 pixels in the middle it is 70 percent for 15. The second view shows that no window finds smaller leaks than one average for the scene"
}
:::

Then look at the leak that's found. The dashed line has no window at all.
::::

A window of 5 by 5 leaves 19 % of the gas, one of 15 by 15 leaves 58 %. You can leave out the middle of the window, a *guard*. With 9 by 9 pixels left out, the window of 15 leaves 70 %. It helps a little, because a plume is longer than any guard that still leaves neighbours to learn from.

And what do we get for it? Nothing. The best window is the largest, 61 pixels, with 615 kg/h. Without a window it's 583.

**One window fails completely.** radtrax's `adaptive_window_background` learns a mean and a *variance* for each channel in the window, and nothing about how the channels move together. Here it needs a line at 19 noises to keep the false finds at ten, and then no leak up to 3,000 kg/h is found half of the time. The brightness moves all the channels at once, and a filter that doesn't know this takes brightness for gas. The function's place is ground where the brightness is already gone.

(ftm-local-windows-kinds)=
## Place against kind

(ftm-local-windows-step-4)=
### Step 4: Ask the leaks

::::{figure}
:label: fig-ftm-local-windows-ways

:::{anywidget} figures/local_windows.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "The leak that is found half of the time, for twelve ways to learn the background. One filter needs 757 kilograms an hour. A zero or a filter per column needs 546 to 595. Windows need 615 to 703. Zeros and then a filter for each kind of ground need 285, and with a zero for each kind and column 259"
}
:::

Orange ways know the kind of ground. The bars hold 8 of 10 redraws of the leaks.
::::

| Background from | Leak found half of the time, kg/h |
|:--|--:|
| the whole scene | 757 |
| the whole scene, a zero per column | 583 |
| each detector column by itself | 546 |
| windows of 31 by 31 | 652 |
| a zero per column, then four kinds | 285 |
| a zero per column, then four kinds and the mean of a window of 31 | 272 |
| **four kinds, with a zero for each kind and column** | **259** |

There's a clear winner. A pixel of wet soil is like other wet soil three kilometres away, and nothing like the wheat next to it. Compare 583 with 285: that's what the kinds do. Once they're sorted, place adds little. The window brings 13 kg/h more and a zero for each kind and column 26, and the bars of the last three rows overlap. (As in 13.1, the kinds were fitted once, without the leaks.)

The last row is a zero for each *pair* of kind and column, as long as ten pixels share it. Why might it help? An element of the detector can err differently on dark light and on bright light. That's a guess, and the bars are too wide to lean on it.

**When would a window win?** When the ground changes smoothly and the plume is small next to the window: open ocean, a plain under drifting haze, a large desert. Measure it on your scene, in the way of Step 4.

(ftm-local-windows-code)=
## The code

The block runs as it is, on a ground whose brightness changes from pixel to pixel and a detector with stripes.

:::{dropdown} Stripes, zeros and a window
```python
import jax
import numpy as np
from radtrax.retrieval.matched_filter import (
    adaptive_window_background, apply_adaptive_mf, apply_image, estimate_cov_empirical,
)

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
B, H, W = 20, 80, 60
t = -2e-5 * np.abs(np.sin(np.linspace(0, 9, B)))               # (B,), per ppm m

# brightness that changes from pixel to pixel, a zero for each detector column, and noise
cube = rng.normal(size=(H, W, 1)) * 0.1 + rng.normal(size=(1, W, B)) * 0.006
cube = cube + rng.normal(size=(H, W, B)) * 0.004               # (H, W, B)


def read(x):
    """One mean and one covariance for everything."""
    mean = x.reshape(-1, B).mean(0)
    return np.asarray(apply_image(x, mean, estimate_cov_empirical(x, mean), t))


mean, variance = adaptive_window_background(cube, window_size=15, guard_size=5)
own = np.asarray(apply_adaptive_mf(cube, mean, variance, t))   # a variance per channel
print(f"one filter                 {read(cube).std():6.0f} ppm m")
print(f"a zero for each column     {read(cube - cube.mean(0)).std():6.0f}")
print(f"window, channel by channel {own.std():6.0f}")
```
:::

(ftm-local-windows-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a plume crosses many columns | the wind blows along the flight | the column's zero eats it | one average for the scene, [13.4](#ftm-two-passes) |
| a column has hundreds of clean pixels | short scenes, clouds | noisy zeros | one zero for a few columns |
| the ground is smooth in the window | fields, roads, coasts | edges in the map | kinds of ground |
| the detector's errors stay the same along the flight | long strips | stripes that fade in and out | zeros for pieces of the strip |

If you remember one thing: **sort the ground by what it is, and the detector by where it is.**

Next, in [13.4](#ftm-two-passes), we take the plume out of its own background.

(ftm-local-windows-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}_{rc}$ | the logarithm of the light of the pixel in row $r$ and column $c$ | $\mathbb{R}^{D_b}$ | — |
| $D_r$ | how many rows | 300 | — |
| $D_b$ | how many channels | 57 | — |
| $\mathcal{W}(r, c)$ | the window around a pixel | 5² to 61² pixels | — |

:::

:::{dropdown} Words

- **Push broom**: a camera with one row of detectors that is moved over the ground.
- **Stripe**: a false signal that stays in one detector column.
- **Guard**: pixels in the middle of a window that aren't used.
- **Zero of a column**: the mean of its clean pixels.
:::

`adaptive_window_background` and `apply_adaptive_mf` are in radtrax. The filter per column and the window's mean with a full covariance are in the report. The fits and the drawing code are in GeoBench, in [`reports/ftm-advanced-filters/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-advanced-filters). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
