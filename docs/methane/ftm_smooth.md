---
title: "17.1 · Smooth first: Gaussian, median and total variation"
subtitle: "Follow the methane · draw the plume"
short_title: "17.1 Smooth first"
description: "A plume in a filter's map is a smudge among speckles. Before you cut it out, you squint. Three ways to squint: a Gaussian blur, a median and total variation. On leaks that we put into a real desert, smoothing hardly helps to find a plume, but it helps a lot to draw it."
label: "ftm-smooth"
date: "2027-01-01"
keywords: ["methane", "smoothing", "Gaussian blur", "median filter", "total variation", "segmentation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

Chapters 12 to 16 made maps that say how much each pixel looks like methane. This chapter draws the plume: it decides, pixel by pixel, what belongs to it. The first step is to squint. We compare three ways to smooth a map, on 144 simulated leaks of each size in a real desert, and give each the same number of false pieces. A blur finds leaks no better than the raw map, because the desert's noise comes in patches that a blur doesn't remove. But it draws them much better. For a leak of 965 kg/h the overlap with the true plume goes from 0.34 to 0.53. Total variation, which flattens the noise and keeps the edges, gets 0.55 there and 0.73 for the largest leaks.

+++

(ftm-smooth-problem)=
## The problem

The matched filter of [12.1](#ftm-matched-filter) gives a map of scores. A score of 1 is one *noise*: the size of a normal wiggle in empty ground. In such a map you see a plume at once. But ask for its outline, and you're in trouble. Inside a plume of 548 kg/h, one pixel in six reads less than zero. Outside, thousands read more than two.

We need the outline, because the next chapters add up the gas inside it. Draw too little, and the leak looks small. Draw too much, and you add noise, or a neighbour's gas.

### Running example: leaks in the Syrian desert

The ground is the Tanager-1 scene of chapter 12, 320 by 607 pixels of about 39 m. We put ragged plumes into its light, as in [16.1](#ftm-implant), in a wind of 3 m/s and with leaks from 100 to 3,000 kg/h. Then we run the filter again. So we know the true gas in each pixel, and with it the right answer.

We call a pixel **plume** if its gas is more than 0.2 noises. No single pixel can show that little. But it's still a fifth of a noise, and it adds up. Our plumes end 1.2 km from their source, or a little more along a diagonal, so the true outlines have a straight cut at the far end.

(ftm-smooth-idea)=
## The idea

**ELI5: the stained tablecloth.** You've spilled coffee on a cloth with a fine pattern, and you want to cut out exactly the stain. So you squint. The pattern blurs, the stain stays. Squint too hard, though, and the stain's edge blurs as well.

A plume is wide and the speckles are small. An average over neighbours keeps what they share, the gas, and cancels what they don't, the noise. It's what you do to a sea level map from altimetry before you look for an eddy: a smoother with a length, which has to be shorter than the eddy.

:::{prf:algorithm} Smooth, then draw
:label: ftm-smooth-alg

**Input:** a map of scores $\mathbf{s}$, and ground that we trust to be clean.

1. Smooth the map: a blur, a median or total variation ([Step 1](#ftm-smooth-step-1), [Step 2](#ftm-smooth-step-2)).
2. Measure the noise that is left ([Step 3](#ftm-smooth-step-3)).
3. Put a line where the clean ground gives ten false pieces, and draw everything above it ([Step 4](#ftm-smooth-step-4)).
:::

(ftm-smooth-ways)=
## Three ways to squint

(ftm-smooth-step-1)=
### Step 1: Blur it

:::{important} A Gaussian blur

$$
(G_\sigma * \mathbf{s})_i = \sum_j w_{ij}\, s_j
$$ (ftm-smooth-eq-blur)

$$
w_{ij} \propto \exp\!\Big(\!-\frac{d_{ij}^2}{2\sigma^2}\Big)
$$

$d_{ij}$ is the distance between two pixels and $\sigma$ the width, both in pixels. The weights add up to one.
:::

Each pixel becomes an average of its neighbours, and near ones count more. In geotoolz it's `GaussianDenoise(sigma=1.25)`.

::::{figure}
:label: fig-ftm-smooth-blurs

:::{anywidget} figures/smooth.mjs
:css: figures/start.css

{
  "figure": "blurs",
  "alt": "A piece of desert of 80 by 80 pixels with a bent plume in it, for three sizes of leak. A slider smooths the map with a Gaussian blur, a median or total variation. At a width of 1.2 pixels the speckles turn to soft patches and the plume stands out along its whole length"
}
:::

Pull the slider from nothing to a lot. Somewhere on the way you see the whole plume, and further on you lose its tip.
::::

(ftm-smooth-step-2)=
### Step 2: Or keep the edges

A blur has no idea what an edge is. It carries gas out of the plume and noise into it. Two others do better:

- **The median** takes the middle value of a small window. One mad pixel can't move it.
- **Total variation** [@rudin1992] looks for a map that stays near the data and has as little up and down as possible:

$$
\min_{\mathbf{u}}\; \tfrac{1}{2}\|\mathbf{u} - \mathbf{s}\|^2 + \lambda \sum_i \|\nabla u_i\|
$$ (ftm-smooth-eq-tv)

$\mathbf{u}$ is the smoothed map and $\lambda$ the weight. Small wiggles cost a lot for what they gain, so they go. One clean jump costs the same as a slow ramp of the same height, so an edge may stay sharp. What's left are flat pieces with steps between them, like a map of contour steps.

::::{figure}
:label: fig-ftm-smooth-cut

:::{anywidget} figures/smooth.mjs
:css: figures/start.css

{
  "figure": "cut",
  "alt": "A cut of 60 pixels through a block of gas of 2 noises, with one bad pixel of 6 noises beside it. The blur leaves a bump at the bad pixel and rounds the edges, the median removes the bad pixel, and total variation keeps the block flat with sharp edges"
}
:::

A made-up block of gas with a bad pixel next to it. Look at the edges, and at what becomes of the bad pixel.
::::

(ftm-smooth-noise)=
## How much does it help?

(ftm-smooth-step-3)=
### Step 3: The noise that is left

If the noise of each pixel were its own, a blur would do wonders. With $\sigma = 1.25$ pixels about 20 neighbours share the work, and 23 % of the noise is left.

In the desert it's 34 %. And at $\sigma = 4$, where made-up noise is down to 7 %, the desert still has 23 %.

::::{figure}
:label: fig-ftm-smooth-noise

:::{anywidget} figures/smooth.mjs
:css: figures/start.css

{
  "figure": "noise",
  "alt": "The noise that is left against the width of the blur. In made-up noise without a pattern it falls to 23 percent at 1.25 pixels and 7 percent at 4. In the desert it is 34 and 23 percent"
}
:::

The dashed line is made-up noise. The desert has patches, and a blur doesn't remove what is as wide as itself.
::::

The ground isn't speckle alone. It has wadis, tracks and kinds of sand that look a little like methane, in patches as wide as a plume. **No blur removes a patch that is as large as the thing you look for.** An oceanographer knows this as the trouble with filtering a map whose noise is red.

(ftm-smooth-step-4)=
### Step 4: The rule of this chapter

To compare ways of drawing, we need one rule for all. It's this one, for the whole chapter.

- A **piece** is a group of at least five touching pixels above a line.
- Each method gets the lowest line that leaves **ten false pieces** in the clean ground, 282 km² of it, when there are no leaks of ours. So nobody wins by being bold.
- Then we put in the leaks. We ask **how often** a leak is found, and **how well** it's drawn: the number of pixels that are both true and drawn, over those that are either. That's the overlap, or IoU. One is perfect. A leak that isn't found counts as zero.

We chose the methods' settings on 48 practice leaks of each size, and all numbers come from 144 others. (One exception, below: total variation.)

::::{figure}
:label: fig-ftm-smooth-worth

:::{anywidget} figures/smooth.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "Overlap with the truth and share of leaks found, against the size of the leak. At 965 kilograms an hour the overlap is 0.34 without smoothing, 0.40 with a median, 0.53 with a Gaussian and 0.55 with total variation. Three of the shares found lie close together, and the median finds fewer"
}
:::

First look at how well it's drawn. Then press the other button: in finding, three of the four are almost the same, and the median is behind.
::::

**Finding** gains nothing to speak of. Without any smoothing, half of the leaks of 229 kg/h are found. With a blur of 1.25 pixels it's 237 and with total variation 221, which is the same within the error bars. The median is worse: 278. Five touching pixels already are a kind of smoothing. What limits us is the patches, and they survive.

**Drawing** changes a lot. Unsmoothed, the line sits at 2.6 noises, and only the plume's core gets that high. After the blur it sits at 1.4, and much more of the plume is above it. At 965 kg/h the overlap is 0.34 for the raw map, 0.53 for the blur and 0.55 for total variation. At 3,000 kg/h it's 0.50, 0.64 and 0.73.

We show total variation with $\lambda = 1$. On the practice leaks $\lambda = 2$ was a hair better on average, 0.369 against 0.363. It draws the largest plumes better still, 0.81, but then half of the leaks are found only from 279 kg/h on, and we didn't want to lose the small ones. **How much to squint depends on how large the thing is**, and you don't know that before you've found it.

(ftm-smooth-code)=
## The code

The block puts a plume into made-up noise, smooths it in three ways, and measures the overlap at the best line for each.

:::{dropdown} Three ways to squint at a plume
```python
import numpy as np
from geoops.restore import GaussianDenoise, MedianDenoise
from skimage.restoration import denoise_tv_chambolle

rng = np.random.default_rng(0)
x = np.arange(1, 91)                                            # pixels downwind of the source
y = np.arange(100)[:, None] - 50 - 6 * np.sin(x / 25)           # pixels across, the wind wanders
wide = 1 + 0.1 * x
gas = np.zeros((100, 100))
gas[:, 10:] = 12 * np.exp(-0.5 * (y / wide) ** 2) / wide * np.exp(-x / 60)   # noises
truth = gas > 0.2
scores = gas + rng.normal(size=gas.shape)                       # (100, 100), noise of one

maps = {
    "nothing": scores,
    "Gaussian": GaussianDenoise(sigma=1.25)(scores),
    "median": MedianDenoise(window=3)(scores),
    "total variation": denoise_tv_chambolle(scores, weight=1.0),
}
for name, m in maps.items():
    lines = np.linspace(-1, 4, 101)
    iou = [((m > z) & truth).sum() / ((m > z) | truth).sum() for z in lines]
    k = int(np.argmax(iou))
    print(f"{name:16s} noise outside {m[~truth].std():.2f}   best overlap {iou[k]:.2f} at {lines[k]:.2f}")
```
:::

The best overlap goes from 0.21 without smoothing to 0.37 with the median, 0.51 with the blur and 0.56 with total variation. Here the line is chosen with the truth in hand, which nobody has outside a tutorial.

(ftm-smooth-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| noise is finer than the plume | ground with patches | a blur leaves them | a better filter, [chapter 13](#ftm-ch13) |
| the plume is wider than the blur | a thin plume near its source | its peak sinks and its edge swells | less blur, or total variation |
| gas changes in steps | a plume that fades slowly | total variation draws terraces | read the gas from the raw map |
| one width fits all | leaks of very different sizes | small ones vanish, large ones break | several widths, [17.4](#ftm-pieces) |

One habit to keep: **smooth to draw, never to measure.** Draw the outline on the smooth map, and then add up the raw scores inside it. A blur moves gas across the outline.

If you remember one thing: **smoothing doesn't find more plumes here, but it shows you where they end.**

Next, in [17.2](#ftm-one-threshold), we ask where to put the line.

(ftm-smooth-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}$ | the filter's map | $\mathbb{R}^{N_y \times N_x}$ | noises |
| $\sigma$ | the width of the blur | $\mathbb{R}_{>0}$ | pixels |
| $w_{ij}$ | how much pixel $j$ counts for pixel $i$ | $\mathbb{R}$ | — |
| $\mathbf{u}$ | the map after total variation | $\mathbb{R}^{N_y \times N_x}$ | noises |
| $\lambda$ | its weight: how much an edge costs | $\mathbb{R}_{>0}$ | noises |

:::

:::{dropdown} Words

- **Noise**: the spread of the filter's map in empty ground. Scores are counted in it.
- **Piece**: at least five pixels above the line that touch, corners included.
- **Overlap (IoU)**: pixels in both masks over pixels in either.
- **Total variation**: the sum of all ups and downs of a map.
:::

`GaussianDenoise` and `MedianDenoise` are in geotoolz (`geoops.restore`). Total variation is scikit-image's, after @chambolle2004.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
