---
title: "17.6 · Watershed: plumes that touch"
subtitle: "Follow the methane · draw the plume"
short_title: "17.6 Watershed"
description: "Two wells leak side by side, and the filter's mask is one blob. Turn the map upside down and flood it: each leak is a basin, and where the waters meet is the border. At twelve pixels apart a flood separates 95 % of the pairs, where touching pixels separate 15 %. The price is that single plumes get cut too."
label: "ftm-touching"
date: "2027-01-01"
keywords: ["methane", "watershed", "segmentation", "touching plumes", "markers"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

On a gas field, plumes of neighbours run into each other, and a mask shows one blob. A watershed floods the map from its peaks and draws the border where the waters meet. We put 40 pairs of equal leaks into the desert, at eight distances. At 12 pixels, or 470 m, touching pixels tell 15 % of the pairs apart, a flood from the peaks 95 %, and a flood from known sources all of them. But a plume that is alone has several peaks too, and at the setting that separates pairs well, a flood cuts 21 % of the single plumes of 1 t/h and 42 % of those of 3 t/h. What helps isn't a cleverer flood. It's a list of wells.

+++

(ftm-touching-problem)=
## The problem

On an old field there can be a well pad every few hundred metres. Two of them leak. The wind is the same for both, so their plumes run side by side and touch. The mask of [17.3](#ftm-two-thresholds) makes one piece of them.

Whose gas is it? That's not a question of beauty. The two pads may belong to two companies, and one of them gets a letter.

### Running example: pairs in the desert

We take our ragged plume, copy it, and move the copy by 4 to 48 pixels in a random direction. Both leaks have 1 t/h, and they share their wind. We do that 40 times for each distance. A pixel is 39 m. The mask is that of [17.3](#ftm-two-thresholds), with lines at 0.6 and 1.7 noises.

(ftm-touching-idea)=
## The idea

**ELI5: two bathtubs.** Turn the map upside down, so that bright spots become deep holes. Now let water rise from the bottom of each hole. Each hole becomes a pond. When two ponds are about to meet, build a wall. In the end the walls are the borders.

It's how geographers divide a landscape into river basins, and how oceanographers split a sea level map into eddies.

:::{prf:algorithm} Split a mask with a flood
:label: ftm-touching-alg

**Input:** a smoothed map, a mask of it, and a height $h$.

1. Find the peaks that stand out by at least $h$ ([Step 1](#ftm-touching-step-1)). If you know where the wells are, use those ([Step 2](#ftm-touching-step-2)).
2. Flood the upside-down map from these markers, inside the mask.
3. Each basin is one plume ([Step 3](#ftm-touching-step-3)).
:::

(ftm-touching-flood)=
## Flood the map

(ftm-touching-step-1)=
### Step 1: Which peaks count?

A noisy map has a peak every few pixels. If each gets its own pond, you end up with confetti. So a peak must *stand out*.

How far does a peak stand out? Walk from it to any higher place, and choose the way that goes down the least. The height you lose on that way is the peak's **prominence**. Climbers use the same number to decide whether a summit is a mountain of its own or just a shoulder.

::::{figure}
:label: fig-ftm-touching-basins

:::{anywidget} figures/touching.mjs
:css: figures/start.css

{
  "figure": "basins",
  "alt": "A cut of 80 pixels through two hills of 6 and 4.5 noises with ripples on them. Sliders set the distance and the height by which a peak must stand out. At 24 pixels and 1.5 noises the cut falls into two parts. With a height near zero each ripple gets its own part, and above 3 the two become one"
}
:::

Bring the hills closer until they merge. Then set the second slider to zero.
::::

The slider shows both ways to fail. Too low, and ripples become plumes. Too high, and two plumes become one. And at some distance there's only one hill, whatever you do.

(ftm-touching-step-2)=
### Step 2: Or bring a map of wells

If you know where the wells are, you need no peaks. Start one pond at each well. This is a flood with **markers**, and it can't make more basins than there are wells.

(ftm-touching-step-3)=
### Step 3: Look at pairs

::::{figure}
:label: fig-ftm-touching-pair

:::{anywidget} figures/touching.mjs
:css: figures/start.css

{
  "figure": "pair",
  "alt": "A piece of desert of 90 by 90 pixels with two plumes side by side and their true outlines. At 16 pixels apart the touching pixels give one part, the flood from the peaks three, and the flood from the sources two"
}
:::

Slide the sources towards each other, and switch between the three ways.
::::

At 16 pixels you see the whole story. Touching pixels make one blob. The flood from the peaks finds the border between the two, and then cuts one of them once more, far down its tail. The flood from the sources gets it right.

(ftm-touching-how)=
## How close is too close?

::::{figure}
:label: fig-ftm-touching-apart

:::{anywidget} figures/touching.mjs
:css: figures/start.css

{
  "figure": "apart",
  "alt": "The share of 40 pairs that are told apart, against the distance. Touching pixels: none at 4 and 6 pixels, 15 percent at 12, 40 at 16 and 85 at 32. A flood from the peaks: 33 percent at 4, 68 at 8 and 95 at 12. From known sources: 65 percent at 4, 98 at 8"
}
:::

Told apart: the two leaks end up in two different parts. The second button asks for exactly two parts.
::::

- **Touching pixels** need 24 pixels or 940 m before they separate most pairs.
- **A flood from the peaks** separates 95 % at 12 pixels.
- **Known sources** separate 98 % at 8 pixels, and two of three even at 4. There, though, the border is guesswork. At 8 pixels the gas of the first leak is off by about a quarter of the total, at 16 pixels by 6 to 9 %.

Now press "into exactly two". The flood from the peaks falls back to between a third and two thirds of the pairs, whatever the distance. It does find the two. Often it also finds a third.

(ftm-touching-price)=
## What does it cost?

Most plumes on earth are alone. What does the flood do to them?

::::{figure}
:label: fig-ftm-touching-cuts

:::{anywidget} figures/touching.mjs
:css: figures/start.css

{
  "figure": "cuts",
  "alt": "The share of single plumes that the flood cuts, against the height by which a peak must stand out. At 1.5 noises 42 percent of the plumes of 3,000 kilograms an hour are cut and 9 percent of those of 548. At 3 noises it is 6 and 2 percent"
}
:::

One plume, cut by mistake. Large plumes suffer most.
::::

At 1.5 noises the flood cuts 21 % of the single plumes of 965 kg/h, the size of our pairs, and 42 % of those of 3 t/h. (These are the leaks of the earlier tutorials, half as long as the ones in the pairs. Longer ones would be cut more often, we guess.) Large leaks are hit most, since their puffs stand out most. Ask for 3 noises, and it's down to 6 %, but then the flood also misses more pairs.

That's a real plume, not a defect of the method. The wind gusts, and the gas comes in puffs. **From the map alone, a puff and a second leak look the same.** So decide by what you know about the place:

- On a field with a list of wells, flood from the wells.
- Without one, take touching pixels, and look at large pieces by hand.
- Use peaks only where you *know* that plumes are crowded.

In [17.10](#ftm-one-each) we'll ask a network to learn the difference.

(ftm-touching-code)=
## The code

:::{dropdown} Two plumes in one mask
```python
import numpy as np
from geoops.segment import Watershed
from scipy.ndimage import gaussian_filter, label
from skimage.morphology import h_maxima

rng, touch = np.random.default_rng(4), np.ones((3, 3))
x, y = np.arange(120), np.arange(100)[:, None]


def plume(row):
    """A plume from column 15 that blows to the right, (100, 120), in noises."""
    far = np.maximum(x - 15, 0)
    wide = 1.2 + 0.05 * far
    return np.where(x >= 15, 14 * np.exp(-0.5 * ((y - row) / wide) ** 2) / wide, 0)


for apart in (6, 12, 24):
    a, b = plume(50 - apart // 2), plume(50 + apart // 2)
    m = gaussian_filter(a + b + rng.normal(size=a.shape), 1.25)
    names, _ = label(m > 0.6, touch)
    mask = names == np.bincount(names.ravel())[1:].argmax() + 1  # the largest piece

    peaks, many = label(h_maxima(np.where(mask, m, 0), 1.5) * mask, touch)
    wells = np.zeros(m.shape, "int32")                          # two markers of 3 x 3 pixels
    for k, row in enumerate((50 - apart // 2, 50 + apart // 2), 1):
        wells[row - 1 : row + 2, 15:18] = k
    parts = Watershed(connectivity=8)(-m, wells * mask, mask)
    right = ((parts == 1) & (a > b) | (parts == 2) & (b > a))[mask].mean()
    share = m[parts == 1].sum() / m[parts > 0].sum()
    print(f"{apart:2d} pixels apart: {many} peaks; from the wells {right:.0%} of the pixels are right, "
          f"and the first leak gets {share:.0%} of the gas")
```
:::

At 24 pixels apart 99 % of the pixels go to the right leak, at 12 it's 82 %, and at 6 a coin would do as well: 54 %. There the first leak gets 90 % of the gas, though the two are equal.

(ftm-touching-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a pixel belongs to one plume | they overlap, and both put gas there | the border cuts through mixed gas | share each pixel, or fit two plumes, [chapter 19](#ftm-ch19) |
| a peak is a source | puffs, and gas that pools in a valley | too many parts | markers from a list |
| the list is complete | a leak from a pipeline between two wells | its gas goes to the nearest well | check peaks that are far from any well |
| side by side | one leak right upwind of the other | the upwind plume covers the second source | nothing in one picture |

If you remember one thing: **a flood can tell you where the border is, but not whether there is one.**

Next, in [17.7](#ftm-level-sets), we let the edge itself move.

(ftm-touching-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $h$ | how far a peak must stand out | $\mathbb{R}_{>0}$ | noises |

:::

:::{dropdown} Words

- **Watershed**: the border between two basins; also the method that floods a map to find it [@vincent1991].
- **Marker**: a pixel where a pond starts.
- **Prominence**: how far you must go down from a peak before you can go up to a higher one.
:::

`Watershed` is in `geoops.segment`, and the peaks come from scikit-image's `h_maxima`.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
