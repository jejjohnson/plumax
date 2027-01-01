---
title: "17.3 · Two thresholds: hysteresis and growing regions"
subtitle: "Follow the methane · draw the plume"
short_title: "17.3 Two thresholds"
description: "One line can't both find a plume and draw it. So take two: a high one that says here is a plume, and a low one that says how far it reaches. At the same number of false pieces, leaks of 311 kg/h are drawn twice as well. Go too low, though, and the mask floods the whole map, for the same reason that water gets through coffee."
label: "ftm-two-thresholds"
date: "2027-01-01"
keywords: ["methane", "hysteresis", "region growing", "percolation", "segmentation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

In 17.2 the line that kept false pieces away was twice as high as the line that drew plumes best. With two lines you get both: a piece has to reach above the high one, and is drawn down to the low one. With lines at 0.6 and 1.7 noises, and still ten false pieces, the overlap for leaks of 311 kg/h goes from 0.14 to 0.30, and for 548 kg/h from 0.37 to 0.54. At 311 kg/h the typical mask now holds 89 % of the gas in place of 38 %. But the low line has a floor. Near zero the map percolates: the speckles join hands, and one piece spans the whole map.

+++

(ftm-two-thresholds-problem)=
## The problem

In [17.2](#ftm-one-threshold-two) we were stuck with a bad bargain. In the blurred desert, a line at 1.4 noises leaves ten false pieces, but it draws only the core of a plume. A line at 0.7 draws the plume well, and adds 174 pieces of nothing.

The faint tail is the problem. A tail pixel reads 0.8, and so do hundreds of pixels of plain desert. On its own, there's no way to tell. But the tail pixel has something that the others don't: **it's connected to something bright.**

### Running example: one leak with a split tail

The same desert and the same leaks as before, blurred by 1.25 pixels. We look at one leak closely, at 311, 548 and 1,700 kg/h.

(ftm-two-thresholds-idea)=
## The idea

**ELI5: follow the trail.** You find a big coffee stain on the cloth. From there you follow the paler drops: this one belongs to it, and the next, and the next. You'd never have called a single pale drop a stain. But next to a big one, you do.

Edge detectors have done it since 1986 [@canny1986]. The name is *hysteresis*, from magnets: to get in you have to pass the high line, and to stay in the low one is enough. Trackers of ocean eddies and of storms do the same. A storm counts if it once reached gale force, and then you follow it from its first breeze.

:::{prf:algorithm} Hysteresis
:label: ftm-two-thresholds-alg

**Input:** a smoothed map $\mathbf{s}$, a low line $\tau_\text{lo}$ and a high line $\tau_\text{hi}$.

1. Take all pixels above the low line, and join those that touch into pieces ([Step 1](#ftm-two-thresholds-step-1)).
2. Keep a piece if at least one of its pixels is above the high line.
3. Set the high line by counting false pieces ([Step 2](#ftm-two-thresholds-step-2)).
4. Set the low line by drawing practice leaks, and stay away from the flood ([Step 3](#ftm-two-thresholds-step-3)).
:::

(ftm-two-thresholds-how)=
## Two lines

(ftm-two-thresholds-step-1)=
### Step 1: Seeds and growth

:::{important} Which pixels are drawn

$$
\hat{m}_i = 1 \;\text{ if }\; s_i > \tau_\text{lo}
$$

and a path of touching pixels, all above $\tau_\text{lo}$, leads from $i$ to a pixel with $s_j > \tau_\text{hi}$.
:::

You can read it as growing, too. Start at the bright pixels, the **seeds**, and let each one swallow its neighbours as long as they're above the low line. It's the same mask.

::::{figure}
:label: fig-ftm-two-thresholds-grow

:::{anywidget} figures/two_thresholds.mjs
:css: figures/start.css

{
  "figure": "grow",
  "alt": "A piece of desert of 80 by 80 pixels with a plume that splits. Two sliders set the low and the high line. With 0.6 and 1.7 the mask follows the plume down its tail, and a lobe sticks out on one side. With the low line at 0.2 the mask runs off over the desert"
}
:::

Lower the low line slowly. First the tail appears. Then the mask finds a bridge and runs away.
::::

In scikit-image it's `apply_hysteresis_threshold`. One thing to know: it joins pixels that share a side, and we also join those that share a corner. On the empty desert that makes a difference of less than 1 %.

(ftm-two-thresholds-step-2)=
### Step 2: The high line keeps the promise

The high line decides what is a plume at all. So it gets the job of the promise: as low as it can be with ten false pieces in the clean ground. With the low line at 0.6, that's 1.70.

Why higher than the 1.40 of a single line? That line asked for five touching pixels. Now a single bright pixel is enough, and single bright pixels are common.

(ftm-two-thresholds-step-3)=
### Step 3: The low line draws

::::{figure}
:label: fig-ftm-two-thresholds-lows

:::{anywidget} figures/two_thresholds.mjs
:css: figures/start.css

{
  "figure": "lows",
  "alt": "For low lines from 0.2 to 1.4 noises: the high line that is needed, the gas in the mask over the true gas, and what is drawn outside. At 0.6 the mask of a leak of 548 kilograms an hour reads 89 percent of its gas and draws 38 percent of a plume's size outside. At 0.2 it draws 195 percent outside"
}
:::

Leaks of 548 kg/h. Below 0.5 the dashed curve takes off.
::::

On the practice leaks the low line does best at 0.6, about two spreads of the blurred map. That matches what we saw in [17.2](#ftm-one-threshold-two), where the best line for drawing was between 0.5 and 0.7.

(ftm-two-thresholds-flood)=
## Why not go lower?

Look at the dashed curve again. At a low line of 0.2 the masks draw twice a plume's size outside the plume. They flood.

There's a beautiful piece of physics behind it. Take a map of pure noise and mark all pixels above a line. With a high line you get a few lonely dots. Lower it, and the dots turn into small groups. Lower it a bit more, and **quite suddenly** one group spans the whole map. This is *percolation*, and the name does come from coffee: water gets through the grounds only if enough holes are connected.

For pixels that also touch at corners, it happens when 40.7 % of them are marked (it follows from the value for sides alone, 59.3 % [@newman2000]). In noise with a bell curve that's a line at 0.235 spreads.

::::{figure}
:label: fig-ftm-two-thresholds-flood

:::{anywidget} figures/two_thresholds.mjs
:css: figures/start.css

{
  "figure": "flood",
  "alt": "The share of a map of pure noise that lies in the largest piece, against the low line, for maps of 40, 80 and 320 pixels. Near 0.235 it jumps, and the larger the map the steeper the jump. In blurred noise the jump is near zero"
}
:::

The larger the map, the sharper the jump. In an endless map it would be a cliff.
::::

After a blur the jump is near zero. So the rule is simple: **keep the low line at least a spread or two above the flood.** At 0.6 noises, or two spreads, we do.

(ftm-two-thresholds-worth)=
## Is it worth it?

::::{figure}
:label: fig-ftm-two-thresholds-worth

:::{anywidget} figures/two_thresholds.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "Overlap and share found for one line and for two, against the size of the leak. Two lines draw better at all sizes: 0.30 against 0.14 at 311 kilograms an hour and 0.54 against 0.37 at 548. One line finds slightly smaller leaks"
}
:::

At the same number of false pieces. The gain is largest for middling leaks.
::::

For leaks of 311 kg/h the overlap doubles, from 0.14 to 0.30. At 548 it's 0.54 in place of 0.37. For the largest it's a small gain, 0.68 against 0.64, since most of a large plume is above any line.

The gas follows. Of the leaks of 311 kg/h that are found, the typical mask holds 38 % of the gas with one line, and 89 % with two. For [chapter 19](#ftm-ch19), which turns masks into kilograms an hour, that's the difference between a wrong answer and a decent one.

It isn't free. Two lines find half of the leaks only from 258 kg/h on, against 238 with one. **The best finder and the best painter aren't the same.** If you only want a list of leaks, take one line.

(ftm-two-thresholds-code)=
## The code

:::{dropdown} Hysteresis in six lines, and the flood
```python
import numpy as np
from scipy.ndimage import gaussian_filter, label
from skimage.filters import apply_hysteresis_threshold

rng, touch = np.random.default_rng(1), np.ones((3, 3))


def grown(m, low, high):
    """The pieces above `low` that have a pixel above `high`."""
    names, count = label(m > low, touch)                       # (rows, columns), numbers from 1
    good = np.zeros(count + 1, bool)
    good[np.unique(names[m > high])] = True
    good[0] = False
    return good[names]


x, y = np.arange(200), np.arange(200)[:, None] - 100
wide = 1.5 + 0.08 * np.maximum(x - 60, 0)
gas = np.where(x > 60, 11 * np.exp(-0.5 * (y / wide) ** 2) / wide * np.exp(-(x - 60) / 60), 0)
m, truth = gaussian_filter(gas + rng.normal(size=gas.shape), 1.25), gas > 0.2
iou = lambda on: (on & truth).sum() / (on | truth).sum()

print(f"one line at 1.0          overlap {iou(grown(m, 1.0, 1.0)):.2f}")
for low in (0.7, 0.5, 0.3, 0.1, 0.0):
    on = grown(m, low, 1.0)
    print(f"low {low:.1f}, high 1.0        overlap {iou(on):.2f}   {on.mean():5.1%} of the map")
ours, theirs = grown(m, 0.5, 1.0), apply_hysteresis_threshold(m, 0.5, 1.0)
print("pixels, ours and scikit-image's:", ours.sum(), theirs.sum())
```
:::

The overlap climbs from 0.20 with one line to 0.56 with a low line at 0.3. At 0.1 it falls again, and at 0.0 the mask covers a third of the map.

(ftm-two-thresholds-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the tail hangs on the core | a gust tore the plume | the far part is missing | join near pieces, [17.4](#ftm-pieces-step-4) |
| ground isn't connected to the plume | a road or a wadi crosses it | the mask runs along the road | a wind cone, [17.8](#ftm-wind-cone) |
| one bright pixel means a plume | spikes on metal roofs | false pieces that are well drawn | ask for several seeds |
| the noise is the same everywhere | a bright field next to a dark one | floods on one side only | divide by the local noise |

If you remember one thing: **let a high line find, and a low line draw.**

Next, in [17.4](#ftm-pieces), we ask what a piece is, and how small is too small.

(ftm-two-thresholds-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}$ | the blurred map | $\mathbb{R}^{N_y \times N_x}$ | noises |
| $\tau_\text{lo}, \tau_\text{hi}$ | the low and the high line | $\mathbb{R}$ | noises |
| $\hat{m}_i$ | is pixel $i$ drawn? | $\{0, 1\}$ | — |

:::

:::{dropdown} Words

- **Hysteresis**: a harder rule for getting in than for staying in.
- **Seed**: a pixel above the high line, from which a piece grows.
- **Percolation**: the sudden birth of one piece that spans the whole map.
:::

Hysteresis is in scikit-image. The version in the block joins pixels at corners too.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
