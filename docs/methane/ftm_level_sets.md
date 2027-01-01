---
title: "17.7 · Level sets and active contours"
subtitle: "Follow the methane · draw the plume"
short_title: "17.7 Level sets"
description: "Let the edge itself move until what is inside and what is outside differ most, and make a long edge cost something. On thin plumes the price of the edge eats the plume. But the same question has an exact answer, total variation with a line, and it gives the best masks of the chapter so far."
label: "ftm-level-sets"
date: "2027-01-01"
keywords: ["methane", "level sets", "active contours", "Chan-Vese", "total variation", "segmentation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

So far we decided about pixels. A level set decides about the edge: it moves, until the inside and the outside are as different as they can be, and a long edge costs extra. We run the classic version, Chan and Vese's, around leaks in a real desert. Started from a chess board, as most software does, it does as well as our two lines if somebody puts a square of the right size around the plume (an overlap of 0.56 against 0.53), and gets lost in a large one (0.21). Started at our own mask it gains almost nothing (0.55), and a price on the edge only hurts, since thin plumes are almost all edge. But for given brightness inside and outside, the best edge can be computed exactly: smooth with total variation, and cut. With two lines this beats the two lines on a blur, from 176 kg/h on: 0.38 at 311 kg/h and 0.91 at 3,000.

+++

(ftm-level-sets-problem)=
## The problem

The masks so far have edges like a torn stamp. Gas doesn't. It spreads smoothly, and so should its outline.

We could smooth the mask afterwards, as in [17.5](#ftm-morphology). But then the edge forgets the map. We want one rule that looks at both at once: **the map should fit, and the edge should be short.** Then the edge settles where the two balance.

### Running example: three leaks, one moving edge

We look at three leaks of 965 kg/h in the Syrian desert, blurred by 1.25 pixels, and then at all sizes. The edge starts as a small disc on the plume's brightest pixel.

(ftm-level-sets-idea)=
## The idea

**ELI5: a rubber band.** Lay a loose rubber band around a stain. Where the cloth inside the band is as clean as outside, the band moves in. Where there's a stain outside, it moves out. And it's rubber: it doesn't like to be long, so it cuts small corners.

If you've followed a sea surface temperature front through a summer of satellite pictures, you've wished for such a band.

:::{prf:algorithm} An edge that moves
:label: ftm-level-sets-alg

**Input:** a smoothed map $\mathbf{s}$, a first edge, and a price $\mu$ for its length.

1. Take the mean of the map inside and outside ([Step 1](#ftm-level-sets-step-1)).
2. Move each piece of the edge: outwards if the pixel there is nearer to the inside's mean, inwards if not. Shorten it a little ([Step 2](#ftm-level-sets-step-2)).
3. Repeat until nothing moves.
4. Or skip the moving, and compute the best edge at once ([Step 4](#ftm-level-sets-step-4)).
:::

(ftm-level-sets-front)=
## A moving front

(ftm-level-sets-step-1)=
### Step 1: What is a good edge?

Chan and Vese [@chan2001] wrote it as a sum that should be small:

:::{important} The cost of an edge

$$
\begin{aligned}
E(C) ={}& \mu\, |C| \\
&+ \sum_{i \in \text{in}} (s_i - c_1)^2 \\
&+ \sum_{i \in \text{out}} (s_i - c_2)^2
\end{aligned}
$$ (ftm-level-sets-eq-cost)

$|C|$ is the length of the edge, $c_1$ the mean score inside and $c_2$ outside.
:::

Look at the two sums. They're small if each side is all alike. That's what Otsu wanted in [17.2](#ftm-one-threshold-step-2), too. In fact, without a price on the edge, the two ask the same question. So we should expect the same weakness: **it likes two sides of similar size.**

(ftm-level-sets-step-2)=
### Step 2: Let it move

How do you store an edge that may split, merge and vanish? As the coastline of a hill. Keep a map $\phi$ that is above zero inside and below zero outside. The edge is where $\phi$ is zero, the **level set**. Raise the land a little and islands join. Nobody has to keep track of them.

::::{figure}
:label: fig-ftm-level-sets-front

:::{anywidget} figures/level_sets.mjs
:css: figures/start.css

{
  "figure": "front",
  "alt": "A piece of desert of 48 by 48 pixels with a curved plume. The edge starts as a small disc and grows along the plume with each step. If an edge costs nothing it fills most of the plume. If it costs a lot it shrinks back"
}
:::

Press "let it move". Then give the edge a price, and press it again.
::::

(ftm-level-sets-step-3)=
### Step 3: What does the price do?

On a photo of a coin the price is a blessing. It rounds off the noise. On plumes it's a curse:

::::{figure}
:label: fig-ftm-level-sets-price

:::{anywidget} figures/level_sets.mjs
:css: figures/start.css

{
  "figure": "price",
  "alt": "Overlap with the truth against the price of the edge, for leaks of 311, 548 and 1,700 kilograms an hour. All three fall from the start: over all sizes from 0.55 without a price to 0.41 at 0.1 and 0.09 at 0.4"
}
:::

We start from the mask of 17.3. Any price makes it worse.
::::

A plume of 60 by 5 pixels has 300 pixels and an edge of 130. A disc with the same area has an edge of 61. So per pixel of gas a plume pays twice as much as a coin, and the cheapest thing that the band can do is let go of the tail. We blur the map before, so there's little noise left to round off.

And where do you start? Most software starts with a chess board, small islands all over the map, so that you don't have to say where the plume is.

::::{figure}
:label: fig-ftm-level-sets-start

:::{anywidget} figures/level_sets.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "Overlap with the truth against the side of the picture. Started as a chess board the front reaches 0.43 in pictures of 16 pixels, 0.56 at 24, 0.48 at 32 and 0.21 at 64. Started at the mask of 17.3 it reaches 0.55 in all"
}
:::

All leaks from 311 to 1,700 kg/h. A small picture cuts the tail off, and a large one is Otsu's story again.
::::

In a square of 24 pixels it reaches 0.56. At 16 the tails of the large plumes stick out, and what's outside counts as missed: 0.43. In a square of 64 pixels it's 0.21, since a few square kilometres of desert offer better pairs of sides than plume and ground: dark ground and bright ground, say. Started at our own mask, the front stays near, and ends where it began: 0.55 against 0.53 for the mask of 17.3 itself. (A leak that 17.3 missed counts as zero here. The chess board never misses one, since we put its square in the right place. That's a present: on a real map you'd have to find the plume first.)

**That's a lot of moving for very little.**

(ftm-level-sets-exact)=
## The best edge, at once

(ftm-level-sets-step-4)=
### Step 4: Total variation and a line

A front that moves can get stuck. But there's a shortcut. Suppose that we don't ask for the two means, and say them ourselves: the ground reads $c_2$ and the plume $c_1$. Then the cost of an edge becomes

$$
\mu\,|C| + 2\,(c_1 - c_2) \sum_{i \in \text{in}} (\tau - s_i)
$$ (ftm-level-sets-eq-exact)

plus a constant, with $\tau$ halfway between $c_1$ and $c_2$. It says: pay for the edge, and collect from each pixel inside what it has above $\tau$. And for *this* cost the best of all masks is known. **Smooth the map with total variation, with a weight of $\lambda = \mu / (2(c_1 - c_2))$, and keep what is above $\tau$.** One smoothing gives the best mask for every $\tau$ at once. (On square pixels the two lengths differ in detail, so it's exact only up to how you count an edge.)

So total variation of [17.1](#ftm-smooth-step-2) was a level set all along. The sharp edges that it leaves are the edges that are worth their price.

We run it on the raw map, since now the price does the work of the blur. Then we use two lines, as in [17.3](#ftm-two-thresholds). That's no longer the exact best of anything, since the proof is for one line. It just keeps the promise better. On the practice leaks a weight of 0.5 with lines at 0.5 and 3.16 does best.

::::{figure}
:label: fig-ftm-level-sets-worth

:::{anywidget} figures/level_sets.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "Overlap and share found for the blur with two lines and for total variation with two lines. Total variation is ahead at every size from 176 kilograms an hour: 0.38 against 0.30 at 311, 0.71 against 0.62 at 965, and 0.91 against 0.68 at 3,000"
}
:::

Two lines each, chosen on the practice leaks, and the same promise of ten false pieces.
::::

It's ahead everywhere. At 3,000 kg/h the overlap is **0.91**, against 0.68 for the blur, whose soft edge spreads the strong core over clean ground. And it finds more: half of the leaks from 207 kg/h on, against 258.

With a stronger weight the small leaks melt away: at 2.0, half are found only from 273 kg/h on.

(ftm-level-sets-code)=
## The code

:::{dropdown} A moving front, and total variation with a line
```python
import numpy as np
from geoops.segment import ChanVese
from scipy.ndimage import gaussian_filter, label
from skimage.restoration import denoise_tv_chambolle

rng = np.random.default_rng(2)
x, y = np.arange(128), np.arange(128)[:, None]
far = np.maximum(x - 50, 0)
wide = 1.2 + 0.06 * far
middle = 64 + 5 * np.sin(far / 12)
gas = np.where((x >= 50) & (far < 45), 14 * np.exp(-0.5 * ((y - middle) / wide) ** 2) / wide, 0)
truth = gas > 0.3
scores = gas + gaussian_filter(rng.normal(size=gas.shape), 8) * 8 + rng.normal(size=gas.shape)


def overlap(on, box):
    """With the pieces that touch the plume."""
    names, _ = label(on, np.ones((3, 3)))
    on = np.isin(names, np.setdiff1d(names[truth[box]], [0]))
    return (on & truth[box]).sum() / (on | truth[box]).sum()


calm = gaussian_filter(scores, 1.25)
for side in (48, 80, 128):
    box = slice(64 - side // 2, 64 + side // 2), slice(70 - min(side // 2, 58), 70 - min(side // 2, 58) + min(side, 116))
    m = calm[box]
    on = np.asarray(ChanVese(max_num_iter=150)(m)) > 0
    on = on if m[on].mean() > m[~on].mean() else ~on            # the brighter side is the plume
    print(f"front in a square of {side:3d} pixels:   overlap {overlap(on, box):.2f}")

whole = slice(None), slice(None)
for weight in (0.5, 1.0, 2.0):
    flat = denoise_tv_chambolle(scores, weight=weight)
    print(f"total variation {weight:.1f}, line at 1: overlap {overlap(flat > 1, whole):.2f}")
print(f"blur, line at 1:                 overlap {overlap(calm > 1, whole):.2f}")
```
:::

The front draws well in a square of 48 pixels, 0.75, and gets lost at 128, 0.17. Total variation with one fixed line gets 0.73 to 0.79 on the whole map, and a plain blur 0.75.

(ftm-level-sets-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| two flat levels, plume and ground | a plume fades from 10 noises to 0.3 | the front stops halfway down the tail | a low line on the smoothed map |
| the plume fills part of the picture | large pictures | the front follows the ground | start from a mask, or use a line |
| short edges are likely | thin plumes | they shrink | a small price, on the raw map |
| one weight fits all sizes | leaks near the limit | they melt | less weight |

If you remember one thing: **before you let something move for a long time, ask whether the end can be computed.**

Next, in [17.8](#ftm-wind-cone), we use what we know about the place: a source and the wind.

(ftm-level-sets-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $C$ | the edge, and $|C|$ its length | curve | pixels |
| $\mu$ | the price of a pixel of edge | $\mathbb{R}_{\geq 0}$ | noises² |
| $c_1, c_2$ | the mean score inside and outside | $\mathbb{R}$ | noises |
| $\phi$ | a map that is above zero inside | $\mathbb{R}^{N_y \times N_x}$ | pixels |
| $\tau$ | the line, $(c_1 + c_2)/2$ | $\mathbb{R}$ | noises |

In the figures the map is scaled from 0 to 1 first, as scikit-image does, so $\mu$ has no unit there.
:::

:::{dropdown} Words

- **Active contour**: an edge that moves to make a cost small.
- **Level set**: the line where a map has one value. Here zero.
:::

`ChanVese` is in `geoops.segment` and starts from a chess board. For a start from a mask we used scikit-image's `chan_vese`, which it wraps, and total variation is scikit-image's as well.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
