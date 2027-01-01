---
title: "17.4 · Connected components: area, merging and suppression"
subtitle: "Follow the methane · draw the plume"
short_title: "17.4 Connected components"
description: "A mask is a heap of pixels. A list of leaks needs pieces. Which pixels belong together, how small may a piece be, and when are two pieces one plume? The smallest piece is the strongest of these knobs: ask for 50 touching pixels, and the line may sink from 5.2 noises to 1.2."
label: "ftm-pieces"
date: "2027-01-01"
keywords: ["methane", "connected components", "minimum area", "non-maximum suppression", "segmentation"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

A mask says which pixels are plume. To count leaks you need pieces. We join touching pixels, drop small pieces, and join pieces that lie near each other. The smallest piece that counts turns out to do the work of a blur. With single pixels allowed, the raw desert needs a line at 5.2 noises. With at least 50 touching pixels it needs 1.2, and large plumes are drawn better than with the blur of 17.1: at 3,000 kg/h the overlap is 0.77 in place of 0.64, and 0.84 if only sides count as touching. Small leaks pay for it. And a faint leak falls into 1.4 pieces on average, which a gap of six pixels mostly mends. It glues 2 % of the pieces of such leaks to a neighbour.

+++

(ftm-pieces-problem)=
## The problem

The masks of [17.2](#ftm-one-threshold) and [17.3](#ftm-two-thresholds) are pictures of zeros and ones. But nobody can send a repair crew to a picture. They need a list: one leak here, this large, and one there.

So pixels have to become things. That sounds like bookkeeping. But each choice on the way changes which leaks you find:

- Do two pixels that touch at a corner belong together?
- Is a piece of three pixels a plume?
- A faint plume broke into two pieces. Is that one leak or two?

### Running example: a desert full of leaks

The Syrian desert again with our simulated leaks. In the piece that we show there are six of 548 kg/h. Real oil fields look like that on a bad day.

(ftm-pieces-idea)=
## The idea

**ELI5: islands.** Lower the sea a little, and hilltops become islands. You count an island if you can walk all over it without getting wet. Tiny rocks don't count as islands. And two islands that a low tide would join, you may call one.

Oceanographers count eddies like that: close a contour of sea level, and throw away what is smaller than a few grid cells.

:::{prf:algorithm} From a mask to a list
:label: ftm-pieces-alg

**Input:** a mask, and the map it came from.

1. Give touching pixels the same number ([Step 1](#ftm-pieces-step-1)).
2. Drop pieces below an area $A_{\min}$ ([Step 2](#ftm-pieces-step-2)).
3. Move the line until ten false pieces are left ([Step 3](#ftm-pieces-step-3)).
4. Join pieces that are near each other ([Step 4](#ftm-pieces-step-4)).
5. If several masks propose the same plume, keep the surest ([Step 5](#ftm-pieces-step-5)).
:::

(ftm-pieces-label)=
## Count the islands

(ftm-pieces-step-1)=
### Step 1: Who touches whom

A pixel has four neighbours that share a side, and four more that share a corner. With eight, thin diagonal plumes hold together. With four, they fall apart into crumbs.

The name for the result is a **connected component**. We say piece.

::::{figure}
:label: fig-ftm-pieces-label

:::{anywidget} figures/pieces.mjs
:css: figures/start.css

{
  "figure": "label",
  "alt": "A piece of desert of 180 by 260 pixels with the true outlines of six leaks. Sliders set the line and the smallest piece, and buttons choose the blurred or the raw map and 4 or 8 neighbours. In the blurred map at a line of 1.0 there are 25 pieces, 7 of them with our gas in them. In the raw map there are more than 2,000"
}
:::

Start with the raw map. Then ask for larger and larger pieces, and watch the blue dust settle.
::::

(ftm-pieces-step-2)=
### Step 2: How small is too small?

A false piece is a few unlucky pixels that happen to touch. That gets rare very fast as the piece grows. In the raw map one clean pixel in 50 or so reads more than 2. But for 20 of them to touch is another matter.

So a demand for size lets the line sink:

::::{figure}
:label: fig-ftm-pieces-trade

:::{anywidget} figures/pieces.mjs
:css: figures/start.css

{
  "figure": "trade",
  "alt": "The line that leaves ten false pieces, and the leak found half of the time, against the smallest piece that counts. In the raw map the line falls from 5.2 noises for single pixels to 2.6 for 5 pixels and 1.2 for 50. In the blurred map it falls only from 1.8 to 0.9"
}
:::

The second button shows what each choice costs in small leaks. All choices on this page are compared on the same 144 leaks of each size, and we picked none of them beforehand.
::::

The orange line falls from 5.2 to 1.2. The blue one, for the blurred map, falls only from 1.8 to 0.9. **A blur and a smallest area do the same job.** Both ask neighbours to agree. Once one has done it, there's less left for the other.

(ftm-pieces-step-3)=
### Step 3: What does it cost?

Small leaks. A leak of 200 kg/h lights up a handful of pixels, and if you ask for 50, it's gone. In the raw map half of the leaks of 215 kg/h are found with pieces of three pixels, and of 329 with pieces of fifty.

::::{figure}
:label: fig-ftm-pieces-worth

:::{anywidget} figures/pieces.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "Overlap and share found for three choices. At 3,000 kilograms an hour the raw map with at least 50 pixels and 4 neighbours has an overlap of 0.84, the blurred map 0.68 with at least 50 pixels and 0.64 with at least 5"
}
:::

No blur, large pieces: that's the best painter of large plumes on this page.
::::

Large leaks gain. Without a blur, and with at least 50 pixels that share sides, the overlap for 3,000 kg/h is 0.84, against 0.64 for the blurred map of [17.1](#ftm-smooth). That mask has sharp edges, because nothing was smeared, and small holes, because single pixels inside the plume read low. We fill them in [17.5](#ftm-morphology).

So again there's no best number. **The smallest area says which leaks you care about.** Write it next to your results, because a list of leaks with $A_{\min} = 50$ can't be compared with one with $A_{\min} = 5$.

(ftm-pieces-merge)=
## One plume or two?

(ftm-pieces-step-4)=
### Step 4: Join what is near

Faint plumes tear. At 548 kg/h a leak that we find is in 1.36 pieces on average. Your list then has a third too many leaks, each too small.

The cure is to grow each piece by a few pixels, see which ones meet, and give these the same number. The mask itself doesn't change.

::::{figure}
:label: fig-ftm-pieces-gap

:::{anywidget} figures/pieces.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "Pieces that a found leak is in, and pieces that hold two leaks, against the gap that is closed. At 311 kilograms an hour a leak is in 1.41 pieces without joining and 1.17 with gaps up to 6 pixels. Of the pieces of leaks of 3,000 kilograms an hour 4 percent then hold two leaks, and with 12 pixels 12 percent"
}
:::

More joining means fewer torn leaks and more wrong marriages.
::::

With gaps up to 6 pixels, or 230 m, leaks of 548 kg/h are almost whole again: 1.03 pieces. But 2 % of the pieces now hold two leaks that have nothing to do with each other, and for large leaks it's 4 %. In our desert there's one leak every 12 km². On a field with a well pad every 400 m, expect many more wrong marriages.

(ftm-pieces-step-5)=
### Step 5: Suppress the doubles

What if you don't trust one blur, and run three, of 0.7, 1.25 and 2.5 pixels? Each finds its own pieces, and most plumes turn up three times.

The remedy is **non-maximum suppression**, a name that says it backwards: keep the maximum and drop its doubles. Sort all pieces by how sure they are. Take the surest. Strike out every other piece that overlaps with it by more than 0.3. Repeat.

For leaks of 548 kg/h the three maps give 659 pieces, and 278 are left. 46 of these lie on no plume at all. The others are 1.6 for each leak, since pieces of different parts of a plume don't overlap. And what did we gain? At 548 kg/h nothing: the middle blur alone already finds 143 of 144. At 311 kg/h the three together find 120 of 144, or 83 %, against 76 % for one. It isn't for free, either: three maps with ten false pieces each can have up to thirty.

(ftm-pieces-code)=
## The code

:::{dropdown} From a mask to a list
```python
import numpy as np
from geoops.measure import label_components
from geoops.segment import mask_nms
from scipy.ndimage import binary_dilation, gaussian_filter, label

rng = np.random.default_rng(3)
x, y = np.arange(200), np.arange(200)[:, None]


def plume(row, column, size):
    """A plume that blows to the right, (200, 200), in noises."""
    far = np.maximum(x - column, 0)
    wide = 1.2 + 0.08 * far
    return np.where(x >= column, size * np.exp(-0.5 * ((y - row) / wide) ** 2) / wide * np.exp(-far / 25), 0)


scores = plume(50, 30, 9) + plume(140, 100, 5) + rng.normal(size=(200, 200))

for least, line in ((1, 1.5), (5, 1.5), (20, 1.5)):
    names = label_components(scores > line, connectivity=8, min_area_px=least)
    print(f"raw map, pieces of {least:2d} pixels or more: {names.max():4d}")

m = gaussian_filter(scores, 1.25)
names = label_components(m > 0.8, connectivity=8, min_area_px=1)
near, _ = label(binary_dilation(names > 0, np.ones((3, 3)), iterations=3), np.ones((3, 3)))
print("blurred:", names.max(), "pieces, and with gaps up to 6 pixels closed:", len(np.unique(near[names > 0])))

masks, sure = [], []                                            # three blurs propose
for width in (0.7, 1.25, 2.5):
    m = gaussian_filter(scores, width)
    line = 5 * m[:, :25].std()
    names = label_components(m > line, connectivity=8, min_area_px=5)
    for k in range(1, names.max() + 1):
        masks.append(names == k)
        sure.append((m[names == k] / line).max())
kept = mask_nms(np.stack(masks), np.array(sure), 0.3, 1)        # (200, 200), 0 for nothing
print(len(masks), "proposals,", len(np.unique(kept)) - 1, "kept")
```
:::

The raw map has 2,001 pieces at this line, 25 of at least five pixels and 3 of at least twenty. Closing gaps takes one of eight pieces away. The three blurs make seven proposals, and two are left, which is the number of plumes.

(ftm-pieces-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one piece is one leak | two pads share a cloud | one large leak with two heads | [17.6](#ftm-touching) |
| noise doesn't clump | patches of odd ground | large false pieces | no area is large enough: look at the shape, [chapter 18](#ftm-ch18) |
| pixels of one size | another satellite | $A_{\min}$ means another area | give it in square metres |
| near means related | dense fields | wrong marriages | join along the wind only, [17.8](#ftm-wind-cone) |

If you remember one thing: **the smallest piece is a threshold too, and it's as strong as the other one.**

Next, in [17.5](#ftm-morphology), we clean the pieces themselves.

(ftm-pieces-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $A_{\min}$ | the smallest piece that counts | $\mathbb{N}$ | pixels |

:::

:::{dropdown} Words

- **Connected component**: pixels that you can walk between without leaving the mask. Here: a piece.
- **Non-maximum suppression**: of several pieces for the same plume, keep the surest.
- **Gap**: how far apart two pieces may be and still get the same number.
:::

`label_components` is in `geoops.measure` and `mask_nms` in `geoops.segment`, next to `merge_nearby_instances`, which joins pieces by distance. `PlumeMask` in `plumax.geo` labels and drops small pieces in one go. We checked that it draws the same mask as the steps above.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
