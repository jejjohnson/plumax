---
title: "17.5 · Morphology: open, close, fill holes, skeleton"
subtitle: "Follow the methane · draw the plume"
short_title: "17.5 Morphology"
description: "A mask cut from a noisy map has crumbs, holes and frayed edges. Two moves, shrink and grow, clean it. On a huge simulated blowout closing helps a lot. On small leaks opening is a disaster: it erases what you were looking for. On large ones it pays."
label: "ftm-morphology"
date: "2027-01-01"
keywords: ["methane", "morphology", "opening", "closing", "skeleton", "plume length"]
abbreviations:
  IoU: intersection over union, the overlap of two masks
---

+++ {"part": "abstract"}

Shrink a mask by a pixel, or grow it by one. From these two moves come opening, which removes crumbs, and closing, which mends holes. On a simulated blowout of 15 t/h that is 14 km long, closing and filling raise the overlap with the truth from 0.28 to 0.45. Opening halves it to 0.15 and cuts the plume's length from 13.4 to 7.7 km. With opening, half of our ordinary leaks are found only from 411 kg/h on, against 231 without. But if every method may have ten false pieces, opening and then closing is the best way to clean the raw map for the largest leaks. A blur does a little better still. The skeleton gives the length along the plume, which is 14 km. The square root of the area, which many papers use as the length, is 5.1 km.

+++

(ftm-morphology-problem)=
## The problem

Cut the raw map of a plume at a line, and you get lace. Inside the plume, single pixels read low and leave holes. Outside, single pixels read high and leave crumbs. The edge frays.

For a picture it doesn't matter. For numbers it does. Holes miss gas. And the next chapters need the plume's **length**, because the time that the gas took to get there is its length over the wind speed. What's the length of lace?

### Running example: a blowout

When a well or a pipeline loses control, it can let out tonnes of methane an hour for days. We simulate one of 15 t/h in a wind of 4 m/s, and put it into the Syrian desert of chapter 12. Its plume runs out of the scene after 14 km. This time we don't blur first, so that you see what morphology does on its own.

(ftm-morphology-idea)=
## The idea

**ELI5: sandpaper and putty.** Sand the whole stain by a hair, and small specks are gone. Then put back a hair all round: the big stain is as before, and the specks stay away. The other way round, spread putty over everything by a hair. Small holes fill up. Then sand that hair off again, and the holes stay filled.

It's what you do to a land mask before you run an ocean model: fill the lakes, and close the straits that are one cell wide.

:::{prf:algorithm} Clean a mask
:label: ftm-morphology-alg

**Input:** a mask, and a small square, here 3 by 3 pixels.

1. Learn two moves: shrink and grow ([Step 1](#ftm-morphology-step-1)).
2. Close to mend holes and gaps. Open to remove crumbs, if you dare ([Step 2](#ftm-morphology-step-2)).
3. Fill what is still a hole ([Step 3](#ftm-morphology-step-3)).
4. Thin the mask to a line, and measure that ([Step 4](#ftm-morphology-step-4)).
:::

(ftm-morphology-moves)=
## Two moves

(ftm-morphology-step-1)=
### Step 1: Shrink and grow

Lay a square of 3 by 3 pixels on each pixel of the mask.

:::{important} The two moves

- **Shrink** (erosion): keep a pixel only if *all nine* under the square are on.
- **Grow** (dilation): switch a pixel on if *any* of the nine is on.
- **Open** = shrink, then grow. **Close** = grow, then shrink.
:::

Try it.

::::{figure}
:label: fig-ftm-morphology-stamp

:::{anywidget} figures/morphology.mjs
:css: figures/start.css

{
  "figure": "stamp",
  "alt": "A small mask of 13 by 16 pixels with a diagonal plume, two holes and four crumbs. Buttons shrink, grow, open and close it. Opening removes the crumbs and the thin upper end of the plume, and leaves 33 of 58 pixels"
}
:::

Tap pixels to draw your own. Press open, and see what it does to the thin end of the plume.
::::

Opening took the crumbs. It also took the thin end of the plume, and that's where the source is. **Whatever is narrower than the square is a crumb to it**, and a plume near its source is one or two pixels wide.

(ftm-morphology-step-2)=
### Step 2: Clean the blowout

::::{figure}
:label: fig-ftm-morphology-blowout

:::{anywidget} figures/morphology.mjs
:css: figures/start.css

{
  "figure": "blowout",
  "alt": "The Syrian desert, 320 by 607 pixels, with a blowout that runs from the top left to the lower edge, 14 kilometres long. The line alone gives a ragged strip of 4,883 pixels inside the true plume of 17,144. Closing and filling give 7,668 pixels"
}
:::

The black outline is the truth. Go through the buttons, and watch the area and the length.
::::

| Mask | pixels | overlap | length, km |
|---|---:|---:|---:|
| the truth | 17,144 | 1 | 14.0 |
| a line at 1.3 | 4,883 | 0.28 | 13.4 |
| open | 2,639 | 0.15 | 7.7 |
| open, then close | 2,974 | 0.17 | 9.3 |
| close | 7,497 | 0.44 | 13.6 |
| close, then fill | 7,668 | 0.45 | 13.5 |
| blur and two lines | 9,060 | 0.53 | 12.9 |

All rows but the last start from the same line, 1.3. We didn't ask for ten false pieces here, and closing has many more of them than opening. So read the table as "what does this move do to *this* mask".

Here closing wins over opening by a mile. It connects the lace, and the lost pixels were mostly holes. Opening eats the lace, because in a noisy map almost everything is narrower than three pixels somewhere.

And the last row puts morphology in its place. The blur and the two lines of [17.3](#ftm-two-thresholds), without any cleaning, do better than all of it. **Cleaning works on the mask, which has already forgotten how bright each pixel was.** A blur works on the map, which still knows.

Even the best mask holds half of the plume. Part of the rest is faint and wide. But there's another reason, and you can see it in the picture: a dark blue band of desert to the left and right of the source, from top to bottom. The plume is so large that it pulls up the zero of each detector column that it runs along. So the map reads too little all over the plume. Even the *true* mask holds only 55 % of the gas. [13.4](#ftm-two-passes) repairs that with a second pass.

(ftm-morphology-step-3)=
### Step 3: Fill holes

A hole that is larger than the square survives closing. `remove_small_holes` fills every hole up to a size, here 100 pixels. It's the harmless one: gas doesn't have holes of 100 pixels, as a rule. Here it adds 171 pixels.

(ftm-morphology-small)=
## And small leaks?

::::{figure}
:label: fig-ftm-morphology-small

:::{anywidget} figures/morphology.mjs
:css: figures/start.css

{
  "figure": "small",
  "alt": "The leak found half of the time, for five ways to clean, on the raw map and on the blurred one. On the raw map the line alone needs 231 kilograms an hour, opening 411, closing 241, opening then closing 351"
}
:::

Each way has its own line, so that all of them leave ten false pieces.
::::

With ten false pieces for each, **opening turns a detector of 231 kg/h into one of 411.** It does remove false pieces, so the line may sink a lot, from 2.6 to 1.2 noises. But a small plume has no square of nine bright pixels to offer. Closing doesn't hurt, 241, and doesn't help. After a blur the story is the same: 238 without, 332 with opening.

And how well are they *drawn*? That depends on the size. On the raw map, with ten false pieces for each:

| Overlap | 311 kg/h | 965 kg/h | 3,000 kg/h |
|---|---:|---:|---:|
| the line alone | 0.09 | 0.34 | 0.50 |
| close | 0.07 | 0.31 | 0.45 |
| open | 0.03 | 0.30 | 0.55 |
| open, then close | 0.05 | 0.37 | 0.61 |

With the crumbs gone the line may sink, and a large plume survives the sanding. So for large plumes sanding pays, if you use what it wins. A blur does the same without losing the small ones, 0.37 at 548 kg/h and 0.64 at 3,000.

So clean late. Find the plumes first, and then tidy the masks that you keep.

(ftm-morphology-length)=
## How long is a plume?

(ftm-morphology-step-4)=
### Step 4: The skeleton

Peel a mask from all sides, as long as it stays in one piece. In the end there's a line left that is one pixel wide: the **skeleton**. Its longest path is the plume's centreline, and `skeleton_length` measures it in kilometres.

For our blowout it's 14.0 km in the truth, and between 12.9 and 13.6 in all the masks that kept the plume whole. Though the masks differ by a factor of two in area, their length hardly moves. **For this plume the length is the sturdiest number of the mask**, as long as it doesn't break. Opening broke it, and got 7.7. (It had some help: the plume leaves the scene, so the far end is at the same place for all.)

Now compare another length that you'll meet in [chapter 19](#ftm-ch19): the square root of the area. It's popular because you can't get it wrong. For the true mask it's 5.1 km, and for the line alone 2.7. That's not the plume's length at all. It's a number with the unit of a length. You may use it, but then the wind speed that goes with it has to be calibrated for *that* number.

(ftm-morphology-code)=
## The code

:::{dropdown} Clean a mask, and measure its length
```python
import numpy as np
from geoops.mask import close_mask, open_mask, remove_small_holes
from geoops.measure import label_components, skeleton_length

rng = np.random.default_rng(0)
x, y = np.arange(300), np.arange(160)[:, None]
middle = 80 + 20 * np.sin(x / 60)                               # the plume bends
wide = 1.5 + 0.05 * np.maximum(x - 20, 0)
gas = np.where(x >= 20, 30 * np.exp(-0.5 * ((y - middle) / wide) ** 2) / wide, 0)
truth = gas > 0.8
mask = gas + rng.normal(size=gas.shape) > 1.8                   # lace


def largest(m):
    names = label_components(m, connectivity=8, min_area_px=1)
    return names == np.bincount(names.ravel())[1:].argmax() + 1


ways = {"truth": truth, "the line alone": mask, "open": open_mask(mask), "close": close_mask(mask),
        "close, fill": remove_small_holes(close_mask(mask), 100)}
for name, m in ways.items():
    on = largest(m)
    iou = (on & truth).sum() / (on | truth).sum()
    length = skeleton_length(on, step=(0.04, 0.04))             # km a pixel, down and across
    print(f"{name:16s} {on.sum():6d} pixels   overlap {iou:.2f}   length {length:5.1f} km   "
          f"root of the area {0.04 * on.sum() ** 0.5:.1f} km")
```
:::

The line alone overlaps with the truth by 0.56, opening gives 0.29 and closing 0.84. The length is 12.5 km in the truth and about 13 in every mask but the opened one, which has 8.5. This map is kinder than the desert: the plume is brighter.

(ftm-morphology-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the plume is wider than the square | near the source, and for small leaks | opening erases it | close only, or a blur first |
| holes are mistakes | two arms of a plume around clean air | a filled lake | limit the size of a hole |
| a mask has one centreline | plumes that fork | the longer arm wins | the mean distance from the source |
| pixels are square | 39.9 by 38.5 m here | a few per cent in the length | give both steps, as the code does |

If you remember one thing: **sanding erases small plumes, since each plume starts out thinner than your sandpaper. So mend holes, and sand only what is large.**

Next, in [17.6](#ftm-touching), one mask holds two plumes.

(ftm-morphology-words)=
## Words and symbols

:::{dropdown} Words

- **Erosion, dilation**: shrink and grow by the shape of a small square.
- **Opening, closing**: shrink then grow, and grow then shrink.
- **Structuring element**: the small square itself.
- **Skeleton**: the thin line in the middle that is left when you peel a mask.
:::

The moves are in `geoops.mask`, with `remove_small_holes`, and `skeleton_length` is in `geoops.measure`.

The fits and the drawing code are in GeoBench, in [`reports/ftm-segmentation/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-segmentation). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes, which we leave out of the clean ground, are by Carbon Mapper and come with Planet's scenes.
