---
title: "18.5 · Is it shaped like a plume?"
subtitle: "Follow the methane · is it real?"
short_title: "18.5 Shaped like a plume?"
description: "Plumes are long and thin, they say. So measure the length, the width and the skeleton of a candidate, and drop the round ones. We do it to 24 published plumes, 365 false finds and 485 finds of our own leaks, and the rule throws away more plumes than we'd like."
label: "ftm-shape"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "morphology", "skeleton", "shape filter", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A plume is a ribbon in the wind, so a round candidate looks suspicious. `PlumeShapeFilter` turns that into a rule with a skeleton, a long axis and a width. With the numbers it first came with, it stops 362 of 365 false finds. It also stops 13 of 24 published plumes and 467 of 485 finds of our own leaks. So we changed its defaults. Two rules do the damage: most finds have fewer than 50 pixels, and the skeleton of a wide plume ends before the plume does. The shape does carry some information. But pieces of real plumes aren't more stretched than false finds at all.

+++

(ftm-shape-problem)=
## The problem

The last three pages tested the **light** of a candidate. They never looked at the picture. You do, though. If you show somebody a map of a plume, they'll say "oh yes, that's one" before you've explained a thing. They see a narrow end, a wide end, and something in between that looks like smoke.

Can a rule do that?

**Do length and width tell a plume from a false find?**

### Running example: thirteen scenes

Shape needs no spectra, so we can use many scenes: the three of [18.1](#ftm-fools), four more with published plumes (Pakistan, Siberia and two off Brazil), and six without any, all from [16.2](#ftm-unet). In each one the line leaves up to 30 false finds in the clean ground. We get four groups:

- 24 **published outlines** by Carbon Mapper, of 20 pixels or more,
- 127 pieces of the **published plumes as our filter sees them**, above its line,
- 485 finds of **our own leaks**, ragged ones of 344 to 1,190 kg/h in three scenes,
- 365 **false finds**.

(ftm-shape-idea)=
## The idea

**ELI5: the fish and its bones.** To say how long a curled-up fish is, you don't use a ruler from end to end. You follow the spine. A plume that bends in the wind has a spine too. You find it if you peel the plume like an onion, layer by layer, until only a line is left. That line is called the **skeleton**.

The gate in `PlumeShapeFilter` follows Pérez-Carrasco and others [@perezcarrasco2026], who put it behind a neural network for MethaneSAT. For each mask $\hat{\mathbf{m}}$ it measures

:::{important} Two numbers of a shape

$$
\rho = \frac{\ell_\text{skel}}{\ell_\text{maj}},
\qquad
w = \frac{|\hat{\mathbf{m}}|}{\ell_\text{skel}}
$$ (ftm-shape-eq-two)

$\ell_\text{skel}$ is the longest way along the skeleton, $\ell_\text{maj}$ the long axis of an ellipse of the same spread, and $|\hat{\mathbf{m}}|$ the number of pixels.
:::

$\rho$ asks if the spine is as long as the plume, or longer because it bends. $w$ is the width. plumax's gate first came with these numbers: keep a mask if it has at least 50 pixels, if $1 \le \rho \le 10$ and if $1 \le w \le 100$. We call them the **first defaults**. They aren't the defaults any more, and this page shows why.

(ftm-shape-look)=
## Look at some

::::{figure}
:label: fig-ftm-shape-shapes

:::{anywidget} figures/shape.mjs
:css: figures/start.css

{
  "figure": "shapes",
  "alt": "Six masks with their skeletons for each of four groups: published outlines, published plumes as the filter sees them, our leaks, and false finds"
}
:::

Tap a mask to see its numbers. The dark line is the skeleton.
::::

Start with the published outlines. They look like plumes, and their skeletons look like spines. Now look at the same plumes **as the filter sees them**. What we have in practice is the core, with holes and frayed edges. The step from the one to the other is work that somebody did: smoothing, growing, and looking.

Then the false finds. Some are round. But others are thin and bent, like any five pixels that happen to touch.

(ftm-shape-gate)=
## What the gate does

::::{figure}
:label: fig-ftm-shape-gate

:::{anywidget} figures/shape.mjs
:css: figures/start.css

{
  "figure": "gate",
  "alt": "The share of each group that passes the gate with four settings. With the first defaults 11 of 24 published outlines pass, 19 of 127 pieces, 18 of 485 finds of our leaks and 3 of 365 false finds"
}
:::

The same gate with four sets of numbers.
::::

With the first defaults, 3 of 365 false finds pass. Great! But so do only 18 of 485 finds of our leaks, and 11 of the 24 published outlines. Why does a rule for plumes throw out plumes?

**The size rule** hits the leaks: 413 of 485 finds have fewer than 50 pixels. A leak of 639 kg/h fills a few dozen pixels of 33 to 39 m. 50 pixels is a fine rule for an instrument with 5 m pixels on a plane.

**The ratio rule** hits both, 435 of the 485 finds and 13 of the 24 outlines. Peeling stops about half a width before the end of the plume, at both ends. Also, the ellipse with the same spread is about 15 % longer than a straight ribbon. So even a thin straight plume only gets to $\rho \approx 0.87$, and a wide one to less. A rule that asks for at least 1 drops straight plumes and lets winding ones through.

In the paper the rule points the other way: a mask is dropped if $\rho$ is *more* than 1.25, because a spine that winds too much isn't a plume. Nobody asks for at least 1. **That's now the default of `PlumeShapeFilter`**, without a limit on the size. With that rule 23 of 24 outlines pass. But so do 347 of 365 false finds. It was made for large masks from a network, and ours are too small to wind.

We can look for a middle: any size, $\rho$ between 0.6 and 1.5, and a width between 2 and 12 pixels. That's the button "tighter". Now 115 of 485 finds of our leaks pass, and 51 of 365 false finds. That's 24 % against 14 %. It's a hint, no more, and it still drops 13 of the 24 outlines.

(ftm-shape-chance)=
## Is there anything in it?

A gate has five numbers to choose, and a bad choice can hide a good idea. So we ask without any gate: take one plume and one false find. How often does the plume have the larger value? If a number knows nothing, it's 50 %.

::::{figure}
:label: fig-ftm-shape-chances

:::{anywidget} figures/shape.mjs
:css: figures/start.css

{
  "figure": "chances",
  "alt": "The chance that a plume has more of each of seven numbers than a false find. For our leaks the stretch reaches 79 percent, the long axis 77 and the number of pixels 75. For finds of 5 to 25 pixels they reach 73, 70 and 67, and the skeleton ratio 49. For pieces of published plumes stretch gives 45 percent"
}
:::

The dashed line is a coin.
::::

Three things to see here.

1. **Size does most of it.** The plain number of pixels ranks a leak above a false find in 75 % of the pairs. The long axis gets to 77 %, but it's long *because* the find is large. If we compare only finds with exactly the same number of pixels, it falls to 58 %.
2. **Stretch helps our leaks.** That's the long axis over the short one. It gives 79 %, and among finds of exactly the same size it's still 67 %. So there's something in it that size doesn't know.
3. **It doesn't help with real plumes.** For the pieces of published plumes it's 45 %, a bit worse than a coin.

Why is that? Our guess is the width. Our ragged leaks are narrow. The short axis of a find is 2.3 pixels in the middle, as for the false finds, and 3.2 for the pieces of published plumes. We saw in [16.1](#ftm-implant) that real plumes are wider and patchier. So a rule that was tuned on simulated leaks would have looked good, and failed on real ones.

::::{figure}
:label: fig-ftm-shape-numbers

:::{anywidget} figures/shape.mjs
:css: figures/start.css

{
  "figure": "numbers",
  "alt": "Every candidate by its number of pixels and its stretch, false finds against one of the three other groups. False finds have up to 152 pixels. Published outlines are larger than nearly all of them"
}
:::

Each dot is a candidate. Pick what to compare the false finds with.
::::

The published outlines lie far to the right, away from nearly every false find. That's the one shape test that works without any trouble: **none of our 365 false finds has more than 152 pixels.** The largest one is the solar park of [18.1](#ftm-fools). We make a score out of size in [18.7](#ftm-area).

(ftm-shape-code)=
## The code

The block measures a straight plume, a bent one and a disc, and puts them through the gate.

:::{dropdown} A skeleton, an axis and a gate
```python
import numpy as np
from plumax.geo import PlumeShapeFilter
from skimage.measure import regionprops
from skimage.morphology import skeletonize

y, x = np.mgrid[:60, :90]
straight = (abs(y - 30) < 2 + (x - 10) / 12) & (x > 10) & (x < 75)
bent = (abs(y - 30 - 14 * np.sin(x / 9)) < 3) & (x > 10) & (x < 75)
disc = (y - 30) ** 2 + (x - 45) ** 2 < 12**2

for name, m in (("straight", straight), ("bent", bent), ("disc", disc)):
    spine = skeletonize(m).sum()                       # pixels, near enough to a length
    long = regionprops(m.astype(int))[0].axis_major_length
    for words, gate in (("first", dict(
        min_area_px=50, min_fiber_to_major_ratio=1, max_fiber_to_major_ratio=10)),
        ("defaults", {}), ("0.6 to 1.5", dict(
        min_fiber_to_major_ratio=0.6, max_fiber_to_major_ratio=1.5, max_fiber_width=12))):
        kept = np.asarray(PlumeShapeFilter(**gate)(m.astype("int32"))).any()
        print(f"{name:9s} pixels {m.sum():4d}  spine {spine:3d}  axis {long:3.0f}  "
              f"{words:10s} -> {'kept' if kept else 'dropped'}")
```
:::

(ftm-shape-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| plumes are long and thin | the wind is weak, or the leak just started | a round plume | use the wind speed before you use the shape |
| the mask is the whole plume | always, above a filter's line | holes and pieces | smooth, or join pieces first |
| the pixels are small | satellites | plumes of 10 to 50 pixels | no rule on size in pixels, use m² |
| false finds are round | rivers, roads, field borders | long and thin false finds | check the map of roads |
| the numbers of the gate travel | another instrument | everything dropped, or nothing | look at $\rho$ and $w$ of known plumes first |

If you remember one thing: **before you use somebody's shape rule, run it on plumes that you know.** It takes a minute, and here the first rule dropped half of them.

Next, in [18.6](#ftm-wind), we ask for the direction of the candidate. That one comes from outside the picture.

(ftm-shape-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\hat{\mathbf{m}}$ | the mask of a candidate | $\{0, 1\}^{D_y \times D_x}$ | — |
| $\ell_\text{skel}$ | the longest way along the skeleton | $\mathbb{R}$ | pixels |
| $\ell_\text{maj}$ | the long axis of the ellipse with the same spread | $\mathbb{R}$ | pixels |
| $\rho$ | skeleton over long axis | $\mathbb{R}$ | — |
| $w$ | the mean width, pixels over skeleton | $\mathbb{R}$ | pixels |

:::

:::{dropdown} Words

- **Skeleton**: the line that's left if you peel a shape from all sides at the same speed.
- **Stretch**: long axis over short axis, 1 for a disc.
- **Chance to rank right**: how often a plume has the larger number in a random pair of a plume and a false find. Also called AUC.
:::

`PlumeShapeFilter` is in `plumax.geo`, and the skeleton and the axes come from scikit-image. The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes and their outlines are by Carbon Mapper and come with Planet's scenes.
