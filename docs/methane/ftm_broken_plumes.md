---
title: "19.5 · Plumes that are cut, torn or shared"
subtitle: "Follow the methane · how much?"
short_title: "19.5 Cut, torn and shared plumes"
description: "A plume that runs out of the picture, one with a hole in it, and two leaks under one outline. For each, a way that goes wrong and one that works, tested on simulated leaks, and three pairs of published plumes."
label: "ftm-broken-plumes"
date: "2027-01-01"
keywords: ["methane", "fetch", "fragments", "overlapping plumes", "missing data", "double counting", "Carbon Mapper"]
---

+++ {"part": "abstract"}

Real plumes run over the edge of the picture, lose a piece under a cloud, or flow into the next leak. The edge is harmless if your length shrinks with the plume: cut off after 1 km, lengths along the plume give 91 to 96 % of the leak, but the square root of the area only 69 %. A hole is harmless if you take its length off: with 800 m hidden you get 87 % and not 60 %, and the first piece alone does even better. Two leaks in one mask are the hard case. Lines before and behind the second one tell them apart, but only if the second is about as large as the first. And in a published list, two leaks 229 m apart share nine tenths of their gas, so you can't add up their rates.

+++

(ftm-broken-plumes-problem)=
## The problem

Everything in this chapter assumed a nice plume: it starts at the leak, it's in one piece, it ends inside the picture, and it's alone.

Now a pipeline bursts, and 10,000 kg/h come out. The plume is 10 km long and the picture isn't. A cloud's shadow hides a strip in the middle. And downwind there's a second leak that nobody knew about. Throw the picture away?

You don't throw away an altimeter track because it crosses an island. You mark the gap, and you take care that no step of the work treats it as sea at zero height.

**What can you still say about a leak if you don't see all of it?**

### Running example: a pipeline blowout

A simulated leak of 10,000 kg/h in a wind of 3 m/s, on the real desert of the last pages. For the statistics we use 91 simulated leaks above 2,000 kg/h which [19.4](#ftm-effective-wind) has *not* used for the fit. And at the end, three pairs of published plumes.

(ftm-broken-plumes-idea)=
## The idea

**ELI5: a photo with a thumb on it.** You still have your photo of the corridor, but somebody's thumb covers a part of it. You count 40 people. If you divide by the whole corridor, you get too few. If you divide by the part that you can *see*, you're fine. You only need to know how much the thumb covers.

:::{prf:algorithm} Cut, torn or shared
:label: ftm-broken-plumes-alg

**Input:** a map of gas, the place of each leak, the wind, and a map of pixels that can't be seen.

1. Use a length that ends where the plume is cut ([Step 1](#ftm-broken-plumes-step-1)).
2. Torn? Collect the pieces downwind, and take the hidden way off the length. Or use the first piece alone ([Step 2](#ftm-broken-plumes-step-2)).
3. Shared? Put lines before and behind the second leak ([Step 3](#ftm-broken-plumes-step-3)).
4. Count each pixel once ([Step 4](#ftm-broken-plumes-step-4)).
:::

(ftm-broken-plumes-cut)=
## Cut and torn

(ftm-broken-plumes-step-1)=
### Step 1: The edge of the picture

::::{figure}
:label: fig-ftm-broken-plumes-edge

:::{anywidget} figures/broken_plumes.mjs
:css: figures/start.css

{
  "figure": "edge",
  "alt": "A strong plume whose right part is hidden behind the edge of the picture, and below the estimated leak over the true one against the distance of the edge. The square root of the area falls to 0.59 at 600 metres, the other three stay between 0.88 and 1.01"
}
:::

Move the pointer to move the edge. The dark part isn't in the picture, and no method sees it.
::::

Three of the four don't care. Cut at 1 km, the circle and the lines still give 0.96 of the leak in the middle, and the longest way 0.91. The mass shrinks and the length shrinks with it, just as in [19.2](#ftm-mass-enhancement-step-1).

The **square root of the area** fails: 0.69 at 1 km and 0.59 at 600 m. Here's why. Cut a long, thin plume in half. The mass halves, but the square root of the area only falls by a factor of 1.4. So mass over length drops. Its wind was fitted to whole plumes, and a cut one is a different thing.

You may wonder why the two long lengths only reach 0.9 and not 1 on the right. These are strong leaks with long plumes, and the wind was fitted mostly on shorter ones, as we saw in [19.4](#ftm-effective-wind-step-4).

So an edge costs you little. What it costs is a bit of *scatter*, since a short plume holds fewer eddies to average over. For the lines, 8 of 10 plumes lie between 0.65 and 1.33 when cut at 1 km, and between 0.69 and 1.26 uncut.

(ftm-broken-plumes-step-2)=
### Step 2: A hole in the plume

Now hide a strip that begins 800 m from the leak. It could be a cloud's shadow, a dead detector or a river.

::::{figure}
:label: fig-ftm-broken-plumes-strip

:::{anywidget} figures/broken_plumes.mjs
:css: figures/start.css

{
  "figure": "strip",
  "alt": "The strong plume with a dark strip across it. With 800 metres hidden, the first piece alone gives 7,660 kilograms an hour, all pieces without care for the hole 5,450, and all pieces with the hole's length taken off 7,940"
}
:::

The blowout of 10,000 kg/h. The outline is made of all pieces that lie downwind.
::::

The mask falls apart, and only the first piece touches the leak. We can collect the others: a piece belongs to the plume if more than half of it lies in a **cone** of 30° to each side of the wind, with its tip at the leak. Then there are three ways to go on:

- **The first piece alone.** It ends at the hole, and its length too. That's Step 1 again.
- **All pieces, as if there were no hole.** The mass lacks the hidden gas, and the length runs right through the hole.
- **All pieces, without the hole's length.** What you can't see counts neither in the mass nor in the length.

::::{figure}
:label: fig-ftm-broken-plumes-strips

:::{anywidget} figures/broken_plumes.mjs
:css: figures/start.css

{
  "figure": "strips",
  "alt": "The estimated leak over the true one against the width of the hole. If the hole is not counted the estimate falls to 0.60 at 800 metres and 0.46 at 1,200. The other two ways stay level, between 0.85 and 1"
}
:::

91 strong leaks, with holes of different widths.
::::

The second way is the obvious one, and it's wrong: 0.60 with a hole of 800 m, and 0.46 with 1,200 m. The third stays at 0.85 to 0.89, as good as with no hole at all (0.86).

And the surprise: **the first piece alone does better.** It gives 1.00 in the middle, and 8 of 10 lie between 0.76 and 1.21. With all pieces it's 0.58 to 1.12.

Is it because the far pieces are thin, and much of their gas is under the line? No. We did it again with all the gas outside the hole, without mask or desert, and got nearly the same: 1.02 and 0.89. Part of it is luck. Near the leak the gas is slower than our fitted wind, so short plumes read a bit high, and that makes up for the 12 % that strong leaks read low. So don't count on the 1.00. But you don't *need* the far pieces. The cone is for the case where the first piece is very short.

(ftm-broken-plumes-shared)=
## Shared

(ftm-broken-plumes-step-3)=
### Step 3: Two leaks in one mask

The last case is the hardest. A second leak, 1.6 km downwind and 400 m to the side. Its gas and that of the first one flow together. There's only one outline, so what does it hold?

::::{figure}
:label: fig-ftm-broken-plumes-two

:::{anywidget} figures/broken_plumes.mjs
:css: figures/start.css

{
  "figure": "two",
  "alt": "Two leaks whose plumes flow into one outline, and below the flux through lines across it. The mean is 3,950 kilograms an hour before the second leak and about 6,300 behind it"
}
:::

Two leaks of 4,000 kg/h each.
::::

Treat it as one plume, and you get 4,510 kg/h. That's neither one leak nor both. Mass over length assumes that the gas comes in at the beginning. Here half of it comes in on the way, and hasn't filled the whole length.

Lines can do better, since they know *where*. Before the second leak only the first one crosses them. Behind it, both do. So the **step** between the two is the second leak:

$$
Q_2 = \bar{Q}_\text{behind} - \bar{Q}_\text{before}
$$

We leave out 300 m behind each leak, where the wind is still wrong, and correct each line with the curve of [19.3](#ftm-flux-lines-step-3). Here that gives 3,950 and 2,330. The first is right, and the second is 40 % too low. Is that typical?

::::{figure}
:label: fig-ftm-broken-plumes-second

:::{anywidget} figures/broken_plumes.mjs
:css: figures/start.css

{
  "figure": "second",
  "alt": "Estimates for two leaks as a share of the first. When both are equal, the first comes out at 1.01 with 8 of 10 between 0.73 and 1.32, the second at 0.76 between 0.13 and 1.66, and one mask for both gives 1.18 where 2 would be right"
}
:::

200 pairs of plumes for each size of the second leak.
::::

The first leak is fine, whatever the second one does: 1.01 in the middle, and 8 of 10 between 0.73 and 1.32. The second is a difference of two jumpy numbers, and that's never good. If it's as large as the first, 8 of 10 lie between 0.13 and 1.66. In the middle it's 0.76, so it reads too low as well. You can just about say that it's there. If it's a quarter of the first, you get anything from −0.61 to 0.76, and you can't even say that.

**One mask for both is the worst.** It has nice short bars, and it's wrong: for two equal leaks it finds 59 % of the sum. A small scatter isn't the same as a small error.

To do better, you need to know what each plume looks like, and fit both to the picture at once. That's [chapter 20](#ftm-ch20).

(ftm-broken-plumes-step-4)=
### Step 4: Published pairs

In the scene near Deir ez-Zor, three pairs of published plumes share an outline:

::::{figure}
:label: fig-ftm-broken-plumes-shared

:::{anywidget} figures/broken_plumes.mjs
:css: figures/start.css

{
  "figure": "shared",
  "alt": "Three pairs of published leaks over the desert. E and F lie 229 metres apart at the head of one plume. H lies 2.7 kilometres upwind of I, and K 941 metres upwind of J"
}
:::

Each pair sits in one outline. The masses count what lies in the circle that Carbon Mapper used for each leak.
::::

**E and F: the same gas, twice.** Two leaks, 229 m apart, next to each other. They have a published mass of 209 and 214 kg, together 423. But our map has only 251 kg there if each pixel counts once, and 590 of the 639 pixels are in both circles. So their rates, 1,150 kg/h each, mostly describe one and the same plume. If you add them up you get 2,300. Counted once, our mass with their wind and the longer of their two lengths gives about 1,350. Is it one leak or two? This picture can't say. But it isn't 2,300.

**H and I: one blows into the other.** I lies 2.7 km downwind of H. No pixel is counted twice, so the two masses add up. But part of the gas that flies over I may come from H. In the same circle around I, we find 580 kg and Carbon Mapper has 229. They seem to have taken off something that we haven't. We don't know how.

**J and K** have only 32 of 491 pixels in common. There it hardly matters.

None of this means that the list is bad. Each rate is a fair answer for *its* leak. It's the adding up that goes wrong. **Before you sum a list of leaks, check if they share pixels.**

(ftm-broken-plumes-code)=
## The code

plumax doesn't have these steps yet, so this block brings its own: the pieces in the cone, the length that you can see, and the step between two leaks.

:::{dropdown} Cones, holes and steps
```python
import numpy as np
from scipy.ndimage import label

SIZE, WIND, LEAK = 39.2, 3.0, (30, 0)                               # m, m/s, pixel


def downwind_pieces(mask, leak=LEAK, half_angle=30.0):
    """The pieces of a mask that lie in a cone downwind of the leak. The wind blows to the right."""
    row, column = np.indices(mask.shape)
    along, across = column - leak[1], np.abs(row - leak[0])
    cone = across <= along * np.tan(np.radians(half_angle)) + 1     # a pixel of room at its tip
    names, count = label(mask, np.ones((3, 3)))
    own = [n for n in range(1, count + 1) if cone[names == n].mean() > 0.5]
    return np.isin(names, own)


def rate(gas, mask, hidden=None, wind=WIND, leak=LEAK):
    """kg/h from the gas that we see over the way that we see. `hidden` marks dark columns."""
    far = np.flatnonzero(mask.any(0)).max() + 1                     # the last column with gas
    seen = far - leak[1] - (0 if hidden is None else hidden[leak[1] : far].sum())
    return wind * gas[mask].sum() * SIZE**2 / (seen * SIZE) * 3600


def two_leaks(gas, mask, second, gap=8, wind=WIND):
    """kg/h of two leaks: the lines before column `second`, and the step behind it."""
    flux = np.where(mask, gas, 0).sum(0) * SIZE * wind * 3600
    first = flux[gap:second].mean()
    return first, flux[second + gap : 2 * second].mean() - first


def plume(kg_per_hour, start=0, aside=0):
    x = (np.arange(140) - start + 0.5) * SIZE
    y = (np.arange(61) - LEAK[0] - aside)[:, None] * SIZE
    width = 40 + 0.05 * np.maximum(x, 0)
    shape = np.exp(-0.5 * (y / width) ** 2) / (np.sqrt(2 * np.pi) * width) * (x > 0)
    return kg_per_hour / 3600 / WIND * shape                        # kg m-2


gas, hidden = plume(10_000), np.zeros(140, bool)
hidden[20:41] = True                                                # 800 m in the dark
dark = np.where(hidden, 0, gas)
pieces = downwind_pieces(dark > 5e-5)
print("whole plume    ", round(rate(gas, gas > 5e-5)))
print("cut at 1 km    ", round(rate(gas[:, :26], gas[:, :26] > 5e-5)))
print("hole forgotten ", round(rate(dark, pieces)))
print("hole taken off ", round(rate(dark, pieces, hidden)))
both = plume(4000) + plume(4000, start=41, aside=10)
print("two leaks      ", [round(float(q)) for q in two_leaks(both, both > 5e-5, second=41)])
```
:::

Issues [#495](https://github.com/jejjohnson/plumax/issues/495) and [#499](https://github.com/jejjohnson/plumax/issues/499) are there to bring this into the library.

(ftm-broken-plumes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know where nothing can be seen | thin haze, a soft shadow | a plume that gets fainter and not dark | a map of the noise, pixel by pixel |
| pieces in the cone are ours | another leak sits downwind | a "piece" that's too bright for its distance | look for its head, [chapter 17](#ftm-ch17) |
| we know where the second leak is | nobody told us | a step in the lines, or just a clump | a second picture on another day |
| both leaks feel the same wind | hills, a valley, a coast | a step that isn't a leak | lines with a wind of their own |
| the plume's head is in the picture | the leak is outside the edge | gas that comes in from the side | no rate. You don't know how long it's been flying |

If you remember one thing: **count the gas that you see over the way that you see. And count it once.**

That's the end of the chapter. You can now get from a map to a leak in kg/h, with an error bar that holds. But we threw away a lot: the *shape* of the plume, which knows about the wind, and about the second leak too. [Chapter 20](#ftm-ch20) uses it, and fits a whole plume to the picture.

(ftm-broken-plumes-words)=
## Words and symbols

:::{dropdown} Words

- **Edge, fetch**: how far from the leak we can follow the gas.
- **Hole**: a strip in which nothing can be seen.
- **Cone**: the sector of 30° to each side of the wind, with its tip at the leak.
- **$Q_2$**: the second leak, in kg/h.
- **$\bar{Q}_\text{before}$, $\bar{Q}_\text{behind}$**: the mean flux through the lines on each side of the second leak.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-mass-balance/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-mass-balance). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The published plumes, their outlines and their rates are by Carbon Mapper and come with Planet's scenes [@duren2025].
