---
title: "18.2 · Seeds and a background pool"
subtitle: "Follow the methane · is it real?"
short_title: "18.2 Seeds and a pool"
description: "To test a candidate you compare its light with the light of similar ground without gas. So you need two sets of pixels. Choosing them sounds boring, and it's where the test can fool itself."
label: "ftm-seeds"
date: "2027-01-01"
keywords: ["methane", "plume vetting", "seeds", "background pool", "regression to the mean", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

The test of this chapter divides the light of a candidate by the light of ground next to it. First we need the pixels: **seeds**, the strongest ones of the candidate, and a **pool** of calm pixels around it. We take a published plume in the Syrian desert and try every choice. Strongest pixels are partly luck. In places without any gas the five strongest pixels of an outline read 319 ppm·m. Growing the seeds by one pixel takes most of that away. In 32 finds of our own leaks, whose gas we know, the choice of seeds hardly matters: the middle find reads 1 to 7 % too much.

+++

(ftm-seeds-problem)=
## The problem

In [18.1](#ftm-fools) we looked at the light of candidates by eye. Now we want a number: does the light have methane's **shape**? For that we need to know what the light would be *without* the gas. In the desert nobody can tell us, but the sand next to the plume is a good guess.

It's the oldest trick in remote sensing. If you want the sea surface temperature signal of a river plume, you compare it with the water just outside, on the same day, through the same air. Everything that's the same on both sides cancels.

**Which pixels have the gas, and which ones are the same ground without it?**

### Running example: plume B in the desert

It's one of the 12 plumes that Carbon Mapper published in the scene of [12.1](#ftm-matched-filter), at 947 kg/h. Our line for 30 false finds cuts it into pieces. The largest one has 87 pixels, and that's our candidate.

(ftm-seeds-idea)=
## The idea

**ELI5: is the soup salted?** You want to know if somebody put salt into one pot. So you taste that pot, and then another pot of the same soup. You don't compare it with tea. And you stir first. If you always take the spoon that looks saltiest, you'll find salt everywhere.

:::{prf:algorithm} Seeds and pool
:label: ftm-seeds-alg

**Input:** the filter's map $\hat{\Delta X}$, one candidate, and the masks of all the others.

1. Drop the top percent of the candidate's pixels. They may be broken ones.
2. Take the $k$ strongest of what's left: the **seeds** $\mathcal{I}$.
3. Grow them by one pixel, but stay inside the candidate.
4. Draw a box around the seeds. Everything in it that's calm, $|\hat{\Delta X}| < c$, and isn't part of any candidate, is the **pool** $\mathcal{O}$.
:::

In `plumax.vetting` the steps are `select_seeds` and `background_pool`. We use the settings of EMIT's vetting for the seeds, 40 of them, grown by one pixel. Calm means less than 60 ppm·m here, and the box goes 60 pixels beyond the seeds.

(ftm-seeds-choose)=
## Try it

::::{figure}
:label: fig-ftm-seeds-choose

:::{anywidget} figures/seeds.mjs
:css: figures/start.css

{
  "figure": "choose",
  "alt": "A piece of the filter's map around plume B. The seeds are dark pixels inside the candidate's outline, the pool is blue pixels spread over the ground around it, and grey areas are other candidates and published plumes that are kept out"
}
:::

Choose the number of seeds, and how far they grow.
::::

With 5 seeds you look at the core of the plume, and the test reads a lot of gas: 3,440 ppm·m. With all 87 pixels you look at the whole plume and it reads 644. They answer for different pixels, and the first number rests on two pairs, with some luck in them. So **a gas amount from this test belongs to its seeds**, and you can't compare two candidates if one has 5 seeds and the other has 160.

Look at the grey area too. The published outline of the plume is much larger than our candidate. Its rim has gas that's too thin for the filter's line. If we didn't keep it out, it would end up in the pool, and we'd divide gas by gas.

(ftm-seeds-luck)=
## Strong pixels are lucky pixels

Here's the trap. We chose the seeds **because** they read high. Some read high because they have gas. Others because their noise went up. To see how much that matters, we take the outline of our candidate, put it in 30 places without gas, and choose seeds as if it were a plume:

::::{figure}
:label: fig-ftm-seeds-bias

:::{anywidget} figures/seeds.mjs
:css: figures/start.css

{
  "figure": "bias",
  "alt": "The gas that the filter and the test read in outlines without any gas, by the number of seeds. With 5 seeds both read 310 to 320 ppm m. With 80 or more they're close to zero. If the seeds grow by one pixel, the test reads 78 with 5 seeds and 36 with 40"
}
:::

The right answer is zero everywhere.
::::

With five seeds the filter reads 319 ppm·m where there's nothing, and the test agrees with 313. Of course it does. **Both look at the same light.** The noise that fooled the filter is still in the pixels when the test arrives.

The step that looks like a detail fixes most of it. The neighbours of a lucky pixel aren't lucky. So if the seeds grow by one pixel, real gas comes along, since plumes are wider than one pixel, and luck gets diluted: 78 ppm·m with five seeds, and 36 with forty.

It doesn't go to zero, because the test can't read less than nothing. Half of the time it says 0, otherwise something small and positive.

(ftm-seeds-known)=
## Gas that we know

Does any of this matter when there *is* a leak? We put 24 ragged leaks of 639 kg/h into clean ground, as in [16.1](#ftm-implant), and run the filter again. It finds 32 candidates in them, since some leaks break into pieces. Now we know the true gas under every seed:

::::{figure}
:label: fig-ftm-seeds-known

:::{anywidget} figures/seeds.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "The gas that the test reads, over the gas that we put in, for eight choices of seeds and pool. All middles lie between 1.01 and 1.07. Eight of ten finds lie between about 0.7 and 1.4"
}
:::

One is right. The bar holds 8 of 10 finds.
::::

All the middles lie between 1.01 and 1.07. Five seeds or all pixels, a calm pool or any pool, 15 pixels around or 60: it hardly moves. (Many of these finds have fewer than 40 pixels. For them 40 seeds and all pixels are the same thing.) The single find is much less certain. 8 of 10 lie between 0.84 and 1.40 with the usual settings.

Two things surprised us here.

- **The calm rule isn't needed.** We thought that the pool must be calm, so that no weak gas gets in. Without any limit, the middle goes from 1.06 to 1.03. That's no worse.
- **Forgetting the other plumes costs little.** If we drop the calm rule and keep nothing out either, the middle is 1.02. We expected worse. Our guess is that few pool pixels have gas in them, with only 24 leaks in the scene. In an oil field with plumes side by side it can be worse. Keep in mind that it's one scene and one size of leak.

So where does the choice matter? In the **previous** figure. When there's gas, it's strong and the seeds can't miss it. When there's none, the choice of seeds decides how much false gas you read. A test that only looks at real plumes will never tell you that.

:::{note} Too little gas in the pool isn't the worst
The pool tells us what the ground looks like. If the pool is *other* ground, the ratio shows the difference between two soils, and that can be worse than a bit of gas. It's why the next step pairs the pixels one by one.
:::

(ftm-seeds-code)=
## The code

The block runs as it is. It chooses seeds in empty noise, and shows how much gas they seem to have.

:::{dropdown} Lucky pixels, and what growing does
```python
import numpy as np
from plumax.vetting import background_pool, select_seeds

rng = np.random.default_rng(0)
noise = 200.0                                           # ppm m, of one pixel
mask = np.zeros((60, 60), bool)
mask[26:34, 22:38] = True                               # a candidate's outline, 128 pixels


def reads(gas, k, grow):
    """The mean reading of the seeds, and their true gas, over 50 tries."""
    out = []
    for _ in range(50):
        first = gas + noise * rng.normal(size=mask.shape)
        seeds = np.asarray(select_seeds(first, mask, k=k, grow=grow))
        out.append((first[seeds].mean(), gas[seeds].mean()))
    return np.mean(out, 0)


empty, plume = np.zeros(mask.shape), np.where(mask, 500.0, 0.0)
for k in (5, 20, 80):
    for grow in (0, 1):
        a, _ = reads(empty, k, grow)
        b, true = reads(plume, k, grow)
        print(f"{k:3d} seeds, grown by {grow}: empty reads {a:4.0f}, "
              f"a plume of {true:.0f} reads {b:4.0f} ppm m")

reading = noise * rng.normal(size=mask.shape)
seeds = select_seeds(reading, mask, k=40)
pool = background_pool(reading, seeds, threshold=60.0, exclude=mask[None], box=20)
print("seeds", int(np.sum(seeds)), "pool", int(np.sum(pool)))
```
:::

(ftm-seeds-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| strong means gas | there's no gas, or very little | a few hundred ppm·m out of nothing | grow the seeds, and compare with empty outlines, [18.4](#ftm-null) |
| the ground next to it is the same | the plume lies on a pad, a road or a roof | the ratio shows gravel | pair pixels that look alike, [18.3](#ftm-ratio) |
| we know where the other gas is | a plume that nobody found, in the pool | gas amounts that are too small | keep all candidates out, also the doubtful ones |
| the box has enough calm pixels | water, clouds, or a plume that fills the box | no pool at all | a larger box |
| broken pixels are the top percent | there are more of them | seeds on single pixels far apart | look at the map |

If you remember one thing: **if you choose pixels because they're high, they'll be high.** Ask what the same choice gives where there's nothing.

Next, in [18.3](#ftm-ratio), we pair the seeds with the pool, divide, and look at the shape.

(ftm-seeds-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\hat{\Delta X}$ | the filter's map | $\mathbb{R}^{D_y \times D_x}$ | ppm·m |
| $\mathcal{I}$ | the seeds, a set of pixels | — | — |
| $\mathcal{O}$ | the pool, a set of pixels | — | — |
| $k$ | how many of the strongest pixels are seeds | $\mathbb{N}$ | — |
| $c$ | the limit for a calm pixel | $\mathbb{R}$ | ppm·m |

:::

:::{dropdown} Words

- **Seeds**: the strongest pixels of a candidate, and their neighbours inside it.
- **Background pool**: calm pixels around the candidate, without any other candidate.
- **Lucky pixel**: one that reads high because of its noise. Statisticians call what follows *regression to the mean*: on a second look it's ordinary.
:::

The rules are those of EMIT's plume vetting, in NumPy and JAX in `plumax.vetting`. The fits and the drawing code are in GeoBench, in [`reports/ftm-vetting/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-vetting). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. Plume B is by Carbon Mapper and comes with Planet's scene.
