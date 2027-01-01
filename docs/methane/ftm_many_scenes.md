---
title: "13.8 · One background from many scenes, streamed"
subtitle: "Follow the methane · find the gas"
short_title: "13.8 Many scenes"
description: "Learn the ground once from an archive, and use it on every new scene. Running sums take in 320 MB, 9 MB at a time. Then we ask whether a foreign background is any good: surprisingly yes, and you need it only when your own scene has few clean pixels."
label: "ftm-many-scenes"
date: "2027-01-01"
keywords: ["methane", "matched filter", "streaming", "Welford", "archive", "running covariance", "stripes", "Tanager-1", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

Some scenes are too small or too cloudy to teach a filter their ground. An archive could. We take twelve deserts from Nevada to Niger, 712,587 clean pixels, and learn one covariance from them in a stream: batches of 9 MB go into 26 kB of sums. It equals the covariance of everything at once to 15 digits. On a thirteenth desert, which it has never seen, its filter has 1.15 times the least noise. With fewer than about 200 clean pixels of your own, that's better than any covariance we could learn on the spot. Above it, your own ground wins. And the detector's stripes can't come from the archive at all: between October 2024 and February 2025 they turned upside down.

+++

(ftm-many-scenes-problem)=
## The problem

Everything so far learned the ground from the scene itself. That fails when the scene is a strip between clouds, or when a plume fills it. It also means learning the same desert again every day.

So learn it once, from everything the satellite has seen. Two things stand in the way. The archive doesn't fit in memory. And nobody knows if Nevada can stand in for Syria.

**Can we learn from a stream, and is the result any good on a new scene?**

It's a climatology. You have 30 years of sea surface temperature on disk and want the mean and the covariance without opening all the files together. And then you ask whether the climatology or last week is the better forecast.

### Running example: thirteen deserts

Twelve scenes of Tanager-1 from its open data: Nevada (three), Arizona, Mexico, Texas, Senegal, Sudan, Niger, South Africa, Yemen and Saudi Arabia, from September 2024 to September 2025. We read some rows of each, in the nearest 56 channels. For the ten scenes of 2025 those sit 0.22 nm away from the new scene's, a twentieth of a channel, and we left it at that. The thirteenth is our desert in Syria, which plays the new scene. In each, every detector column has its own mean taken away, so the archive teaches how the ground *varies*, and not where its middle is.

(ftm-many-scenes-idea)=
## The idea

**ELI5: the average height of a city.** You can't get everybody into one room. So keep two numbers: how many people you've met, and their average so far. When the next one comes, move the average a little towards them. You never have to remember anybody. And if a friend does the same on the other side of town, the two of you can put your numbers together at the end and get exactly what one person would have got.

:::{prf:algorithm} A background from a stream
:label: ftm-many-scenes-alg

**Input:** batches of clean pixels, one after the other.

1. Keep a count, a mean and a matrix of squares. Update them with each batch ([Step 1](#ftm-many-scenes-step-1)).
2. Keep these sums for each scene, and add them up as you like ([Step 1](#ftm-many-scenes-step-1)).
3. Test the filter on a scene that isn't in the archive ([Step 2](#ftm-many-scenes-step-2)).
4. Mix in what the new scene knows about itself ([Step 3](#ftm-many-scenes-step-3)).
5. Take the stripes from the new scene only ([Step 4](#ftm-many-scenes-step-4)).
:::

(ftm-many-scenes-stream)=
## Learn from a stream

(ftm-many-scenes-step-1)=
### Step 1: Running sums

The textbook way is $\overline{\mathbf{x}\mathbf{x}^\top} - \bar{\mathbf{x}}\bar{\mathbf{x}}^\top$: a large number minus a large number, and the digits you need are in the small difference. Welford found a better way in 1962 [@welford1962]. Keep the squares *around the current mean*:

:::{important} Put two parts together

$$
\begin{aligned}
\boldsymbol\delta &= \bar{\mathbf{x}}_B - \bar{\mathbf{x}}_A
\\
\bar{\mathbf{x}} &= \bar{\mathbf{x}}_A + \frac{N_B}{N_A + N_B} \, \boldsymbol\delta
\\
\mathbf{S} &= \mathbf{S}_A + \mathbf{S}_B + \frac{N_A N_B}{N_A + N_B} \, \boldsymbol\delta \boldsymbol\delta^\top
\end{aligned}
$$ (ftm-many-scenes-eq-merge)

$\bar{\mathbf{x}}_A$ is the mean of the $N_A$ pixels of part $A$, and $\mathbf{S}_A$ the sum of $(\mathbf{x} - \bar{\mathbf{x}}_A)(\mathbf{x} - \bar{\mathbf{x}}_A)^\top$ over them. The covariance is $\mathbf{S} / (N_A + N_B)$.
:::

The last term is the spread *between* the parts. If $B$ is a single new pixel, this is Welford's update. If $B$ is a whole scene that another computer has read, it's the same formula.

| | Size |
|:--|--:|
| the twelve deserts at once | 319 MB |
| one batch | 9 MB |
| the sums that are kept | 0.026 MB |

There were 44 batches. (Our script opens one scene at a time, because it takes each column's mean away first. The sums see only a batch.) We compared the stream with the covariance of everything at once, on three of the scenes: no entry differs by more than two parts in 10¹⁵. So streaming isn't an approximation. Keep the sums of each scene, too. Then you can leave one out, or build an archive of summer only, without reading a pixel again.

(ftm-many-scenes-good)=
## Is a foreign ground any good?

(ftm-many-scenes-step-2)=
### Step 2: A filter that has never seen the place

Learn the covariance from the archive, and filter the new desert with it. The measure is the noise over the least there is, as in [12.3](#ftm-covariance). The least is what the new scene's own covariance gives, 199 ppm·m.

::::{figure}
:label: fig-ftm-many-scenes-grow

:::{anywidget} figures/many_scenes.mjs
:css: figures/start.css

{
  "figure": "grow",
  "alt": "The noise on the new scene against the number of scenes in the archive. With one scene it is 1.22 times the best, and 8 of 10 choices lie between 1.11 and 1.54. From two scenes on it stays near 1.15. The second view lists the scenes one by one, with the noise that each promises, from 0.69 to 2.24 times the best"
}
:::

Then look at the scenes one by one. South Africa is a better stand-in for Syria than most.
::::

**It's good.** One foreign desert gives 1.22 times the least noise in the middle case, twelve give 1.15. A filter from Nevada works in Syria, because most of what it has to know is the same: how brightness moves all channels together, and how the *instrument* behaves.

More scenes don't make it much better. They make it **safer**. With one scene you may get Senegal and 1.59. With twelve that can't happen.

**But don't believe its promise.** The purple dots are the noise that each archive *says* it has, from 0.69 to 2.24 times the best. Noise depends on the light, and the light on the Sun and the ground. So measure the noise on the new scene. A few hundred pixels are plenty for one number.

(ftm-many-scenes-step-3)=
### Step 3: How much do you know yourself?

Now let the new scene have $N$ clean pixels. You can use them alone, or repaired as in [12.3](#ftm-covariance), or mix them with the archive:

$$
\boldsymbol{\Sigma} = \frac{N \, \hat{\boldsymbol{\Sigma}}_\text{own} + N_0 \, \boldsymbol{\Sigma}_\text{archive}}{N + N_0}
$$ (ftm-many-scenes-eq-mix)

$N_0$ says how many pixels the archive's word is worth. We take 300.

::::{figure}
:label: fig-ftm-many-scenes-own

:::{anywidget} figures/many_scenes.mjs
:css: figures/start.css

{
  "figure": "own",
  "alt": "The noise against the number of clean pixels of the new scene. Own pixels alone need more than 56, and fall from 1.7 times the best at 80 to 1.04 at 1,000. Repaired with the instrument's noise they have 2.2 at 10 and 1.13 at 200. With the archive it is 1.15 from the start and falls slowly"
}
:::

Find the place where the lines cross.
::::

| Clean pixels of your own | Alone | Repaired | With the archive |
|--:|--:|--:|--:|
| 10 | — | 2.21 | **1.15** |
| 30 | — | 1.50 | **1.15** |
| 80 | 1.71 | 1.23 | **1.15** |
| 120 | 1.34 | 1.17 | **1.14** |
| 320 | 1.12 | **1.09** | 1.13 |
| 1,000 | **1.04** | 1.06 | 1.10 |

A caution before you use the table. In each row the detector's zeros are known from the whole scene, so this is a test of the **covariance** only. With 10 clean pixels in all you couldn't have 607 zeros.

With 10 clean pixels the archive halves the noise. Near 200 it's a tie with the repair from 12.3, and after that your own ground knows better. A whole scene has a hundred thousand pixels. So the archive isn't for ordinary scenes. It's for a single detector column, for one rare kind of ground, or for a small piece of a scene whose zeros you have from the rest.

(ftm-many-scenes-step-4)=
### Step 4: What you can't take from an archive

Stripes belong to the detector, and it's the same detector every day. So the archive should know them best of all. We took the zero of each of the 607 columns in each scene, removed the slow changes that are ground, and compared.

::::{figure}
:label: fig-ftm-many-scenes-stripes

:::{anywidget} figures/many_scenes.mjs
:css: figures/start.css

{
  "figure": "stripes",
  "alt": "A table of colours with the correlation of the stripes between thirteen scenes in the order of their days. The three scenes of September and October 2024 agree with each other, and so do the ten from February to September 2025, up to 0.93. Between the two groups most are blue, which means upside down, down to -0.78 for the Syrian scene"
}
:::

Pick two scenes. Below are their stripes in the first 120 columns.
::::

There are two blocks. The scenes of 2025 share their stripes, with correlations of up to 0.93. The three from September and October 2024 share theirs. And *between* the blocks nearly all are reversed, some weakly and some strongly: the Syrian scene of October 2024 has −0.19 to −0.78 with those of 2025. Where one reads too much, the other reads too little.

Something changed between October 2024 and February 2025. The files show one change: in all ten scenes of 2025 the centre of our first channel lies 0.22 nm lower than in the three of 2024. So the instrument was calibrated anew. Whether that turned the stripes, and overdid it, is our guess.

So an archive of 2025 would make the stripes of our scene *stronger*, if you used its zeros. **Take the covariance from the archive and the zeros from the scene.** It's the sentence of [12.3](#ftm-covariance) again: a mean needs few pixels, a covariance many. If you need the zeros from elsewhere, take them from the same weeks, and expect half a repair: the three scenes of 2024 agree with each other at 0.45 to 0.81 only.

(ftm-many-scenes-code)=
## The code

The block runs as it is. Four "scenes" arrive in five batches each.

:::{dropdown} A covariance from a stream
```python
import numpy as np
from radtrax.retrieval.matched_filter import WelfordAccumulator, streaming_background

rng = np.random.default_rng(0)
B = 20
root = rng.normal(size=(B, B)) * 0.01


def scene(k):
    """Three hundred batches would work the same: only one is in memory at a time."""
    draw = np.random.default_rng(k)
    for _ in range(5):
        yield draw.normal(size=(4000, B)) @ root + draw.normal(size=(4000, B)) * 0.004


# one pass over four scenes
mean, covariance = streaming_background((b for k in range(4) for b in scene(k)), n_bands=B)

# or a sum for each scene, and the sums together
total = WelfordAccumulator(n_bands=B)
for k in range(4):
    part = WelfordAccumulator(n_bands=B)
    for batch in scene(k):
        part.update(batch)
    total = total.merge(part)

everything = np.concatenate([b for k in range(4) for b in scene(k)])
at_once = np.cov(everything.T, bias=True)
print(f"{total.count} pixels, {everything.nbytes / 1e6:.0f} MB at once, {at_once.nbytes / 1e3:.0f} kB of sums")
print(f"stream against all at once: {np.abs(covariance.as_matrix() - at_once).max():.1e}")
print(f"merged against all at once: {np.abs(total.covariance(ddof=0) - at_once).max():.1e}")
```
:::

(ftm-many-scenes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the archive is like the new scene | a city, snow, water | far more than 1.15 | one archive for each kind of ground, as in [13.1](#ftm-clusters) |
| the channels stay in place | the instrument drifts, or another one flies | ghosts of water lines | bring the spectra to the same channels first |
| the archive is clean | it's an archive of oil fields | the filter learns to ignore leaks | mask the known plumes, or drop the pixels above a line |
| each scene counts by its pixels | one huge scene | the archive is that scene | add the sums with equal weights |

If you remember one thing: **borrow the covariance, measure the noise, and don't borrow the stripes.**

That ends the chapter. Next, chapter 14 ([14.1](#ftm-four-backgrounds)) leaves the statistics of the ground behind, and asks what this very ground would look like without the plume.

(ftm-many-scenes-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}$ | the logarithm of a pixel's light, less its column's mean | $\mathbb{R}^{D_b}$ | — |
| $D_b$ | how many channels | 56 | — |
| $N_A$, $\bar{\mathbf{x}}_A$, $\mathbf{S}_A$ | count, mean and squares of part $A$ | $\mathbb{N}$, $\mathbb{R}^{D_b}$, $\mathbb{R}^{D_b \times D_b}$ | — |
| $\boldsymbol\delta$ | the step between two means | $\mathbb{R}^{D_b}$ | — |
| $N$, $N_0$ | the new scene's pixels, and what the archive counts for | $\mathbb{N}$, $\mathbb{R}_{>0}$ | — |

:::

:::{dropdown} Words

- **Stream**: data that comes in pieces, of which you keep none.
- **Batch**: one piece.
- **Archive**: here, twelve scenes of other deserts.
- **Stripe**: a false signal that stays in one detector column.
:::

`WelfordAccumulator` and `streaming_background` are in radtrax. The fits and the drawing code are in GeoBench, in [`reports/ftm-advanced-filters/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-advanced-filters). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them.
