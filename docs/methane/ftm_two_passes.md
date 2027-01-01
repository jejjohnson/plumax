---
title: "13.4 · The plume in its own background: two passes"
subtitle: "Follow the methane · find the gas"
short_title: "13.4 Two passes"
description: "The filter learns what's normal from pixels that hold gas, so it takes part of the plume for normal. A second pass leaves the plume out. We measure how much comes back, which way of cleaning is better, and when to stop, and find the plume that a detector's zeros swallow whole."
label: "ftm-two-passes"
date: "2027-01-01"
keywords: ["methane", "matched filter", "contamination", "self-nulling", "iteration", "masking", "push broom", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

Nobody tells the filter where the plume is, so the plume helps to define what's normal, and is then partly subtracted from itself. We hide plumes in small pieces of a real desert and read them. A leak of 10 t/h loses a third of its gas if it drifts across the detector's columns, and 84 % if it drifts along one. So go twice: mark what looks like gas, learn the ground again without it, read again. Across the columns one more pass brings 94 %. Along them it takes three. For strong plumes along a column, leaving the plume's pixels out works better than taking the found gas away. And stop early: with one average for the scene, a faint plume reads 113 % in the third pass and 140 % in the sixth.

+++

(ftm-two-passes-problem)=
## The problem

Every page so far learned the ground from "clean" pixels. We could do that, because Carbon Mapper had published where the plumes are. On a new scene you don't know. You learn from *all* pixels, and the plume is among them.

**How much of a plume disappears that way, and how do you get it back?**

You know the trap from climatologies. Compute the mean sea surface temperature of 1990 to 2000, and the El Niño of 1997 is in it. Your anomaly for 1997 comes out too small, because it was measured against itself.

### Running example: a leak at a compressor station

The plume fills more of a small scene than of a large one. So we cut pieces of 120 by 100 pixels, 4.7 by 3.9 km, out of clean parts of the desert near Deir ez-Zor. That's the size that you'd cut around a single compressor station. Into each we put a leak of 300 to 10,000 kg/h, as a smooth plume in a wind of 3 m/s. We do it at 24 places, and with the wind in two directions: **across** the detector's columns, and **along** one. At the end come the twelve real plumes.

(ftm-two-passes-idea)=
## The idea

**ELI5: weighing yourself with your coat on.** Every morning you weigh yourself with your coat on, and call that normal. Then you take the coat off and say: I've lost two kilos. To know what the coat weighs, you first have to notice that it's there. Notice, take it off, weigh again. It takes two goes, because the first one tells you what to take off.

:::{prf:algorithm} Two passes, or a few
:label: ftm-two-passes-alg

**Input:** ln(light) of a scene, and methane's fingerprint.

1. Learn the ground from all pixels, and read the gas ([Step 1](#ftm-two-passes-step-1)).
2. Mark what looks like gas, and a margin around it ([Step 2](#ftm-two-passes-step-2)).
3. Learn the ground again from the rest, and read **all** pixels again.
4. Go once or twice more if the mark still grows along a plume, and then stop ([Step 3](#ftm-two-passes-step-3), [Step 4](#ftm-two-passes-step-4)).
:::

(ftm-two-passes-loss)=
## What goes missing

(ftm-two-passes-step-1)=
### Step 1: Where does the gas go?

Let $f$ be the share of pixels that hold gas, and $\bar\alpha$ the average gas in them. Two things are learned wrong, the mean and the covariance.

**The mean.** It contains $f \bar\alpha$ of gas, and the filter subtracts it from everybody. So the plume reads $(1 - f)\bar\alpha$. That's the $n/N$ of [13.2](#ftm-how-many-clusters).

With a zero for each detector column it's the share **of the column** that counts. Most of a plume along a column sits in a few columns and fills them from end to end. Then the zero *is* the plume, and the subtraction leaves next to nothing.

**The covariance.** Here's a surprise. Suppose that the gas varies with a variance $v$ and that it has nothing to do with the ground:

:::{important} A covariance with gas in it

$$
\begin{aligned}
\boldsymbol{\Sigma}_\text{seen} &= \boldsymbol{\Sigma} + v \, \mathbf{t}\mathbf{t}^\top
\\
\boldsymbol{\Sigma}_\text{seen}^{-1} \mathbf{t} &= \frac{\boldsymbol{\Sigma}^{-1} \mathbf{t}}{1 + v / \sigma^2}
\end{aligned}
$$ (ftm-two-passes-eq-cov)

$\sigma$ is the noise of the filter that learned from clean ground. This is the formula of Sherman and Morrison, which inverts a matrix plus one more pattern.
:::

The vector of weights, $\mathbf{w} = \boldsymbol{\Sigma}^{-1}\mathbf{t}$, only gets shorter, it doesn't turn. And since we divide by $\mathbf{w}^\top \mathbf{t}$ anyway, **the reading doesn't change at all**. What does change is the noise that the filter promises: $\sqrt{\sigma^2 + v}$ in place of $\sigma$. So the map looks less sure than it is, and a threshold in noises misses plumes. Theiler and Foy worked this out in 2006 [@theiler2006].

**Does it hold?** Nearly. Take 10 t/h along a column, with one average for the scene. The law for the mean says that 79 % of the gas should be left.

| The plume | Gas that's read in the first pass |
|:--|--:|
| its pixels scattered at random, and each keeps exactly to $\mathbf{t}$ | 79 % |
| in one piece, and each pixel keeps to $\mathbf{t}$ | 66 % |
| in one piece, with the real, saturating light | 60 % |

Scattered at random, the law is right, and the covariance costs nothing. In one piece the plume is smooth, and so is the ground. A smooth thing always looks a little like some other smooth thing, by pure chance. The filter finds that likeness and uses it to cancel gas. The rest is saturation: strong gas bends away from $\mathbf{t}$, and the filter cancels the bend. Radio engineers call all this *self-nulling*.

(ftm-two-passes-step-2)=
### Step 2: Mark it and learn again

There are two ways to clean.

- **Leave out:** mark the pixels that look like gas, and learn from the others.
- **Take away:** keep all pixels, but subtract the gas that you found, $\mathbf{x}_i - \hat\alpha_i \mathbf{t}$.

Our mark is generous. We blur the map a little, mark what's above **one** noise, and add a margin of two pixels. That marks a quarter to a third of a piece, and for a faint leak most of it is clean ground. In the first rounds that's a good trade: a few clean pixels less cost little, and gas that stays in costs a lot. [Step 4](#ftm-two-passes-step-4) shows where the trade turns bad.

::::{figure}
:label: fig-ftm-two-passes-rounds

:::{anywidget} figures/two_passes.mjs
:css: figures/start.css

{
  "figure": "rounds",
  "alt": "A map of a made plume of 3,000 kilograms an hour along a detector column. In the first pass there is an orange wedge near the source, blue on both sides of it and a blue line down the column. After three more rounds the whole plume is orange, and looks like the gas that was put in"
}
:::

Go through the rounds. Then turn the wind, and do it again.
::::

Look at the first pass along a column. There's *blue* around the source and down the line. That's the zero, which has gas in it: where the plume is thin, the filter takes away more than is there. **A blue shadow along the flight is the fingerprint of a plume in its own zero.** If you see one in a published map, be careful with its kilograms.

(ftm-two-passes-back)=
## Getting it back

(ftm-two-passes-step-3)=
### Step 3: How many passes?

::::{figure}
:label: fig-ftm-two-passes-share

:::{anywidget} figures/two_passes.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "The share of the gas that is read, by round, for a leak of 10,000 kilograms an hour along a column. With a zero per column and the plume left out it goes 16, 39, 81, 96 percent and stays. With the gas taken away it is still at 68 after five rounds. With one average for the scene it starts at 60 and is at 94 after one"
}
:::

Change the wind and the size of the leak.
::::

The share of the gas that's read, with a zero for each column and the plume left out. It's the middle one of 24 places:

| Leak, kg/h | Wind | First pass | 1 more | 2 more | 3 more | 5 more | If you knew the plume |
|--:|:--|--:|--:|--:|--:|--:|--:|
| 300 | across | 80 % | 84 % | 89 % | 95 % | 102 % | 91 % |
| 1,000 | across | 81 % | 93 % | 98 % | 100 % | 105 % | 96 % |
| 10,000 | across | 68 % | 94 % | 96 % | 96 % | 97 % | 96 % |
| 300 | **along** | 15 % | 31 % | 38 % | 45 % | 49 % | 85 % |
| 1,000 | **along** | 20 % | 35 % | 42 % | 46 % | 53 % | 96 % |
| 10,000 | **along** | 16 % | 39 % | 81 % | 96 % | 97 % | 96 % |

The last column is a filter that learned from exactly the pixels without gas. At 10 t/h it isn't at 100 % because so much gas has begun to saturate ([12.2](#ftm-target)). At 300 kg/h it's the ground: a faint plume covers few pixels, and what they read by chance moves the sum. There 8 of 10 places lie between 68 and 115 % across, and between 39 and 126 % along.

**Across the columns, two passes do it.** That's why people say "two passes".

**Along a column, it depends on the leak.** A strong plume comes back step by step. First its core is marked, then the zeros improve, then its edge shows up and is marked, too. A weak plume never gets there. At 1,000 kg/h a third to a half is all you get. What the mark misses stays in the zero.

If a plume runs along the flight, don't iterate and hope. Drop the zeros for a moment: with *one* average for the scene, the 1,000 kg/h read 77 % in the first pass and 100 % in the second. The stripes come back, but a plume that you can see beats a clean map without it.

**Leave strong plumes out, don't take them away.** At 10 t/h along a column, five more rounds of taking away reach 68 %, and leaving out is at 96 % after three. Taking away only ever removes what was *found*, so if you've found 16 %, the other 84 % stay in. At 3 t/h it's the same, 72 % against 102 %. For the two smaller leaks along a column, whose mark stays small, taking away gets a little further (66 % against 53 % at 1,000 kg/h), and neither is good. Across the columns the two end level.

(ftm-two-passes-step-4)=
### Step 4: Know when to stop

Look at the 300 kg/h in the figure, across the columns, with one average. 87 %, 101 %, 113 %, 119 %, 128 %, **140 %**. There isn't more and more gas.

Each round leaves out whatever reads high. Some of it isn't gas, only noise that went up. Without those pixels the ground's mean sinks a little. So everything reads a little higher, and more pixels pass the line. The loop feeds itself. It's the same trap as throwing out "outliers" from a fit until the fit is perfect.

So: **two passes for a start, a third and a fourth only for a strong plume whose mark still grows, and never until it "converges".** And watch the middle pixel of the *whole* map. Most pixels are clean, so it should stay near zero. If it climbs from round to round, you've gone too far. (Don't watch the unmarked pixels. Their average is zero by construction.)

(ftm-two-passes-real)=
### Step 5: The twelve real plumes

In a whole scene a plume is a small part, 320 pixels in a column and not 120. Does any of this matter there? We read the desert once with everything in it, and once with Carbon Mapper's published plumes left out, which is a better mark than ours would be. Both have zeros per column.

::::{figure}
:label: fig-ftm-two-passes-real

:::{anywidget} figures/two_passes.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "The mean gas in each of the twelve published plumes, in the first pass and in the second. Every one reads more in the second. Plume H goes from 1,070 to 1,260 ppm m and plume D from 2,660 to 2,890"
}
:::

Point at a plume.
::::

All twelve read too little in the first pass, by 8 to 16 %. That goes straight into the kilograms per hour. It's a **bias**, not noise: averaging over many plumes won't remove it, and a list of leaks made in one pass is too low from top to bottom.

(ftm-two-passes-code)=
## The code

The block runs as it is, with a plume along the flight on a ground with stripes. Watch the share climb.

:::{dropdown} Five passes over a plume along the flight
```python
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

rng = np.random.default_rng(0)
B, H, W = 20, 120, 60
t = -2e-5 * np.abs(np.sin(np.linspace(0, 9, B)))               # (B,), per ppm m

# a plume that follows the flight, in the middle of the picture
down, across = np.arange(H)[:, None], np.arange(W) - W // 2
width = 1 + 0.06 * down
gas = np.where(down >= 5, 6000 / width * np.exp(-0.5 * (across / width) ** 2), 0)  # ppm m
cube = rng.normal(size=(H, W, 1)) * 0.1 + rng.normal(size=(1, W, B)) * 0.006
cube = cube + rng.normal(size=(H, W, B)) * 0.004 + gas[..., None] * t


def read(x, learn):
    """A zero for each column and one covariance, from the pixels in `learn`."""
    level = np.nanmean(np.where(learn[..., None], x, np.nan), axis=0)
    y = x - level
    w = np.linalg.solve(np.cov(y[learn].T), t)
    return y @ w / (w @ t), (w @ t) ** -0.5


learn = np.ones((H, W), bool)
for k in range(5):
    readings, noise = read(cube, learn)
    share = readings[gas > 100].sum() / gas[gas > 100].sum()
    print(f"pass {k + 1}: {learn.mean():4.0%} of the pixels are ground, {share:4.0%} of the gas is read")
    rich = binary_dilation(gaussian_filter(readings, 1) > noise, iterations=2)
    learn = ~rich | rich.all(0)                                # a column needs some ground
```
:::

(ftm-two-passes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| some of each column is clean | short pieces, long plumes | the zero can't be learned | zeros from another scene of the same week, [13.8](#ftm-many-scenes) |
| what reads high is gas | roofs, lakes, plain noise | good ground is left out, and everything reads higher | fine for a round or two, then stop |
| the plume shows in the first pass | faint leaks along a column | it never gets marked | one average for the scene |
| the gas follows the fingerprint | very strong plumes | a few percent missing even at the end | the curve of [12.2](#ftm-target) |

If you remember one thing: **the plume is in your background until you take it out. Go twice, and not ten times.**

Next, in [13.5](#ftm-sparse), we tell the filter that gas is rare and never negative.

(ftm-two-passes-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}_i$ | the logarithm of pixel $i$'s light | $\mathbb{R}^{D_b}$ | — |
| $\mathbf{t}$ | methane's fingerprint | $\mathbb{R}^{D_b}$ | (ppm·m)⁻¹ |
| $\mathbf{w}$ | the filter's weights, $\boldsymbol{\Sigma}^{-1}\mathbf{t}$, before they're divided by $\mathbf{w}^\top\mathbf{t}$ | $\mathbb{R}^{D_b}$ | (ppm·m)⁻¹ |
| $f$, $\bar\alpha$ | the share of pixels with gas, and the average gas in them | $[0, 1]$, $\mathbb{R}$ | —, ppm·m |
| $v$ | the variance of the gas over the scene | $\mathbb{R}_{\geq 0}$ | (ppm·m)² |
| $\boldsymbol{\Sigma}$, $\boldsymbol{\Sigma}_\text{seen}$ | the covariance of the ground, and of the ground with gas | $\mathbb{R}^{D_b \times D_b}$ | — |
| $\sigma$ | the filter's noise on clean ground | $\mathbb{R}_{>0}$ | ppm·m |

:::

:::{dropdown} Words

- **Contamination**: gas in the pixels that teach the filter what ground is.
- **Self-nulling**: a filter that cancels the very signal it looks for.
- **Pass**, or round: learn the ground, then read all pixels.
- **Mark**, or mask: the pixels that are left out when the ground is learned.
:::

radtrax has no filter with several passes yet, so ours is in the report and in the block above. The fits and the drawing code are in GeoBench, in [`reports/ftm-advanced-filters/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-advanced-filters). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The twelve plumes come with the scene, from Carbon Mapper.
