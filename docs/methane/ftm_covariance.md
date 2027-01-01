---
title: "12.3 · The covariance: shrinkage and low rank"
subtitle: "Follow the methane · find the gas"
short_title: "12.3 The covariance"
description: "The matched filter has to learn the ground from the scene, and that's 1,596 numbers. With too few pixels it learns noise. We watch it break on a real desert, and repair it in three ways. The textbook repair makes it worse there, and we find out why: it's looking after the wrong end of the matrix."
label: "ftm-covariance"
date: "2026-12-31"
keywords: ["methane", "matched filter", "covariance", "shrinkage", "Ledoit-Wolf", "low rank", "sample size", "eigenvalues", "Tanager-1", "gaussx", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A filter with 56 channels needs a covariance with 1,596 different numbers in it. From all 183,140 clean pixels that's no problem. From 80 pixels the filter is 1.8 times noisier than it could be, and it *believes* it's twice as good as the best one. A rule from radar of 1974 predicts that loss. There are three repairs. Shrinkage with the textbook formula makes it worse on our desert, 2.3 times. Keeping ten patterns and adding the instrument's noise gets it down to 1.12. Simply adding the instrument's noise gets 1.19, and it needs no other choice. The reason is in the small eigenvalues: that's where the filter listens.

+++

(ftm-covariance-problem)=
## The problem

The filter of [12.1](#ftm-matched-filter) divides by the covariance $\boldsymbol{\Sigma}$. We got it from the 183,140 clean pixels of the scene and never worried.

Often you can't do that. You want one background for each detector column, because each has its own quirks, and then you have 320 pixels. Or one for each kind of ground, and the lake has 90. A covariance of $D_b = 56$ channels has $56 \cdot 57 / 2 = 1{,}596$ different numbers.

**How many pixels do you need, and what do you do when you have fewer?**

You've met this in data assimilation. An ensemble of 50 members gives a covariance for a million grid points, and it's full of correlations that aren't there. People inflate and localise. Here we shrink and cut.

### Running example: a desert scene

The same as before: the oil field near Deir ez-Zor, seen by Tanager-1. We filter $\ln\mathbf{y}$, as [12.2](#ftm-target) recommends. We take the covariance of all clean pixels as the truth, and call its noise, 281 ppm·m, the best that there is. Then we play poor: draw $N$ pixels at random, make a filter from them, and ask how noisy it is over the *whole* desert.

(ftm-covariance-idea)=
## The idea

**ELI5: learning a café in five minutes.** You want to cancel the café's noise, so you listen for a while first. Listen for five hours, and you know every hum. Listen for five minutes, and you'll believe that the door *never* squeaks, because it didn't. So you put your full trust in the door's silence. Then it squeaks.

Few pixels make some directions look quieter than they are. The filter loves quiet directions, so it runs straight into them. The repair is always the same: **don't believe in silence that you've hardly tested.**

:::{prf:algorithm} A covariance from few pixels
:label: ftm-covariance-alg

**Input:** $N$ clean pixels, and the instrument's noise if you know it.

1. Look at the eigenvalues: how loud is each pattern ([Step 1](#ftm-covariance-step-1))?
2. Count the pixels per channel, and look up what it costs ([Step 2](#ftm-covariance-step-2)).
3. If the cost is too high, repair: shrink, or keep a few patterns, or add the instrument's noise ([Step 3](#ftm-covariance-step-3)).
4. Test the filter on pixels that it hasn't seen ([Step 4](#ftm-covariance-step-4)).
:::

(ftm-covariance-patterns)=
## Loud patterns and quiet ones

(ftm-covariance-step-1)=
### Step 1: Where does the filter listen?

Split $\boldsymbol{\Sigma}$ into patterns, as in a principal component analysis (EOFs, if you're an oceanographer). Pattern $i$ is a way for all channels to move together, and its eigenvalue $\lambda_i$ says how much they do. The filter's hearing is a sum over the patterns:

:::{important} Each pattern's part

$$
\begin{aligned}
\frac{1}{\sigma_\alpha^2}
&= \mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}
= \sum_{i=1}^{D_b} \frac{(\mathbf{v}_i^\top \mathbf{t})^2}{\lambda_i}
\end{aligned}
$$ (ftm-covariance-eq-parts)

$\mathbf{v}_i$ is the pattern, and $\mathbf{v}_i^\top \mathbf{t}$ is how much of methane's fingerprint is in it. A pattern helps if it has some fingerprint and *little* variance.
:::

::::{figure}
:label: fig-ftm-covariance-values

:::{anywidget} figures/covariance.mjs
:css: figures/start.css

{
  "figure": "values",
  "alt": "The variance of 56 patterns on a scale of powers of ten. The first is near 1, the second three hundred times smaller, and from about the tenth on they lie on a flat floor a little above the instrument's noise. The dots that help most to hear methane are on that floor. The largest is number 13"
}
:::

A large dot is a pattern that helps. Point at some.
::::

The first pattern is the brightness. It has 99.3 % of the variance and helps with 0.02 %. The first ten patterns together bring 16 % of the hearing. The other 84 % come from the flat floor, where there's almost nothing but the instrument: its noise, and the stripes of its detector. Pattern 13 alone brings 27 %.

So the filter lives at the *quiet* end. Keep that in mind. It decides which repairs work.

(ftm-covariance-step-2)=
### Step 2: What do few pixels cost?

Reed, Mallett and Brennan worked this out for radar in 1974 [@reed1974]. If the ground is a bell curve, you can compute the loss on the back of an envelope. In noise, and roughly, it's

:::{important} The price of learning

$$
\begin{aligned}
\frac{\sigma_\text{learned}}{\sigma_\alpha}
&\approx \sqrt{\frac{N + 1}{N + 2 - D_b}},
&& N \geq D_b
\end{aligned}
$$ (ftm-covariance-eq-rmb)

$\sigma_\text{learned}$ is the noise of a filter learned from $N$ pixels, over new ground.
:::

**Check the number.** For $N = 80$ it's $\sqrt{81/26} = 1.77$. For twice as many pixels as channels, $N = 112$, it's $\sqrt{113/58} = 1.40$, and that's the rule of thumb of the radar people: two pixels per channel cost half of the power. For $N < D_b$ there's no filter at all, because the matrix can't be inverted.

::::{figure}
:label: fig-ftm-covariance-few

:::{anywidget} figures/covariance.mjs
:css: figures/start.css

{
  "figure": "few",
  "alt": "The noise of the filter against the number of pixels it learned from, from 30 to 20000. The plain covariance starts at 3.3 times the best with 60 pixels, falls to 1.35 with 120 and follows the dashed line of theory. Shrinkage with Ledoit and Wolf's pull stays near 2 or above until 320 pixels. Low rank and added noise start near 1.3 with only 30 pixels"
}
:::

Each band holds 8 of 10 tries. Then try the desert that's made of bell curves.
::::

The grey line is the plain covariance on the real desert, and it follows the dashed rule closely. That's not obvious, because the real desert isn't a bell curve.

**It also lies.** Ask the filter for its own noise with $\sigma_\alpha = (\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t})^{-1/2}$, and put the *learned* covariance in. With 80 pixels it says 0.50 times the best noise. The truth is 1.81. That's a factor of 3.6, and it's the silence that wasn't tested. Any threshold that you set with it is wrong by that much.

(ftm-covariance-repair)=
## The repairs

(ftm-covariance-step-3)=
### Step 3: Three ways to doubt the silence

All three lift the small eigenvalues. They differ in how much.

:::{important} Three repairs

$$
\begin{aligned}
\text{shrink:} && \boldsymbol{\Sigma}_\gamma &= (1 - \gamma) \, \hat{\boldsymbol{\Sigma}} + \gamma \, \bar\lambda \, \mathbf{I}
\\
\text{low rank:} && \boldsymbol{\Sigma}_r &= \mathbf{V}_r \mathbf{D}_r \mathbf{V}_r^\top + \lambda_0 \, \mathbf{I}
\\
\text{add noise:} && \boldsymbol{\Sigma}_+ &= \hat{\boldsymbol{\Sigma}} + \lambda_0 \, \mathbf{I}
\end{aligned}
$$ (ftm-covariance-eq-repairs)

$\hat{\boldsymbol{\Sigma}}$ is the plain covariance of the $N$ pixels. $\bar\lambda = \text{tr}\,\hat{\boldsymbol{\Sigma}} / D_b$ is its average variance, and $\gamma$ the pull towards it. $\mathbf{V}_r$ and $\mathbf{D}_r$ are the $r$ loudest patterns. $\lambda_0$ is a floor: the variance of the instrument's noise.
:::

**Shrinkage** is the famous one. Ledoit and Wolf found a formula that computes the best $\gamma$ from the data [@ledoit2004], so there's nothing to choose. On our desert it's a disaster. With 120 pixels it has 2.23 times the best noise. Doing *nothing* has 1.35.

::::{figure}
:label: fig-ftm-covariance-pull

:::{anywidget} figures/covariance.mjs
:css: figures/start.css

{
  "figure": "pull",
  "alt": "The noise of the filter against the pull, from a millionth to one. For 120 pixels the curve starts at 1.37, has its lowest point of 1.13 at a pull of 0.001, and climbs steeply after 0.01. Ledoit and Wolf's formula picks 0.043, on the steep part, and gets 2.2"
}
:::

Change the number of pixels. The orange dot is what the formula picks.
::::

A little pull helps: at $\gamma = 0.001$ it's 1.13. But the formula picks 0.043, forty times more. **Why?** Do the sum. The average variance $\bar\lambda$ is 0.0148, and nearly all of it is brightness. A pull of 0.043 adds $0.043 \times 0.0148 = 6 \times 10^{-4}$ to every pattern. The quiet patterns, where the filter lives, have 1.3 to 3 × 10⁻⁵. They've been buried under twenty to fifty times as much made-up noise, and the filter goes deaf.

The formula isn't wrong. It finds the matrix that's closest to the truth, and closeness is measured by the *large* entries. We care about the *inverse*, and that one is made of the small eigenvalues. The formula answers another question.

Now do the same sum for the best pull: $0.001 \times 0.0148 = 1.5 \times 10^{-5}$. The instrument's noise is $1.0 \times 10^{-5}$. So for 120 pixels the best pull adds about the noise that the instrument has anyway. With 1,000 pixels it wants half of that, and with 80 more than twice.

**So add the instrument's noise, and skip the formula.** It's a good guess, not a law. But no direction can be quieter than the instrument, whatever 120 pixels say. (We estimated that noise from the whole scene, so our two repairs have a small head start. If the instrument's makers tell you the noise, you have it before you see any pixel.)

| Learned from | Plain | Shrunk by formula | Low rank, $r = 10$ | Noise added |
|--:|--:|--:|--:|--:|
| 30 pixels | — | 2.78 | **1.34** | 1.39 |
| 80 | 1.81 | 2.32 | **1.12** | 1.19 |
| 120 | 1.35 | 2.23 | **1.12** | 1.14 |
| 320 | 1.10 | 2.03 | 1.07 | **1.06** |
| 1,000 | **1.03** | 1.41 | 1.06 | **1.03** |
| 20,000 | **1.00** | 1.01 | 1.05 | 1.01 |

**Low rank** throws away everything but the loudest patterns, and replaces the rest with a flat floor. It's the best with very few pixels, because 10 patterns are easier to learn than 56. But it never gets to 1.00, however many pixels you have. It calls all the patterns that it dropped equally quiet, and they aren't. Keeping pattern 13 as well doesn't help: from 1,000 pixels it's 1.06 with ten patterns and 1.11 with fourteen. The ones that are kept are right, the floor below the others is too low, and the filter trusts those too much.

How many patterns? With 120 pixels the noise is 1.38 with four patterns, 1.15 with six, 1.08 with eight, 1.12 with fourteen, and 1.21 with forty. So 8 to 14 is a good place. Look at the eigenvalues in Step 1: that's where they reach the floor.

Low rank is also quick to solve with. $\boldsymbol{\Sigma}_r$ is a diagonal plus a thin matrix, so the Woodbury identity solves a system of $r = 10$ in place of $D_b = 56$. For 56 channels you won't notice. For 400 you will.

(ftm-covariance-step-4)=
### Step 4: Does it know how noisy it is?

A filter has to tell you its noise, too, or you can't set a threshold. This is what each one *believes*, over the best noise, after 120 pixels:

| | It has | It believes |
|:--|--:|--:|
| plain | 1.35 | 0.69 |
| shrunk by formula | 2.23 | 3.40 |
| low rank, floor from the instrument | 1.12 | 0.65 |
| low rank, floor from what's left over | 1.11 | 0.85 |
| **noise added** | **1.14** | **0.98** |

Low rank with the instrument's floor is far too sure of itself. The patterns that it threw away are twice as loud as the instrument's noise. The stripes are in there: take the average of each detector column away first, and the same patterns are as quiet as the instrument, 0.93 times its noise variance. If you take the average of the leftover eigenvalues as the floor, it's better.

None of them is right by itself. So don't ask the filter. **Run it over clean pixels that it hasn't learned from, and measure.** It costs nothing. [12.4](#ftm-smallest-plume) measures, too. There the filter has learned from all 183,140 pixels, so it makes no difference that it has seen them.

::::{figure}
:label: fig-ftm-covariance-maps

:::{anywidget} figures/covariance.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "The map of the plumes H to K from filters that learned the desert from the same 120 pixels. The plain one is grainy and has a broad tint. The shrunk one shows roads, fields and dark patches of ground next to the plumes. Low rank and added noise look nearly like the map from all pixels"
}
:::

One draw of 120 pixels, repaired in each way. Look for the ground in the shrunk one.
::::

(ftm-covariance-columns)=
## One filter for each detector column?

Tanager-1 has a detector element for each of the 607 columns of our scene, and each is a little different. So people like to learn a background per column. That's 320 pixels each, less than six per channel.

We tried it, with low rank, learning on one half of the rows and testing on the other. A filter of its own for each column has a noise of 234 ppm·m. That's much better than 281. But then we took *one* filter for all columns, and only let each column have its own **average**. It has 219.

So the 607 averages bring the whole gain, and the 607 covariances cost more than they bring. An average needs few pixels, and a covariance needs many. **Try the cheap thing first.** On another day or another instrument the answer may differ, and [13.3](#ftm-local-windows) asks again over fields.

(ftm-covariance-code)=
## The code

The block runs as it is. It makes a ground of its own with 56 channels, loud patterns and a quiet floor, and repairs a covariance from 80 pixels. This ground is tamer than the desert, so the formula of Ledoit and Wolf hears well enough here. But look at what it believes.

:::{dropdown} Four covariances from 80 pixels
```python
import jax
import numpy as np
from radtrax.retrieval.matched_filter import (
    estimate_cov_empirical, estimate_cov_lowrank, estimate_cov_shrunk,
)

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
B, N = 56, 80

# the true ground: one loud pattern, six that fall off, and the instrument's floor
floor = 1e-5
patterns = np.linalg.qr(np.column_stack([np.ones(B), rng.normal(size=(B, 6))]))[0]
loud = np.array([0.8, 3e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5])
truth = patterns @ np.diag(loud) @ patterns.T + floor * np.eye(B)
t = -2e-5 * np.abs(np.sin(np.linspace(0, 9, B))) * np.linspace(0, 1, B)

best = (t @ np.linalg.solve(truth, t)) ** -0.5


def judge(sigma):
    """The noise it has and the noise it believes, over the best."""
    w = np.linalg.solve(sigma, t)
    return np.sqrt(w @ truth @ w) / (w @ t) / best, (w @ t) ** -0.5 / best


root = np.linalg.cholesky(truth)
runs = {}
for _ in range(20):
    x = (rng.normal(size=(N, B)) @ root.T)[None]               # (1, N, B)
    mean = x[0].mean(0)
    plain = np.asarray(estimate_cov_empirical(x, mean).as_matrix())
    for name, sigma in {
        "plain": plain,
        "Ledoit-Wolf": np.asarray(estimate_cov_shrunk(x, mean).as_matrix()),
        "low rank": np.asarray(estimate_cov_lowrank(x, mean, rank=7, tikhonov=floor).as_matrix()),
        "noise added": plain + floor * np.eye(B),
    }.items():
        runs.setdefault(name, []).append(judge(sigma))
for name, r in runs.items():
    has, says = np.median(r, axis=0)
    print(f"{name:12s} has {has:.2f}, believes {says:.2f}")
print(f"Reed, Mallett and Brennan expect {np.sqrt((N + 1) / (N + 2 - B)):.2f} for the plain one")
```
:::

(ftm-covariance-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| pixels are independent | neighbours look alike | fewer pixels count than you have | draw them from all over the scene |
| the pixels are clean | a plume is among them | the filter cancels part of the gas | mask it, or go twice, [13.4](#ftm-two-passes) |
| you know the instrument's noise | it isn't published | a floor that's too low or too high | estimate it from the scene, or use the leftover eigenvalues |
| the noise is the same in all channels | cold, dark channels at the edge | a floor that's wrong for some | a diagonal in place of $\lambda_0\mathbf{I}$ |
| one covariance fits all ground | mixed scenes | roofs and roads in the map | clusters, [13.1](#ftm-clusters) |

If you remember one thing: **the filter listens at the quiet end, so repair the quiet end.**

Next, in [12.4](#ftm-smallest-plume), we turn the score into a yes or a no.

(ftm-covariance-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | how many pixels the covariance is learned from | $\mathbb{N}$ | — |
| $D_b$ | how many channels | 56 | — |
| $\hat{\boldsymbol{\Sigma}}$ | the plain covariance of $N$ pixels of $\ln\mathbf{y}$ | $\mathbb{R}^{D_b \times D_b}$ | — |
| $\lambda_i$, $\mathbf{v}_i$ | the variance and the shape of pattern $i$ | $\mathbb{R}_{>0}$, $\mathbb{R}^{D_b}$ | — |
| $\gamma$ | the pull towards the simple shape | $[0, 1]$ | — |
| $\bar\lambda$ | the average variance of a channel | $\mathbb{R}_{>0}$ | — |
| $\lambda_0$ | the floor | $\mathbb{R}_{>0}$ | — |
| $r$ | how many patterns are kept | $\mathbb{N}$ | — |
| $\sigma_\alpha$ | the noise of the best filter | $\mathbb{R}_{>0}$ | ppm·m |
| $\sigma_\text{learned}$ | the noise of a filter from $N$ pixels | $\mathbb{R}_{>0}$ | ppm·m |

:::

:::{dropdown} Words

- **Shrinkage**: mix the covariance with a simple one that can't go wrong.
- **Low rank**: keep a few patterns and call the rest noise.
- **Eigenvalue**: the variance along one pattern.
- **Woodbury identity**: a short cut to solve with a diagonal plus a thin matrix.
- **Detector column**: the pixels that one element of the detector sees, one after the other, as the satellite flies.
:::

`estimate_cov_lowrank`, `estimate_cov_shrunk` and `estimate_cov_empirical` are in radtrax, and [four covariances side by side](https://jejjohnson.github.io/radtrax/mf-covariance-flavours/) runs them on a synthetic scene of two surfaces, with a fourth one for clusters. The fits and the drawing code are in GeoBench, in [`reports/ftm-matched-filter/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-matched-filter). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
