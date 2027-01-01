---
title: "13.1 · Clusters: a background for each kind of ground"
subtitle: "Follow the methane · find the gas"
short_title: "13.1 Clusters"
description: "A city isn't one ground. One matched filter for Buenos Aires promises the same noise everywhere, and on the darkest ground it's four times too sure. We sort the pixels into four kinds, give each its own filter, and find out which part of that does the work."
label: "ftm-clusters"
date: "2027-01-01"
keywords: ["methane", "matched filter", "clusters", "Gaussian mixture", "city", "false alarms", "Tanager-1", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

The filter of chapter 12 learns one background for the whole scene and promises one noise. Over Buenos Aires it promises 441 ppm·m in every pixel. On bright ground the truth is 294, and on the darkest 1,780. So its false finds crowd where it's dark, and the threshold has to go up for everybody. We sort the pixels into four kinds with a Gaussian mixture and give each kind a filter of its own. The leak that we find half of the time drops from 449 to 313 kg/h. Then we take the method apart. Nearly all of the gain comes from knowing each kind's *noise*, and little from its own weights.

+++

(ftm-clusters-problem)=
## The problem

The matched filter of [12.1](#ftm-matched-filter) assumes that the ground is **one** bell curve: one mean $\boldsymbol{\mu}$, one covariance $\boldsymbol{\Sigma}$. A desert comes close. A city has roofs, parks, asphalt and a river.

An oceanographer knows this. You wouldn't describe the Gulf Stream and the Sargasso Sea with one mean and one variance of sea level. You'd get a spread that's too large for the quiet water and too small for the jet.

**What goes wrong when one background has to fit a city, and does a background per surface repair it?**

### Running example: Buenos Aires

Tanager-1 saw the north of Buenos Aires on 13 March 2025: 320 by 400 pixels, each a little over 30 m wide. We use the 57 channels from 2,110 to 2,390 nm, and as in chapter 12 the logarithm of the light, with a zero for each detector column. The Norte III landfill leaks methane for real, so we leave a box around it out. That leaves 97,000 clean pixels, 104 km².

(ftm-clusters-idea)=
## The idea

**ELI5: the café with three rooms.** The kitchen is loud, the hall hums, and the terrace is quiet. Learn one noise for the whole café, and you learn a noise that exists nowhere. In the kitchen every clang sounds like somebody calling you. On the terrace you miss a whisper that you could have heard. So learn a noise for each room, and listen with the right one.

:::{prf:algorithm} A filter for each kind of ground
:label: ftm-clusters-alg

**Input:** ln(light) of a scene, methane's fingerprint $\mathbf{t}$, and the number of kinds $K$.

1. Sort the pixels into $K$ kinds by their colours ([Step 1](#ftm-clusters-step-1)).
2. Learn a mean and a covariance for each kind, and read each pixel with its own ([Step 2](#ftm-clusters-step-2)).
3. Divide each reading by the noise of its kind ([Step 3](#ftm-clusters-step-3)).
4. Put leaks into clean ground and count how many come back ([Step 4](#ftm-clusters-step-4)).
:::

(ftm-clusters-sort)=
## Sort, then filter

(ftm-clusters-step-1)=
### Step 1: Sort the pixels

A **Gaussian mixture** says that every pixel comes from one of $K$ bell curves, and that we don't know which:

:::{important} Many backgrounds

$$
\begin{aligned}
p(\mathbf{x}) &= \sum_{k=1}^{K} \pi_k \, \mathcal{N}(\mathbf{x};\, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)
\end{aligned}
$$ (ftm-clusters-eq-mixture)

$\mathbf{x} \in \mathbb{R}^{D_b}$ is the logarithm of a pixel's light, and $\pi_k$ is the share of the scene that's of kind $k$. The shares add up to 1. The fit goes back and forth: guess which pixel is which, learn the bell curves, guess again.
:::

We take $K = 4$ here, and ask how many it should be in [13.2](#ftm-how-many-clusters). Nobody tells the computer what a roof is. It sees only the 57 channels.

::::{figure}
:label: fig-ftm-clusters-kinds

:::{anywidget} figures/clusters.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "A map of the north of Buenos Aires in four colours. Streets and houses are mostly of the bright kind, green land in the south of the dark kind, a few large roofs and bare fields of the very bright kind, and thin lines and small patches of the darkest"
}
:::

Switch to the photo, and back. We name the kinds by their light.
::::

The kinds look like ground: built-up land, green land, large pale areas, and dark patches with a river and a motorway among them. The mixture never knew where a pixel lies. That neighbours end up together is a good sign.

(ftm-clusters-step-2)=
### Step 2: A filter for each kind

Take the filter of chapter 12 and hang an index on it:

:::{important} One filter per kind

$$
\begin{aligned}
\hat\alpha_i &= \frac{\mathbf{t}^\top \boldsymbol{\Sigma}_{k}^{-1} (\mathbf{x}_i - \boldsymbol{\mu}_{k})}{\mathbf{t}^\top \boldsymbol{\Sigma}_{k}^{-1} \mathbf{t}}
\\
\sigma_k &= (\mathbf{t}^\top \boldsymbol{\Sigma}_{k}^{-1} \mathbf{t})^{-1/2}
\end{aligned}
$$ (ftm-clusters-eq-filter)

$k$ is the kind of pixel $i$. $\hat\alpha_i$ is the gas that it reads, in ppm·m, and $\sigma_k$ is the noise that kind $k$ promises.
:::

People have done this for gas plumes since Funk and colleagues in 2001 [@funk2001].

::::{figure}
:label: fig-ftm-clusters-noises

:::{anywidget} figures/clusters.mjs
:css: figures/start.css

{
  "figure": "noises",
  "alt": "Bars of the noise on the four kinds of ground, with the filter of the whole city and with a filter of their own. Both are near 400 on very bright ground, near 280 on bright and near 480 on dark ground. On the darkest ground they are 1,780 and 1,540. A dashed line at 441 is what the one filter says"
}
:::

Point at a kind. The dashed line is what the one filter promises.
::::

| Kind | Pixels | One filter for the city | A filter of its own | The instrument alone |
|:--|--:|--:|--:|--:|
| very bright | 11,266 | 413 | 356 | 284 |
| bright | 65,653 | 294 | 265 | 248 |
| dark | 18,083 | 506 | 457 | 428 |
| darkest | 1,998 | 1,780 | 1,540 | 496 |

All numbers are the noise of one clean pixel in ppm·m. Read the third column first. **The one filter promises 441 and delivers anything from 294 to 1,780.** On dark ground less light comes back, so the instrument's noise is larger next to it, and no filter can repair that. On the darkest ground the instrument explains only a third of the noise. The rest is the ground itself. We think it's a mix of surfaces that one bell curve doesn't fit: water, asphalt, shadow. But a filter can *know* its noise, whatever the cause.

A filter of its own does help, by 10 to 14 %. That's less than you might have hoped, and on the darkest ground part of it is flattery: with only 1,998 pixels the filter has partly learned them by heart. Learn it on one half of the rows and test it on the other, and it has 1,840 there, against 1,940 for the one filter.

(ftm-clusters-step-3)=
### Step 3: Count in the right noise

A threshold needs a score in units of noise, $z_i = \hat\alpha_i / \sigma$. With one $\sigma$ for all, a dark pixel that reads 1,780 by pure chance gets $z = 4$. With its own $\sigma_k$ it gets about 1.

::::{figure}
:label: fig-ftm-clusters-maps

:::{anywidget} figures/clusters.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "A piece of the city in scores. With one filter a motorway or river runs through it as a blue line, with orange and blue blocks beside it. With a filter for each kind the line and the blocks are much paler"
}
:::

There's no known leak in this piece. Every strong colour is a mistake.
::::

(ftm-clusters-judge)=
## Does it find more leaks?

(ftm-clusters-step-4)=
### Step 4: Put leaks in and look

A lower noise is nice, but the question is about leaks. So we do what [12.4](#ftm-smallest-plume) did. Put 96 leaks into clean ground, as smooth plumes in a wind of 3 m/s, sort the pixels again, and learn every zero and every filter again, so that the leaks can spoil them. Only the mixture's fit stays as it was. A *find* is five touching pixels above a line. To be fair, each method gets its own line: the one that leaves ten false finds in the 104 km² of clean city.

::::{figure}
:label: fig-ftm-clusters-chance

:::{anywidget} figures/clusters.mjs
:css: figures/start.css

{
  "figure": "chance",
  "alt": "The share of leaks that are found against their size from 100 to 3,000 kilograms an hour. With one filter it rises from zero at 250 to 96 percent at 640. With the noise of each kind, and with a filter for each kind, it rises earlier, and passes one half near 320"
}
:::

All three methods make ten mistakes. They differ in the leaks they find.
::::

| Method | Leak found half of the time | 8 of 10 redraws of the leaks |
|:--|--:|:--|
| one filter | 449 kg/h | 436 to 466 |
| one filter, with a zero and a noise for each kind | 322 kg/h | 304 to 347 |
| a filter for each kind | 313 kg/h | 301 to 327 |

The middle row is the surprise. It uses the **same weights** everywhere. It only subtracts the mean of each kind's readings, and divides by their spread. That's four means and four spreads, in place of four covariances with 1,653 numbers each. And it gets nearly the whole gain.

The mixture was fitted without the leaks. We also fitted it again with each size of leak in the scene, and the last row becomes 312 kg/h. So that changes nothing.

Why does the noise alone do so much? The ten false finds sit on the noisy ground. With one noise for all, the line has to be at 3.2 noises to keep them out, and then the quiet ground, two thirds of the city, pays for it. Honest noise lets every ground have its own line.

So if somebody gives you a map of scores and no radiance, you can still do most of this. Sort the pixels, and divide each kind by its own spread.

(ftm-clusters-code)=
## The code

The block runs as it is. It makes a bright ground and a dark one, and reads both with one filter and with two.

:::{dropdown} A filter for each kind of ground
```python
import jax
import jax.numpy as jnp
import numpy as np
from radtrax.retrieval.matched_filter import (
    apply_cluster_mf, apply_image, estimate_cov_empirical, gmm_cluster_background, score_std,
)

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
B, H, W = 20, 80, 80

# a bright ground with little noise and a dark one with a lot, in ln(light)
t = -2e-5 * np.abs(np.sin(np.linspace(0, 9, B)))               # (B,), per ppm m
dark = np.zeros((H, W), bool)
dark[:, 60:] = True
slope = np.linspace(-1, 1, B)
cube = rng.normal(size=(H, W, 1)) * 0.1 + np.where(dark[..., None], -1.5 + 0.3 * slope, 0)
cube = cube + rng.normal(size=(H, W, B)) * np.where(dark, 0.02, 0.004)[..., None]  # (H, W, B)

# one background for all
mean = cube.reshape(-1, B).mean(0)
one = estimate_cov_empirical(cube, mean)
single = np.asarray(apply_image(cube, mean, one, t))
print(f"one filter expects {float(score_std(one, t)):.0f} ppm m everywhere")

# a background for each kind of ground
ground = gmm_cluster_background(jnp.asarray(cube), n_clusters=2, cov_estimator="empirical")
own = np.asarray(apply_cluster_mf(cube, ground, t))
for k, cov in enumerate(ground.cov_operators):
    mine = np.asarray(ground.labels) == k
    print(f"kind {k}: {mine.sum()} pixels, one filter {single[mine].std():.0f}, "
          f"its own {own[mine].std():.0f}, expected {float(score_std(cov, t)):.0f} ppm m")
```
:::

`gmm_cluster_background` shrinks each covariance with Ledoit and Wolf's formula unless you ask for `"empirical"`. [12.3](#ftm-covariance) shows why we ask.

(ftm-clusters-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a kind has thousands of pixels | many kinds, or a rare one | the plume is subtracted from itself | [13.2](#ftm-how-many-clusters) |
| we know which kind a pixel is | 30 m hold a roof and a tree | jumps along the edges | weigh both answers, [13.2](#ftm-how-many-clusters) |
| the gas doesn't change the kind | very strong plumes | the plume may become a kind of its own (up to 3,000 kg/h it did no harm here) | sort by the channels where methane is silent, or go twice, [13.4](#ftm-two-passes) |
| each kind is a bell curve | long tails inside a kind | too many false finds | [13.6](#ftm-heavy-tails) |
| real plumes are smooth cones | turbulence | leaks that are harder to find than here | compare methods, don't quote the kg/h |

If you remember one thing: **know the noise of the ground you stand on. That's most of what clusters do.**

Next, in [13.2](#ftm-how-many-clusters), we ask how many kinds there should be, and how small one may get.

(ftm-clusters-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}_i$ | the logarithm of pixel $i$'s light, less its column's mean | $\mathbb{R}^{D_b}$ | — |
| $D_b$ | how many channels | 57 | — |
| $K$, $k(i)$ | how many kinds, and the kind of pixel $i$ | $\mathbb{N}$ | — |
| $\pi_k$ | the share of kind $k$ | $[0, 1]$ | — |
| $\boldsymbol{\mu}_k$, $\boldsymbol{\Sigma}_k$ | the background of kind $k$ | $\mathbb{R}^{D_b}$, $\mathbb{R}^{D_b \times D_b}$ | — |
| $\mathbf{t}$ | methane's fingerprint: the change of $\mathbf{x}$ for 1 ppm·m | $\mathbb{R}^{D_b}$ | (ppm·m)⁻¹ |
| $\hat\alpha_i$ | the gas that is read | $\mathbb{R}$ | ppm·m |
| $\sigma_k$ | the noise that kind $k$ promises | $\mathbb{R}_{>0}$ | ppm·m |
| $z_i$ | the score | $\mathbb{R}$ | noises |

:::

:::{dropdown} Words

- **Cluster**, or kind: pixels that look alike in their colours.
- **Gaussian mixture**: a sum of bell curves, each with its own mean, spread and share.
- **False find**: five touching pixels above the line where there's no gas.
- **Detector column**: the pixels that one element of the detector sees while the satellite flies.
:::

`gmm_cluster_background` and `apply_cluster_mf` are in radtrax, and [four covariances side by side](https://jejjohnson.github.io/radtrax/mf-covariance-flavours/) runs them on a synthetic scene of two surfaces. The fits and the drawing code are in GeoBench, in [`reports/ftm-advanced-filters/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-advanced-filters). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
