---
title: "12.1 · Derive it: whitening, target, best linear score"
subtitle: "Follow the methane · find the gas"
short_title: "12.1 The matched filter"
description: "A methane plume takes a few percent of the light, and the ground changes by more than that from pixel to pixel. The matched filter weighs the channels so that the ground cancels and the gas stays. We derive it in three small steps and run it on a real desert with leaking oil wells, seen by Tanager-1."
label: "ftm-matched-filter"
date: "2026-12-31"
keywords: ["methane", "matched filter", "whitening", "imaging spectroscopy", "hyperspectral", "Tanager-1", "plume detection", "covariance", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A strong plume takes 6 % of the light in methane's best channel. The desert under it changes by 12 % from place to place, all by itself. So looking for dark pixels finds dark ground. The way out is that ground and gas are dark in *different* ways: bright ground is bright in all channels at once, and methane has a fingerprint. The matched filter is the set of weights that keeps the fingerprint and cancels the ground. On a real desert it brings the noise of one pixel from 5,830 ppm·m, with the best single channel, down to 313. We derive it with two channels that you can see, then use all 56.

+++

(ftm-matched-filter-problem)=
## The problem

In [chapter 9](#ftm-sun-to-sensor) we computed the light of a pixel from the gas above it. Now we want to go back: here's the light, where's the gas?

If you knew the light *without* the plume, it would be easy. You'd divide, and what's missing is methane. But a satellite takes one picture, and the plume is in it. **What do you compare a pixel with, when you don't know what it would look like without the gas?**

You've met this in the ocean. A satellite measures sea level, and you want the eddies. The tide is in there too, and it's larger. You don't throw the data away. You know what a tide looks like, so you weigh the measurements in a way that the tide cancels. Here the "tide" is the ground.

### Running example: a desert scene

This is the desert that chapters 11 to 16 share. Tanager-1 looked at it on 4 October 2024: the north bank of the Euphrates near Deir ez-Zor in Syria, an old oil field.

| | |
|:--|:--|
| size | 320 by 607 pixels of about 39 m, 12.8 by 23.3 km |
| channels in methane's window | 56, from 2,110 to 2,390 nm |
| Sun | 41° from straight up |
| known leaks | 12, published by Carbon Mapper, 150 to 3,190 kg/h [@duren2025] |
| pixels without a plume | 183,140 of 194,240 |

It's real light, not a simulation, so everything that can go wrong is in it. The scene is from Planet's open data. We estimated the instrument's noise ourselves, from how well each channel can be predicted from its neighbours [@roger1996].

(ftm-matched-filter-idea)=
## The idea

**ELI5: one song in a noisy café.** You're listening for a song. The coffee machine hums, and the hum is louder than the song. But you've sat here for hours, and you know the hum: when the left ear gets it, the right ear gets it too, just as loud. So you take *left minus right*. The hum is gone. The song came from one side, so it's still there.

Channels are ears. The ground is the hum, and it's in all of them at once.

:::{prf:algorithm} The matched filter
:label: ftm-matched-filter-alg

**Input:** a scene, methane's fingerprint $\mathbf{t}$, and pixels that have no plume.

1. Learn the ground: its mean $\boldsymbol{\mu}$ and its covariance $\boldsymbol{\Sigma}$ ([Step 1](#ftm-matched-filter-step-1)).
2. Mix the channels so that the ground becomes plain noise, the same in every direction ([Step 2](#ftm-matched-filter-step-2)).
3. In that space, measure how far the pixel moved along the fingerprint ([Step 3](#ftm-matched-filter-step-3)).
4. Put it back together: one weight for each channel ([Step 4](#ftm-matched-filter-step-4)).
:::

(ftm-matched-filter-ground)=
## The ground and the gas

(ftm-matched-filter-step-1)=
### Step 1: One pixel, two reasons to be dark

::::{figure}
:label: fig-ftm-matched-filter-pixel

:::{anywidget} figures/matched_filter.mjs
:css: figures/start.css

{
  "figure": "pixel",
  "alt": "The light of one pixel in a plume and of the clean ground most like it, from 2110 to 2390 nanometres. The two curves nearly touch. Divided by each other, the plume's pixel is darker by up to 9 percent, with dips at the places where methane absorbs"
}
:::

One pixel of plume H. Look at the light first, then divide it by the ground.
::::

The two curves nearly lie on top of each other. Only the second view shows the gas. And even there, the pixel is darker than methane alone would make it. Most of these plumes do that, and [12.2](#ftm-target-step-1) comes back to it.

So we write down a simple picture of a pixel. It has $D_b = 56$ numbers, one for each channel:

:::{important} The picture of a pixel

$$
\begin{aligned}
\mathbf{y} &= \boldsymbol{\mu} + \alpha \, \mathbf{t} + \boldsymbol{\varepsilon},
&& \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})
\end{aligned}
$$ (ftm-matched-filter-eq-pixel)

$\boldsymbol{\mu}$ is the average ground. $\alpha$ is the gas, in ppm·m. $\mathbf{t}$ is what 1 ppm·m does to the light. $\boldsymbol{\varepsilon}$ is everything else, the ground's ups and downs and the instrument's noise, and $\boldsymbol{\Sigma}$ says how large they are and which channels move together.
:::

We get $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma}$ from the 183,140 clean pixels, and $\mathbf{t}$ from the light model of chapter 9. [12.2](#ftm-target) is about $\mathbf{t}$, and [12.3](#ftm-covariance) about $\boldsymbol{\Sigma}$. Here we take both as given.

**The ground is almost one number.** Of all the variance in $\boldsymbol{\Sigma}$, 99.2 % is a single pattern: all channels brighter or darker together. If we get rid of that one, most of the hum is gone.

(ftm-matched-filter-step-2)=
### Step 2: Whitening

Take only two channels, so that we can draw them. At 2,301 nm methane takes a lot of light, at 2,311 nm less.

::::{figure}
:label: fig-ftm-matched-filter-two

:::{anywidget} figures/matched_filter.mjs
:css: figures/start.css

{
  "figure": "two",
  "alt": "Pixels as dots, the light at 2301 nanometres against the light at 2311. As measured, clean ground is a long thin cigar, and the pixels of the plumes lie just beside it. After whitening the ground is a round cloud, and the plumes stand well above it"
}
:::

Press "whitened". The dots are the same pixels in both views.
::::

As measured, clean ground is a long, thin cigar. The two channels have a correlation of 0.998. The plumes lie just beside the cigar, and neither channel alone can tell them from dark ground.

Now stretch the picture until the cigar is a round ball. That's **whitening**. In formulas, split the covariance into a triangle times itself, $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ (a Cholesky factor), and use it to mix the channels:

:::{important} Whitening

$$
\begin{aligned}
\mathbf{z} &= \mathbf{L}^{-1} (\mathbf{y} - \boldsymbol{\mu}),
&\quad
\mathbf{s} &= \mathbf{L}^{-1} \mathbf{t}
\end{aligned}
$$ (ftm-matched-filter-eq-white)

$\mathbf{z}$ is the pixel and $\mathbf{s}$ the fingerprint, both in the new mixtures. In them the ground has noise 1 in every direction, and no direction knows about another.
:::

Why does it work? The covariance of $\mathbf{L}^{-1}\boldsymbol{\varepsilon}$ is $\mathbf{L}^{-1} \boldsymbol{\Sigma} \mathbf{L}^{-\top} = \mathbf{L}^{-1} \mathbf{L}\mathbf{L}^\top \mathbf{L}^{-\top} = \mathbf{I}$.

The first mixture is the brightness at 2,301 nm. The second is what's left at 2,311 nm once you know the first, and it's "left ear minus right ear". It's a very quiet place, and there the gas is loud: 5,000 ppm·m move a pixel by 6.5 noises.

(ftm-matched-filter-score)=
## The score

(ftm-matched-filter-step-3)=
### Step 3: How much fingerprint?

In the whitened picture the problem is one you know: a point $\mathbf{z}$, a direction $\mathbf{s}$, and round noise. Which $\alpha$ brings $\alpha\mathbf{s}$ closest to $\mathbf{z}$? Drop a perpendicular. That's least squares with one unknown:

$$
\begin{aligned}
\hat{\alpha}
&= \underset{\alpha}{\text{argmin}} \; \lVert \mathbf{z} - \alpha \mathbf{s} \rVert^2
= \frac{\mathbf{s}^\top \mathbf{z}}{\mathbf{s}^\top \mathbf{s}}
\end{aligned}
$$ (ftm-matched-filter-eq-project)

Now put the definitions back in. $\mathbf{L}^{-\top}\mathbf{L}^{-1}$ is $\boldsymbol{\Sigma}^{-1}$, so the triangle disappears:

:::{important} The matched filter, and its noise

$$
\begin{aligned}
\hat{\alpha} &= \frac{\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu})}{\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}}
\\[0.6em]
\sigma_\alpha &= \left( \mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t} \right)^{-1/2}
\end{aligned}
$$ (ftm-matched-filter-eq-score)

$\hat{\alpha}$ is the gas in ppm·m. $\sigma_\alpha$ is how far it's typically off over clean ground.
:::

**Check the units.** $\mathbf{t}$ is light per ppm·m and $\boldsymbol{\Sigma}$ is light squared. So the top is 1/(ppm·m), the bottom is 1/(ppm·m)², and the ratio is ppm·m.

**Check the limit.** Put a pixel $\mathbf{y} = \boldsymbol{\mu} + \alpha\mathbf{t}$ in, without any noise. You get $\hat\alpha = \alpha$ exactly.

(ftm-matched-filter-step-4)=
### Step 4: One weight for each channel

The score is a weighted sum, $\hat\alpha = \mathbf{w}^\top(\mathbf{y} - \boldsymbol{\mu})$, with the same weights for every pixel. You compute them once, and then a scene takes a blink.

$$
\begin{aligned}
\mathbf{w} &= \frac{\boldsymbol{\Sigma}^{-1} \mathbf{t}}{\mathbf{t}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}}
\end{aligned}
$$ (ftm-matched-filter-eq-weights)

There's a second way to get here. Among all weights that read 1 ppm·m as 1, so $\mathbf{w}^\top\mathbf{t} = 1$, look for the ones with the least noise $\mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}$. The answer is the same $\mathbf{w}$, and that road doesn't need a bell curve. So this is **the best linear score for any ground with this covariance**. It's how optimal interpolation picks its weights, too.

::::{figure}
:label: fig-ftm-matched-filter-weights

:::{anywidget} figures/matched_filter.mjs
:css: figures/start.css

{
  "figure": "weights",
  "alt": "Bars for the weight of each of the 56 channels. The matched filter has negative weights where methane absorbs, near 2203, 2300, 2350 and 2375 nanometres, and positive ones right beside them, so that brightness cancels. The plain fingerprint has only negative weights"
}
:::

Three ways to weigh the channels.
::::

The matched filter gives channels *without* much methane large weights of the other sign. They're the right ear. They measure the ground, so that it can be taken away.

| Weights | One pixel of clean ground reads | The richest pixel of plume H reads |
|:--|--:|--:|
| the best single channel, 2,370 nm | 0 ± 5,830 ppm·m | 950 |
| the fingerprint itself, $\mathbf{w} \propto \mathbf{t}$ | 0 ± 12,900 | −3,130 |
| **the matched filter** | **0 ± 313** | **3,210** |

The middle row is a surprise. It uses all the channels and knows the fingerprint, and it's worse than one channel. It adds up 56 channels that all hum the same hum. **Knowing the song isn't enough. You have to know the café.**

(ftm-matched-filter-desert)=
## The desert

::::{figure}
:label: fig-ftm-matched-filter-map

:::{anywidget} figures/matched_filter.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of 7 by 3 kilometres of desert, scored in three ways. With the matched filter two long plumes appear, blown to the south-east, from the circles H and I, and small ones at J and K. With one channel or with the plain fingerprint only roads, fields and dark ground show"
}
:::

Switch between the three. The circles are leaks that Carbon Mapper published.
::::

With one channel you see the ground. With the matched filter you see the wind.

**Does it read the right amount?** We put known gas into 5,000 clean pixels, on the computer, and read it back:

| Put in | Read back, average | Spread |
|--:|--:|--:|
| 250 ppm·m | 252 | 299 |
| 500 ppm·m | 502 | 302 |
| 1,000 ppm·m | 1,001 | 316 |
| 2,000 ppm·m | 1,999 | 370 |

The average is right. The spread grows with the gas, and it shouldn't. That's a hint that our picture of a pixel isn't quite true, and [12.2](#ftm-target) follows it up.

(ftm-matched-filter-channels)=
### How many channels does it take?

Methane hides in 56 channels. We let the filter pick them one at a time, always the one that helps most.

::::{figure}
:label: fig-ftm-matched-filter-channels

:::{anywidget} figures/matched_filter.mjs
:css: figures/start.css

{
  "figure": "channels",
  "alt": "The noise of the reading against the number of channels. It falls from 5830 ppm m with one channel to 1060 with two and 480 with five, then slowly to 313 with all 56. Below, the channels in use are orange in methane's fingerprint"
}
:::

Add channels.
::::

The second channel brings the noise from 5,830 to 1,060, and that's the ground's brightness cancelling. Five channels reach 480, and all 56 reach 313. Sentinel-2 has only two ears, and they're wide, so the fingerprint is smeared out as well. That's part of why it sees only large leaks. [Band ratios](#ftm-ch11) make the best of it.

**What's left?** The instrument's random noise makes 228 of the 313. Most of the rest, 189, is stripes: each detector column has a zero of its own, and you can see them in the map. [12.4](#ftm-smallest-plume-step-1) takes them away, and then it's 250. Noises add in squares, so only about 100 is left for the ground. The filter has nearly silenced it.

(ftm-matched-filter-code)=
## The code

`apply_image` in `radtrax` scores a whole scene. Here it is next to the formula, on a small made-up desert: ground with three patterns, a fingerprint with dips, and a plume.

:::{dropdown} The matched filter, by hand and with radtrax
```python
import jax
import numpy as np
from radtrax.retrieval.matched_filter import (
    apply_image, estimate_cov_empirical, estimate_mean, score_std,
)

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
nm = np.linspace(2110, 2390, 56)
u = (nm - 2250) / 140

# the fingerprint: what 1 ppm m takes from a light of 5
dips = sum(d * np.exp(-0.5 * ((nm - c) / 6) ** 2) for c, d in ((2203, 0.4), (2301, 0.6), (2323, 0.7), (2370, 1.0)))
t = -5 * 2e-5 * dips                                           # (B,)

# clean ground: brighter or darker, a tilt, a bend, and the instrument's noise
H, W = 60, 80
ground = 5 + rng.normal(size=(H, W, 3)) @ np.stack([0.5 + 0 * u, 0.03 * u, 0.02 * u**2])
y = ground + 0.015 * rng.normal(size=(H, W, 56))               # (H, W, B)
gas = np.zeros((H, W))
gas[28:32, 20:60] = np.linspace(4000, 500, 40)                 # ppm m
y = y + gas[..., None] * t

# learn the ground where there's no plume
clean = y[gas == 0][None]                                      # (1, N, B)
mu = estimate_mean(clean)
sigma = estimate_cov_empirical(clean, mu)
score = np.asarray(apply_image(y, mu, sigma, t))               # ppm m             (H, W)

# the same by hand: whiten, then project
L = np.linalg.cholesky(sigma.as_matrix())
s = np.linalg.solve(L, t)
z = np.linalg.solve(L, (y - np.asarray(mu)).reshape(-1, 56).T)
by_hand = (s @ z / (s @ s)).reshape(H, W)
print("the two agree to", f"{np.abs(score - by_hand).max():.0e}", "ppm m")

# three sets of weights, and the noise that each hears on clean ground
S, best = np.asarray(sigma.as_matrix()), np.argmax(np.abs(t))
for name, w in {"best channel": np.eye(56)[best], "fingerprint": t, "matched filter": np.linalg.solve(S, t)}.items():
    print(f"{name:15s} {np.sqrt(w @ S @ w) / abs(w @ t):8.0f} ppm m")
print("score_std says ", f"{float(score_std(sigma, t)):8.0f} ppm m")
print("the plume, put in and read:", gas[30, 20:60:13].round(), score[28:32, 20:60:13].mean(0).round())
```
:::

(ftm-matched-filter-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| gas adds to the light | always, a little: it takes a *share* | bright ground reads too much gas | the logarithm, in [12.2](#ftm-target) |
| the plume is weak | above some thousand ppm·m | strong plumes read too small | a target for strong gas, in [12.2](#ftm-target) |
| we know $\boldsymbol{\Sigma}$ | it's learned from few pixels | noise that nobody expected | [12.3](#ftm-covariance) |
| the pixels behind $\boldsymbol{\Sigma}$ are clean | the plume is large | the filter learns to cancel the gas | leave the plume out, [chapter 13](#ftm-ch13) |
| one ground for the whole scene | cities, coasts, fields | streets and roofs in the map | several grounds, [chapter 13](#ftm-ch13) |
| nothing else has this shape | some soils, roofs and paints do | a "plume" that never moves | look at the image, [12.4](#ftm-smallest-plume) |

If you remember one thing: **look where methane speaks and the ground is silent.**

Next, in [12.2](#ftm-target), we make the fingerprint itself.

(ftm-matched-filter-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $D_b$ | how many channels | 56 | — |
| $\mathbf{y}$ | the light of a pixel | $\mathbb{R}^{D_b}$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\boldsymbol{\mu}$ | the average light of clean ground | $\mathbb{R}^{D_b}$ | the same |
| $\boldsymbol{\Sigma}$ | the covariance of clean ground | $\mathbb{R}^{D_b \times D_b}$ | the same, squared |
| $\mathbf{t}$ | the target: what 1 ppm·m does to the light | $\mathbb{R}^{D_b}$ | light per ppm·m |
| $\alpha$, $\hat\alpha$ | the gas in the plume, and what we read | $\mathbb{R}$ | ppm·m |
| $\mathbf{L}$ | the triangle with $\mathbf{L}\mathbf{L}^\top = \boldsymbol{\Sigma}$ | $\mathbb{R}^{D_b \times D_b}$ | light |
| $\mathbf{z}$, $\mathbf{s}$ | the pixel and the target, whitened | $\mathbb{R}^{D_b}$ | —, 1/(ppm·m) |
| $\mathbf{w}$ | the weights of the channels | $\mathbb{R}^{D_b}$ | ppm·m per light |
| $\sigma_\alpha$ | the noise of the score | $\mathbb{R}_{>0}$ | ppm·m |

:::

:::{dropdown} Words

- **Matched filter**: the linear score with the least noise for a known shape in a known background. It comes from radar.
- **Target**: the shape you look for. Here, methane's fingerprint.
- **Background** or **clutter**: everything in the picture that isn't the target.
- **Whitening**: mix the channels so that the background is the same noise in every direction.
- **Covariance**: a table of how much each channel varies, and which ones vary together.
- **ppm·m**: 1,000 ppm·m is a layer of 1 m with 1,000 ppm of methane more than usual, or 10 m with 100 ppm.
:::

The matched filter came to gas plumes with Funk and others [@funk2001], and to methane in this form with Thompson and others [@thompson2015]. The theory in full is in radtrax, in [the matched filter](https://jejjohnson.github.io/radtrax/matched-filter/), and the four ways to estimate the ground are compared on a synthetic scene in [four covariances side by side](https://jejjohnson.github.io/radtrax/mf-covariance-flavours/). The fits and the drawing code are in GeoBench, in [`reports/ftm-matched-filter/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-matched-filter). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
