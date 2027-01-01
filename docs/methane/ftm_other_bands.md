---
title: "14.2 · Predict it from the other bands: PCA, kernels, GP"
subtitle: "Follow the methane · find the gas"
short_title: "14.2 The other bands"
description: "Methane darkens 36 of the camera's bands and leaves 263 alone. So we learn how the first follow the second on clean ground, and guess what they'd be without the gas. We try lookalikes, a few patterns with a straight line, and a Gaussian process that says how sure it is, on real fields in Flevoland. On the surest tenth of the pixels it promises ± 280 ppm·m of false gas and there is ± 300. On the least sure it's ± 930 and ± 1,010."
label: "ftm-other-bands"
date: "2027-01-01"
keywords: ["methane", "background", "PCA", "principal component regression", "kernel regression", "Gaussian process", "calibration", "heteroscedastic", "Tanager-1", "Flevoland"]
---

+++ {"part": "abstract"}

Methane takes light from a few bands and leaves the others alone. So the other bands still show the ground as it is, under the gas. This page learns on clean pixels how the methane bands follow the other ones, and then guesses them where the gas is. We start with the pixel that looks most alike, then take the mean of thirty, then forty patterns and a straight line. That last one is off by 1.7 %, with a camera that has 1.2 % of noise. On top of it we put a Gaussian process. It makes the guess only a little better. What it adds is an error bar for each pixel, and that error bar is nearly honest.

+++

(ftm-other-bands-problem)=
## The problem

[14.1](#ftm-four-backgrounds) asked for a picture that nobody took: the scene without the gas. Of four answers, the best one came from the other bands. Here we take it apart.

Tanager-1 sees a pixel in 426 bands. We use 299 of them. In 36, between 2,195 and 2,375 nm, methane absorbs. In the other 263 it doesn't. Call the light in the first group $\mathbf{y}_\text{in}$ and in the second $\mathbf{y}_\text{out}$, both as logarithms.

Over a plume, $\mathbf{y}_\text{in}$ is spoiled and $\mathbf{y}_\text{out}$ isn't. It's like an ocean mooring where the salinity sensor fails for a month and the temperature sensor keeps running. You know from the other eleven months how salt follows temperature in this water, so you can fill the gap. **Can the clean bands tell us what the spoiled ones would have been, and how sure they are?**

That last part matters. A guess with no error bar can't tell a faint plume from a bad guess.

### Running example: the fields of Flevoland

The same scene as in [14.1](#ftm-four-backgrounds): Dutch farmland on 26 April 2025, 300 by 300 pixels of 30 m. Without clouds, their edges and dark water, 83,466 pixels are left. We know of no leak there, so the true gas is zero in all of them, and any gas we read is false.

Every guess on this page is for a pixel that the method hasn't learned from. We hide the scene in squares of 600 m, a fifth of it at a time. Hiding single pixels wouldn't be fair, because the pixel next door is often the same wheat.

(ftm-other-bands-idea)=
## The idea

**ELI5: a face behind a mask.** You see somebody with a mask over mouth and nose. You've seen thousands of faces, so you can guess the rest. You could think of the one person with the most similar eyes, and take their mouth. You could take thirty people with similar eyes, and take the average mouth. Or you could learn a rule: wide eyes, wide mouth. And if the eyes are like nothing you've ever seen, you should say: I'm not sure.

:::{prf:algorithm} A background from the other bands
:label: ftm-other-bands-alg

**Input:** clean pixels with $\mathbf{y}_\text{in}$ and $\mathbf{y}_\text{out}$, and a pixel where only $\mathbf{y}_\text{out}$ can be trusted.

1. Try lookalikes first ([Step 1](#ftm-other-bands-step-1)).
2. Find a few patterns in $\mathbf{y}_\text{out}$, and a straight line from them to $\mathbf{y}_\text{in}$ ([Step 2](#ftm-other-bands-step-2)).
3. Let a Gaussian process learn what the line leaves, and its error ([Step 3](#ftm-other-bands-step-3)).
4. Check that the gas can't get into the guess ([Step 4](#ftm-other-bands-step-4)).
:::

(ftm-other-bands-guess)=
## Three ways to guess

(ftm-other-bands-step-1)=
### Step 1: Lookalikes

Take the clean pixel whose other bands are most similar, and use its methane bands. That's **pairing**, and it's how [`radtrax`](https://jejjohnson.github.io/radtrax/) looks at a candidate plume in `pair_pixels`. It needs no model at all.

Here it's off by 12 %. The one best lookalike still isn't the same ground, and it brings its own noise along. The mean of the thirty nearest ones, the closest counting most, is off by 9.9 %. That's a **kernel regression**, or Nadaraya–Watson.

Thirty lookalikes among 67,000 pixels should be plenty. But we compare pixels in twelve numbers, the twelve strongest patterns of the other bands. In twelve dimensions even the nearest pixel can be far away.

(ftm-other-bands-step-2)=
### Step 2: Patterns, and a straight line

The 263 bands don't move on their own. If a field gets brighter at 800 nm, it usually does at 810 as well. So we look for patterns that move together, with PCA, and describe a pixel by how much of each it has. From these few numbers a straight line goes to every methane band:

:::{important} The bands of methane from the others

$$
\begin{aligned}
\mathbf{z} &= \mathbf{P}^\top (\mathbf{y}_\text{out} - \boldsymbol{\mu}_\text{out}) \\
\hat{\mathbf{y}}_\text{in} &= \boldsymbol{\mu}_\text{in} + \mathbf{W}\,\mathbf{z}
\end{aligned}
$$ (ftm-other-bands-eq-line)

$\mathbf{P}$ holds $D_k$ patterns of the other bands, and $\mathbf{W}$ the slopes, by least squares on the clean pixels.
:::

Oceanographers know both halves. The patterns are EOFs, and the line on top is a regression on their amplitudes.

::::{figure}
:label: fig-ftm-other-bands-cloud

:::{anywidget} figures/other_bands.mjs
:css: figures/start.css

{
  "figure": "cloud",
  "alt": "The measured light at 2,320 nanometres against its guess, for 700 pixels, from dark to bright. Guessed from the band at 2,132 nanometres alone, the pixels scatter by 3.7 percent, and dark ones lie differently from bright ones. With 40 patterns they lie in a flat band of 2.1 percent. With 2,000 parts per million metre of methane, the chosen pixels sink 3 percent below the others"
}
:::

Add some gas. Then go from one band to 40 patterns, and see when it comes out.
::::

With a single band as the guide, 2,000 ppm·m drown in the error of the guess. With 40 patterns the gassed pixels sink below the rest. And this is *one* methane band. There are 36, and the matched filter of [chapter 12](#ftm-matched-filter) adds them up.

**How many patterns?**

::::{figure}
:label: fig-ftm-other-bands-sweep

:::{anywidget} figures/other_bands.mjs
:css: figures/start.css

{
  "figure": "sweep",
  "alt": "The miss against the number of patterns, from 1 to 160. It falls from 28 percent with one pattern to 5.9 with two, 1.9 with twelve and 1.7 with forty, and stays there, above the camera's noise of 1.2 percent. One lookalike misses 12 percent and the mean of thirty 9.9. The false gas stays near 720 parts per million metre up to eight patterns, then falls to 617 with forty"
}
:::

Look at the miss first, then at the false gas.
::::

| Background | Off by | False gas in a pixel |
|:--|--:|--:|
| one lookalike | 12.0 % | 1,028 ppm·m |
| the mean of thirty | 9.9 % | 687 ppm·m |
| 1 pattern and a line | 27.6 % | 732 ppm·m |
| 8 patterns and a line | 2.5 % | 720 ppm·m |
| **40 patterns and a line** | **1.7 %** | **616 ppm·m** |
| 160 patterns and a line | 1.7 % | 617 ppm·m |

Two things are odd here. Look for them in the picture.

**From 1 to 8 patterns the miss falls by a factor of eleven, and the false gas hardly moves.** The reader knows how the background errs, from the covariance $\mathbf{V}$ of [14.1](#ftm-four-backgrounds-step-2). The first patterns are brightness and its slope. An error in those goes through all bands alike, doesn't look like methane, and the reader ignores it. Only the finer patterns, from the ninth on, help with what does look like methane.

**More patterns don't hurt.** With 160 there are 161 numbers to fit for each band, but there are 67,000 pixels to fit them with. With a few hundred pixels it would be another story, as in [12.3](#ftm-covariance).

(ftm-other-bands-step-3)=
### Step 3: A Gaussian process, for the error bar

The line has one error for the whole scene. But wheat is easy, because there are thousands of pixels of it. A greenhouse roof is hard. And a dark pixel has more noise than a bright one.

A **Gaussian process** handles both. We give it what the line leaves over, and it says two things: similar grounds have similar leftovers, and this is how far I trust that here.

:::{important} A mean and a variance for each pixel

$$
\begin{aligned}
m(\mathbf{z}) &= \mathbf{k}^\top (\mathbf{K} + \mathbf{N})^{-1} \mathbf{r} \\
v(\mathbf{z}) &= k(\mathbf{z}, \mathbf{z}) + n(\mathbf{z}) \\
&\quad - \mathbf{k}^\top (\mathbf{K} + \mathbf{N})^{-1} \mathbf{k}
\end{aligned}
$$ (ftm-other-bands-eq-gp)

$\mathbf{r}$ is what the line leaves at the learning pixels. $\mathbf{K}$ says how alike these pixels are to each other, and $\mathbf{k}$ how alike they are to the new one. $\mathbf{N}$ is their noise, and $n(\mathbf{z})$ the noise of the new pixel, larger where it's dark.
:::

It's the same mathematics as optimal interpolation of sea level. There, two points are alike if they're close on the map and in time. Here, two pixels are alike if they're close *in colour*. Where there's no similar ground, $\mathbf{k}$ is small, and the variance goes up to its full size.

The cost is a matrix of pixels by pixels. So we learn from 2,000 pixels and not from 67,000, and find the twelve length scales on 600 of them, by the marginal likelihood [@rasmussen2006]. The kernel comes from `kernellib` and the linear algebra from `gaussx`.

::::{figure}
:label: fig-ftm-other-bands-sure

:::{anywidget} figures/other_bands.mjs
:css: figures/start.css

{
  "figure": "sure",
  "alt": "Three maps of the fields, 9 by 9 kilometres. The error bar of the Gaussian process is small over pale parcels and large over a road, farms, the edges of some parcels and dark parcels. The map of false gas is mostly grain, and it's wilder in the same places"
}
:::

Compare the error bar with the false gas. Point at a pixel for its numbers.
::::

The process hasn't seen the false gas of these pixels. Still, it puts large error bars on the road, on the farms and on the dark parcels, and that's where the false gas is.

**Is the error bar honest?** We can check, because the truth is zero. Sort all pixels from sure to unsure, cut them in ten groups, and compare what the process says with what happens.

::::{figure}
:label: fig-ftm-other-bands-honest

:::{anywidget} figures/other_bands.mjs
:css: figures/start.css

{
  "figure": "honest",
  "alt": "The spread of the false gas against the error bar, for ten groups of pixels. The Gaussian process runs from 280 promised and 300 found to 930 promised and 1,010 found, always a bit above the diagonal. One error bar for all pixels promises 616 for every group, while the truth runs from 330 to 1,140"
}
:::

On the dashed line, the error bar is honest.
::::

The surest tenth promises ± 280 ppm·m, and the false gas there is ± 300. The least sure tenth promises ± 930, and it's ± 1,010. In the middle the process is a bit too sure of itself: ± 380 promised, ± 510 found. Overall, 92 % of the pixels are inside their 95 % range.

With one error bar for all, 95 % are inside. Perfect! It had to be nearly so, since we measured that error bar on these very pixels. But it's wrong nearly everywhere, twice too large on easy ground and half the size it should be on hard ground. **An error bar can be right on average and useless in every pixel.**

What do we gain?

| | Off by | False gas in a pixel |
|:--|--:|--:|
| the line, one error bar | 1.7 % | 616 ppm·m |
| plus the process, one error bar | 1.6 % | 601 ppm·m |
| plus the process, its own error bar in each pixel | 1.6 % | **569 ppm·m** |

The better guess brings 15 ppm·m, and the error bar 32. The matched filter uses it: it asks the pixel's own variance which bands it can trust. So if you already have a good line, don't add a process for the guess. Add it for the error bar.

(ftm-other-bands-step-4)=
### Step 4: Keep the gas out

Why do we learn patterns only from the bands *without* methane? It would be simpler to take all 299, find the strongest patterns, and call the rest gas.

Try it. We learn patterns from all bands, and ask how much of a plume's shadow is left when the patterns have taken their share.

::::{figure}
:label: fig-ftm-other-bands-eaten

:::{anywidget} figures/other_bands.mjs
:css: figures/start.css

{
  "figure": "eaten",
  "alt": "The share of a plume's shadow that patterns of all bands leave over, against the number of patterns. It falls from 76 percent with one pattern to 48 with six and 14 with fourteen when the scene is clean, and to 8 with fourteen when a fifth of the pixels holds gas"
}
:::

Set how many pixels have gas in them while the patterns are learned. Most of the damage is there at zero.
::::

With six patterns, 48 % of the shadow is left. With fourteen, 14 %. And that's for patterns from a *clean* scene. There's no methane in them. But some of the ground's own patterns look a bit like its shadow, and together they can draw most of it.

If a fifth of the pixels hold gas, it gets worse, 8 % with fourteen patterns. That's a small change next to the big one. We had expected the opposite: that it's safe as long as no gas gets into the learning. It isn't.

With the free bands this hardly happens. Whatever the gas does to $\mathbf{y}_\text{in}$, the guess never looks there. (The free bands next to it, beyond 2,140 nm, do feel a trace of methane, about a tenth of a percent for 1,000 ppm·m. Our made-up plumes leave that out.) In [14.1](#ftm-four-backgrounds-step-4) it found 99 % of the plume.

One way in stays open, the learning itself. If 5 % of the learning pixels hold 2,000 ppm·m, the line thinks that the normal ground has 100, and every pixel reads 100 too little. So first find the plume roughly, take it out, and learn again.

(ftm-other-bands-code)=
## The code

A made-up ground with a curve in it and dark, noisy pixels, in plain NumPy. It runs in a second.

:::{dropdown} Patterns, a line, and a Gaussian process
```python
import numpy as np

rng = np.random.default_rng(0)
n, free, feel = 2000, 20, 6                                   # pixels, and bands without and with methane

# made-up grounds: 3 numbers each. The methane bands follow them along a curve, and dark pixels are noisier
z = rng.normal(size=(n, 3))
x = z @ rng.normal(size=(3, free)) + 0.02 * rng.normal(size=(n, free))
dark = np.exp(0.8 * rng.normal(size=n))                       # the noise of each pixel, 1 is normal
C = rng.normal(size=(3, feel))
y = z @ C + 0.3 * np.tanh(2 * z) @ C[::-1] + 0.03 * dark[:, None] * rng.normal(size=(n, feel))
see, new = np.arange(n) < 400, np.arange(n) >= 400

# 1. patterns of the free bands, and a straight line
mean = x[see].mean(0)
P = np.linalg.svd(x[see] - mean, full_matrices=False)[2][:3].T
f = (x - mean) @ P                                            # (n, 3)
A = np.c_[np.ones(n), f]
line = A @ np.linalg.lstsq(A[see], y[see], rcond=None)[0]     # (n, 6)
f = f / f[see].std(0)


# 2. a Gaussian process on what the line leaves
def rbf(a, b, reach):
    return np.exp(-0.5 * ((a[:, None] - b) ** 2).sum(-1) / reach**2)


left, best = (y - line)[see], None
for reach in (0.3, 0.6, 1.2, 2.4):
    for size in (0.01, 0.03, 0.1):
        for noise in (0.02, 0.03, 0.05):
            K = size**2 * rbf(f[see], f[see], reach) + np.diag((noise * dark[see]) ** 2)
            L = np.linalg.cholesky(K)
            a = np.linalg.solve(L, left)
            score = -0.5 * (a**2).sum() - feel * np.log(np.diag(L)).sum()          # ln p(y)
            if best is None or score > best[0]:
                best = score, reach, size, noise, L, a
_, reach, size, noise, L, a = best
c = np.linalg.solve(L, size**2 * rbf(f[see], f[new], reach))                       # (400, new)
guess = line[new] + c.T @ a
error = np.sqrt(size**2 - (c**2).sum(0) + (noise * dark[new]) ** 2)                # of a new pixel (new,)

rms = lambda e: np.sqrt((e**2).mean())
print(f"the line misses {rms(y[new] - line[new]):.3f}, the process {rms(y[new] - guess):.3f}; the noise is {rms(0.03 * dark[new]):.3f}")
z = (y[new] - guess) / error[:, None]
order = np.argsort(error)
for name, part in {"surest": order[:160], "least sure": order[-160:]}.items():
    print(f"the {name} tenth says {rms(error[part]):.3f} and is off by {rms((y[new] - guess)[part]):.3f}")
print(f"{100 * (abs(z) < 1.96).mean():.0f} % are inside the 95 % range")
```
:::

The line misses 0.184, the process 0.090, and the noise is 0.057. The surest tenth of the pixels says 0.020 and is off by 0.023, and the least sure tenth says 0.153 and is off by 0.204. So here too the process is a bit too sure of itself.

For the real scene, [`gp.py`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background/gp.py) has one kernel for all 36 bands and learns for each how much of its leftover is ground.

(ftm-other-bands-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the other bands don't feel the plume | there's smoke or steam in it | the guess gets darker too, and the gas looks smaller | leave the visible bands out |
| the clean pixels are clean | the plume covers much of the scene | too little gas everywhere | [14.3](#ftm-simulated-ground), a simulation |
| the same grounds lie inside and outside the plume | the plume hangs over the only greenhouse | large error bars there | believe them |
| pixels err one by one | always: neighbours err together | a total that's far less sure than it says | [14.6](#ftm-error-into-gas) |
| the errors are normal | roads, roofs, edges | more pixels above three error bars than there should be | [14.4](#ftm-learned-ground-step-3) |

If you remember one thing: **let the bands that can't see the gas say what the others should show, and ask them how sure they are.**

Next, in [14.3](#ftm-simulated-ground), there are no clean pixels to learn from, and we compute the background.

(ftm-other-bands-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{y}_\text{in}$, $\mathbf{y}_\text{out}$ | the logarithm of the light in the bands that feel methane, and in the others | $(36,)$, $(263,)$ | — |
| $\boldsymbol{\mu}_\text{in}$, $\boldsymbol{\mu}_\text{out}$ | their means over the clean pixels | $(36,)$, $(263,)$ | — |
| $\mathbf{P}$ | patterns of the other bands | $(263, D_k)$ | — |
| $\mathbf{z}$ | how much of each pattern a pixel has | $(D_k,)$ | — |
| $\mathbf{W}$ | the slopes of the line | $(36, D_k)$ | — |
| $\mathbf{r}$ | what the line leaves in one band, at the learning pixels | $(2000,)$ | — |
| $\mathbf{K}$, $\mathbf{k}$ | how alike the learning pixels are, to each other and to a new one | $(2000, 2000)$, $(2000,)$ | — |
| $\mathbf{N}$, $n(\mathbf{z})$ | the variance of the noise | $(2000, 2000)$, scalar | — |
| $m(\mathbf{z})$, $v(\mathbf{z})$ | the guess for what the line leaves, and its variance | scalars | — |
| $\mathbf{V}$ | the covariance of the background's error | $(36, 36)$ | — |

:::

:::{dropdown} Words

- **Free band**: a band where methane takes no light.
- **PCA, EOF**: the patterns in which a cloud of data varies most.
- **Pairing**: taking the most similar clean pixel as the background.
- **Kernel regression**: the mean of similar pixels, the most similar counting most.
- **Gaussian process**: a regression that says how alike the answers of two inputs should be, and so how sure it is.
- **Marginal likelihood**: how probable the data are under the process, which picks its length scales.
- **Honest (calibrated)**: an error bar that is as large as the errors turn out to be.
- **False gas**: gas that is read where there isn't any. We give its standard deviation.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-background/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background). The scene is Tanager-1 open data, © Planet Labs PBC, CC BY 4.0.
