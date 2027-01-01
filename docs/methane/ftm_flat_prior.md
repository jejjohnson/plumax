---
title: "15.2 · The matched filter as its flat-prior limit"
subtitle: "Follow the methane · find the gas"
short_title: "15.2 No guess, one step"
description: "The matched filter of chapter 12 is a retrieval with one gas, one step and no guess. We show it in a few lines, then put the missing pieces back one at a time on a real desert, and see what each of them buys. So you'll know when the fast filter is good enough."
label: "ftm-flat-prior"
date: "2027-01-01"
keywords: ["methane", "matched filter", "optimal estimation", "flat prior", "Woodbury", "retrieval", "Tanager-1", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

Chapter 12 found methane with a matched filter, and 15.1 found it with a retrieval. They're the same calculation. Take a retrieval, keep one gas, take one step, drop the guess, and call everything else noise: what's left is the filter, to the last digit. That tells us what the filter gives up. We put the pieces back one by one on the leaking desert. A guess only makes the plumes smaller. A second step adds 3 % to the strong pixels. Putting the ground into the state changes *nothing*. And a full retrieval, pixel by pixel, sees the same plumes with 1.5 times the noise. It wins when the filter has fewer than about 100 clean pixels to learn from, or when the gas is everywhere.

+++

(ftm-flat-prior-problem)=
## The problem

We have two ways to find the gas now.

- **The matched filter** ([12.1](#ftm-matched-filter)) learns the ground from 183,140 clean pixels. Then it's one weighted sum for each pixel.
- **The retrieval** ([15.1](#ftm-optimal-estimation)) needs a light model, a guess and a few steps. It's slower, and it has an error bar for every pixel.

**What do you lose with the fast one, and when does it matter?** To answer that we need to see that they aren't two methods.

You've met a pair like this. Optimal interpolation and least squares look different on paper. Make the background error infinite, and optimal interpolation *is* least squares. Here it's the same story, with methane.

### Running example: a desert scene

The same as in chapter 12: the oil field near Deir ez-Zor, seen by Tanager-1, 56 channels from 2,110 to 2,390 nm, twelve known leaks. We filter the logarithm of the light, as in [12.2](#ftm-target-step-3).

(ftm-flat-prior-idea)=
## The idea

**ELI5: a recipe with things left out.** Somebody gives you a long recipe for soup. You're in a hurry, so you leave out the herbs, you don't let it rest, and you take water from the tap. It's still soup. To find out what you gave up, you don't compare it with a cake. You put the herbs back, and taste. Then you let it rest, and taste again.

:::{prf:algorithm} From the retrieval to the filter
:label: ftm-flat-prior-alg

**Input:** the retrieval of [15.1](#ftm-optimal-estimation-alg).

1. Keep one unknown, the gas. Put the ground into the noise, with the mean and covariance of the scene ([Step 1](#ftm-flat-prior-step-1)).
2. Drop the guess: make it infinitely wide ([Step 2](#ftm-flat-prior-step-2)).
3. Stop after one step ([Step 3](#ftm-flat-prior-step-3)).
:::

(ftm-flat-prior-same)=
## They are the same

Here's one step of the retrieval again, from a state $\mathbf{x}_0 = \mathbf{x}_a$:

$$
\begin{aligned}
\mathbf{x}_1 &= \mathbf{x}_a + \hat{\mathbf{S}} \, \mathbf{J}^\top \mathbf{R}^{-1} \big( \mathbf{y} - \mathbf{F}(\mathbf{x}_a) \big)
\\
\hat{\mathbf{S}} &= \big( \mathbf{J}^\top \mathbf{R}^{-1} \mathbf{J} + \mathbf{S}_a^{-1} \big)^{-1}
\end{aligned}
$$ (ftm-flat-prior-eq-step)

Now fill in the simplest thing for every letter.

| In the retrieval | In the filter |
|:--|:--|
| the state $\mathbf{x}$ | the plume's gas alone, $\alpha$ |
| the guess $\mathbf{x}_a$ | no plume, 0 |
| its width $\mathbf{S}_a$ | infinite, so $\mathbf{S}_a^{-1} = 0$ |
| the model at the guess, $\mathbf{F}(\mathbf{x}_a)$ | the average ground, $\boldsymbol{\mu}$ |
| the slope $\mathbf{J}$ | the fingerprint of methane, $\mathbf{a}$ |
| the noise $\mathbf{R}$ | the covariance of the whole scene, $\boldsymbol{\Sigma}$ |

$\mathbf{J}$ is a single column now, so $\hat{\mathbf{S}}$ is a single number, and we can divide by it:

:::{important} One gas, one step, no guess

$$
\begin{aligned}
\hat{\alpha} &= \frac{\mathbf{a}^\top \boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu})}{\mathbf{a}^\top \boldsymbol{\Sigma}^{-1} \mathbf{a}}
\\[0.6em]
\hat{\mathbf{S}} &= \frac{1}{\mathbf{a}^\top \boldsymbol{\Sigma}^{-1} \mathbf{a}}
\end{aligned}
$$ (ftm-flat-prior-eq-filter)

That's the matched filter of [12.1](#ftm-matched-filter-step-3), and $\hat{\mathbf{S}}$ is its $\sigma_\alpha^2$.
:::

So the filter isn't a trick beside the physics. It's what the physics gives you when you leave things out. Let's put them back, one at a time.

(ftm-flat-prior-back)=
## Put the pieces back

(ftm-flat-prior-step-1)=
### Step 1: The ground, in the state or in the noise

The retrieval of 15.1 had the ground in its state: brightness, tilt, bend. The filter has it in its noise. That looks like a big difference. Is it?

Describe the ground by patterns $\mathbf{G}$, a column each. A pixel has some amount $\mathbf{c}$ of each pattern, and over the scene the amounts have the covariance $\mathbf{S}_c$. What's left is the instrument's noise $\mathbf{N}$. Now there are two ways to go on:

- **In the state**: retrieve the gas *and* $\mathbf{c}$. The guess for $\mathbf{c}$ is $\mathbf{S}_c$, and the noise is $\mathbf{N}$.
- **In the noise**: retrieve the gas alone. The noise is $\mathbf{N} + \mathbf{G} \mathbf{S}_c \mathbf{G}^\top$.

The gas comes out the same:

:::{important} A nuisance can move

$$
\begin{aligned}
&\text{state } (\alpha, \mathbf{c}), \; \mathbf{R} = \mathbf{N}
\\
\Longleftrightarrow \quad &\text{state } \alpha, \; \mathbf{R} = \mathbf{N} + \mathbf{G} \mathbf{S}_c \mathbf{G}^\top
\end{aligned}
$$ (ftm-flat-prior-eq-move)

It's exact when the model is a straight line and everything is Gaussian. In linear algebra it's the Woodbury identity. In statistics it's "integrate out what you don't care about".
:::

We did both on the desert, with the scene's own patterns and their spread. The weights agree to 11 digits.

::::{figure}
:label: fig-ftm-flat-prior-twins

:::{anywidget} figures/flat_prior.mjs
:css: figures/start.css

{
  "figure": "twins",
  "alt": "The noise of the reading against the number of ground patterns, from 1 to 30. With one or two patterns it's above 900 ppm m, with six 313, with thirty 294. If each pattern may be anything, the curve rises again after eight patterns, to 343 with thirty. The matched filter of chapter 12 has 281"
}
:::

Point at a number of patterns.
::::

With six patterns the noise is 313 ppm·m, close to the filter's 281. The filter simply has all 56 patterns. Look at the other curve, too. There we don't say how large each pattern usually is, so every pattern may be anything. Up to eight patterns that hardly matters. After that each new pattern can copy a bit of methane, and the noise goes up again: 343 with thirty. **Knowing how much the ground usually varies is a guess, and a useful one.** The filter has it built in, in $\boldsymbol{\Sigma}$. So it does have a guess. It's about the ground, and none is about the gas.

(ftm-flat-prior-step-2)=
### Step 2: A guess for the gas

Now say that the plume is 0, give or take $s_a$. With one gas the averaging kernel is one number, the same for every pixel:

$$
\begin{aligned}
a &= \frac{s_a^2}{s_a^2 + \sigma_\alpha^2}
\end{aligned}
$$ (ftm-flat-prior-eq-share)

::::{figure}
:label: fig-ftm-flat-prior-dial

:::{anywidget} figures/flat_prior.mjs
:css: figures/start.css

{
  "figure": "dial",
  "alt": "A map of seven by three kilometres of desert with plumes from the circles H and I. With a guess of 422 ppm m the whole map is paler, every pixel keeps 69 percent of its reading, and plume H holds 86 kilograms in place of 125. With a guess of anything the map is the matched filter's"
}
:::

Move the guess all the way to the right, then back. Point at a pixel.
::::

The guess dims the whole map, and that's all it does. A pixel that stood 8 noises above the ground still does, because the ground's noise shrinks by the same factor. So with one gas a guess for it **doesn't find a single plume more or less**. It only makes them smaller: with $s_a = 1.5\,\sigma_\alpha$, plume H goes from 125 kg to 86.

That's why the filter does without. If you want kilograms in the end, don't shrink. A guess starts to pay when it knows something that differs from pixel to pixel: gas can't be negative, few pixels have any, a neighbour has some. The first two are [13.5](#ftm-sparse).

(ftm-flat-prior-step-3)=
### Step 3: More than one step

Strong plumes bend the light's law, and one step falls short. Here we keep the filter's noise $\boldsymbol{\Sigma}$ and take more steps.

::::{figure}
:label: fig-ftm-flat-prior-steps

:::{anywidget} figures/flat_prior.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "The share of the gas that is read, against the gas that's there. One step reads all of it up to 1000 ppm m, 94 percent at 10000 and 77 at 50000. Two steps read more than 99 percent everywhere, and three steps all of it"
}
:::

Point at an amount.
::::

Two steps are enough for anything that a camera like this will see. In the desert the 177 richest pixels go from 3,340 ppm·m on average to 3,441, which is 3 % more. The richest of all goes from 6,770 to 7,220. In clean pixels nothing changes, and the noise stays the same. So take the second step for strong plumes. It's nearly free.

(ftm-flat-prior-full)=
## All of it: the full retrieval

Last, give up the scene altogether. Each pixel is on its own. Its state is the plume's gas, the water vapour of the air, and five smooth shapes for its ground. The noise is the instrument's alone. [15.3](#ftm-together) explains this state, and here we only look at what it does.

::::{figure}
:label: fig-ftm-flat-prior-duel

:::{anywidget} figures/flat_prior.mjs
:css: figures/start.css

{
  "figure": "duel",
  "alt": "The same piece of desert from the matched filter and from the full retrieval. Both show the two long plumes from H and I and the small ones at J and K. The full retrieval has more stripes, and a broad patch of false gas at the eastern edge"
}
:::

Two roads to the same plumes. One has learned the scene, and the other has never seen it.
::::

| | Matched filter | Full retrieval |
|:--|--:|--:|
| what it has to learn from the scene | 56 means, 1,596 covariances | nothing |
| clean ground reads, on average | 0 by construction | −2,300 ppm·m |
| it scatters by | 281 ppm·m | 420 ppm·m |
| … with a zero for each detector column | 218 | 321 |
| the error bar it gives | 281 | 178 |

It works: the plumes are there. All we took from the neighbours is one zero for the whole map, the middle of the clean ground. That's a good check of chapter 12, though not a fully independent one: both use the same picture and the same light model.

But it's noisier, its level is wrong, and its error bar is too small by more than half. What's left over after the fit is 22 times larger than the noise allows (its square, that is). So the light model is off by four or five noises in a typical channel. The suspects are the lines, the Sun's spectrum, the calibration, and minerals that five smooth shapes don't know. We can't tell them apart here, but we can sort them by what they do:

- **What's the same in every pixel moves the level.** The filter has put it into $\boldsymbol{\mu}$ without knowing what it is. The retrieval has to explain it with gas, and that's probably most of the −2,300, 14 % of the air's methane. (A smaller part is real. This desert lies high enough to have 2.5 % less air above it than our model thinks, and that's worth about 420 ppm·m.)
- **What changes from pixel to pixel makes the scatter.** The stripes of the detector are a part of it: with a zero for each column 420 becomes 321. The filter has learned the rest in $\boldsymbol{\Sigma}$, and the retrieval hasn't.

The retrieval's error bar knows about neither, only about the noise of the instrument.

And the kilograms? Each plume over the same pixels, those that the filter picks, with the zeros of the columns taken out:

| Plume | Matched filter | Full retrieval | Carbon Mapper |
|:--|--:|--:|--:|
| D | 405 kg | 472 kg | 458 kg |
| I | 230 kg | 218 kg | 229 kg |
| H | 125 kg | 115 kg | 215 kg |
| G | 38 kg | 38 kg | 70 kg |

The two agree within 17 %. Don't compare too closely with the last column, because how far you follow a plume changes its mass a lot ([12.2](#ftm-target-step-4)). For H and G Carbon Mapper finds nearly twice as much.

(ftm-flat-prior-when)=
## When is the filter good enough?

The filter's strength is the scene. So take the scene away.

**Few clean pixels.** Let the filter learn from a small piece of desert.

::::{figure}
:label: fig-ftm-flat-prior-few

:::{anywidget} figures/flat_prior.mjs
:css: figures/start.css

{
  "figure": "few",
  "alt": "The noise of the matched filter against the number of clean pixels it has learned from. With 60 pixels it's 1100 ppm m, with 100 it's 430, with 1000 it's 290. The full retrieval is a flat line at 420. The two cross at 100 pixels"
}
:::

The line of the retrieval is flat, because it doesn't learn.
::::

They cross at about 100 pixels, which is not quite twice the number of channels. A narrow strip, a small island, one kind of roof: there the retrieval scatters less. ([12.3](#ftm-covariance) has ways to get by with fewer.)

**Gas everywhere.** We added 1,000 ppm·m to *every* pixel on the computer. The filter read 0 of it. It took the gas for ground, because every clean pixel had it. The retrieval read 985. So if all the air over a region has more methane than last week, the filter is blind to it.

| You want | Use | Because |
|:--|:--|:--|
| to find plumes in a large scene | the filter | it has learned the model's errors, and it's one sum per pixel |
| the kilograms of a strong plume | the filter with a second step | one step misses 6 % at 10,000 ppm·m |
| plumes in a tiny or patchy scene | the retrieval, or a filter with a simpler covariance | too few pixels to learn from |
| a change in the methane of all the air | the retrieval | the filter calls it ground. But the level itself is 10 to 14 % off ([15.3](#ftm-together)) |
| water, haze or the ground as well | the retrieval | the filter has one number |
| an error bar you can believe | the filter, or a retrieval with $\mathbf{R}$ from the scene | the noise of the instrument isn't the whole error |

(ftm-flat-prior-code)=
## The code

A small made-up desert, as in 12.1, but in logarithms. First the filter of `radtrax` against one step of a retrieval. Then the ground in the state.

:::{dropdown} One calculation, three ways to write it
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

# the fingerprint: the share of the light that 1 ppm m takes
a = -2e-5 * sum(d * np.exp(-0.5 * ((nm - c) / 6) ** 2) for c, d in ((2203, 0.4), (2301, 0.6), (2323, 0.7), (2370, 1.0)))

# ln(light): three patterns of the ground, the instrument's noise, and a plume
G = np.stack([1 + 0 * u, u, u**2], 1)                          # (B, 3)
spread = np.array([0.1, 0.006, 0.004])
H, W, sigma = 60, 80, 0.003
gas = np.zeros((H, W))
gas[28:32, 20:60] = np.linspace(4000, 500, 40)                 # ppm m
y = 1.6 + (spread * rng.normal(size=(H, W, 3))) @ G.T + sigma * rng.normal(size=(H, W, 56)) + gas[..., None] * a

# 1. the matched filter
clean = y[gas == 0][None]                                      # (1, N, B)
mu, cov = estimate_mean(clean), estimate_cov_empirical(clean, estimate_mean(clean))
filtered = np.asarray(apply_image(y, mu, cov, a))


# 2. one step of a retrieval, for any Jacobian, noise and guess
def one_step(y, mu, J, R, S_a_inv):
    P = np.linalg.solve(R, J)                                  # R⁻¹ J                (B, D)
    S = np.linalg.inv(J.T @ P + S_a_inv)                       # the posterior        (D, D)
    return (y - mu) @ P @ S, S                                 # the state, and its covariance


x, S = one_step(y, np.asarray(mu), a[:, None], np.asarray(cov.as_matrix()), np.zeros((1, 1)))
print("no guess:     the two maps differ by", f"{np.abs(x[..., 0] - filtered).max():.0e}", "ppm m")
print("error bars:  ", f"{np.sqrt(S[0, 0]):.1f} and {float(score_std(cov, a)):.1f} ppm m")

# 3. the ground in the noise, or in the state with the same spread
N = sigma**2 * np.eye(56)
outside, _ = one_step(y, 1.6, a[:, None], N + (G * spread**2) @ G.T, np.zeros((1, 1)))
inside, _ = one_step(y, 1.6, np.c_[a, G], N, np.diag(np.r_[0, 1 / spread**2]))
print("ground moved: the two maps differ by", f"{np.abs(outside[..., 0] - inside[..., 0]).max():.0e}", "ppm m")

# 4. a guess for the gas shrinks plume and noise alike
s_a = 1.5 * np.sqrt(S[0, 0])
shrunk, _ = one_step(y, np.asarray(mu), a[:, None], np.asarray(cov.as_matrix()), np.full((1, 1), s_a**-2))
for name, m in (("no guess", x[..., 0]), ("a guess", shrunk[..., 0])):
    print(f"{name:9s} the plume holds {m[gas > 0].sum() / gas.sum():.2f} of its gas,"
          f" and its first pixels stand {m[28:32, 20].mean() / m[gas == 0].std():.1f} noises above the ground")
```
:::

(ftm-flat-prior-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a straight line, for moving the ground into the noise | strong plumes, or much more water | the two ways differ a little | keep it in the state, and take steps |
| the ground's amounts are Gaussian | a scene of fields and roofs | long tails, false finds | several grounds, [13.1](#ftm-clusters) |
| clean pixels teach us the noise | the plume is in them | the filter learns to ignore gas | mask it, [13.4](#ftm-two-passes) |
| the model's errors are the same everywhere | new kinds of ground, haze | a filter that worked here fails there | a retrieval that knows the cause |
| zero is the clean ground | gas lies over the whole scene | nothing at all | a retrieval, as above |

If you remember one thing: **the filter is a retrieval that has learned its noise from the scene.**

Next, in [15.3](#ftm-together), we go to green fields, where water, crops and methane all pretend to be each other.

(ftm-flat-prior-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\alpha$, $\hat\alpha$ | the plume's gas, and what we read | $\mathbb{R}$ | ppm·m |
| $\mathbf{a}$ | methane's fingerprint: the slope of the logarithm of the light | $\mathbb{R}^{D_b}$ | 1/(ppm·m) |
| $\boldsymbol{\mu}$, $\boldsymbol{\Sigma}$ | mean and covariance of clean ground, in logarithms | $\mathbb{R}^{D_b}$, $\mathbb{R}^{D_b \times D_b}$ | — |
| $\mathbf{G}$, $\mathbf{c}$ | patterns of the ground, and how much of each a pixel has | $\mathbb{R}^{D_b \times D_c}$, $\mathbb{R}^{D_c}$ | — |
| $\mathbf{S}_c$ | how much those amounts vary over the scene | $\mathbb{R}^{D_c \times D_c}$ | — |
| $\mathbf{N}$ | the instrument's own noise | $\mathbb{R}^{D_b \times D_b}$ | — |
| $s_a$ | the width of a guess for the gas | $\mathbb{R}_{>0}$ | ppm·m |
| $a$ | the share of the answer that is data | $[0, 1]$ | — |
| $\sigma_\alpha$ | the noise of the filter | $\mathbb{R}_{>0}$ | ppm·m |

The other symbols are those of [15.1](#ftm-optimal-estimation-words).

:::

:::{dropdown} Words

- **Flat prior**: a guess that finds every value equally likely. It's what you get when its width goes to infinity.
- **Nuisance**: something that changes the light and that you don't want to know. Here, the ground.
- **Marginalise**: take a nuisance out of the state and put its spread into the noise.
- **Woodbury identity**: the line of algebra that shows that both ways give the same.
:::

Rodgers' book [@rodgers2000] has both forms of the retrieval, and the filter goes back to Funk and others [@funk2001] and Thompson and others [@thompson2015]. In radtrax the two live in [the matched filter](https://jejjohnson.github.io/radtrax/matched-filter/) and [the variational retrieval](https://jejjohnson.github.io/radtrax/var3d/). The fits and the drawing code are in GeoBench, in [`reports/ftm-retrieval/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-retrieval). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
