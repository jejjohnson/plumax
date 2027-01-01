---
title: "15.1 · Optimal estimation: prior, Jacobian, posterior"
subtitle: "Follow the methane · find the gas"
short_title: "15.1 Optimal estimation"
description: "The light model of chapter 9 goes from the gas to the light. Here we turn it around: start from a guess about the air, compare, and walk to the best explanation, with an error bar. And we ask how much of the answer came from the light, and how much from the guess."
label: "ftm-optimal-estimation"
date: "2027-01-01"
keywords: ["methane", "optimal estimation", "retrieval", "prior", "Jacobian", "averaging kernel", "degrees of freedom", "Gauss-Newton", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A retrieval mixes two opinions: what you expected, and what the light says. The one with the smaller error bar gets the larger say. If you expect clean air within 1 % and look at a plume of 3,000 ppm·m, one pixel of a good spectrometer answers 1,470 ± 120. The error bar is tidy, and the answer is half of the truth. With a wide guess it's 3,000 ± 170. So we learn to do it right: how to walk to the best answer when the light bends (three steps are enough for 30,000 ppm·m), how to get the error bar, and how to read the *averaging kernel*, which says how much of an answer is data. At the end we ask for a profile of ten layers, and find that our instrument knows 1.2 numbers about it.

+++

(ftm-optimal-estimation-problem)=
## The problem

The [matched filter](#ftm-matched-filter) finds gas by comparing a pixel with its neighbours. It needs a scene. But in [chapter 9](#ftm-sun-to-sensor) we built a model that computes the light from the air itself. If we can go from the air to the light, we should be able to go back, with one pixel and nobody next to it.

There's a catch. Many kinds of air make nearly the same light. A bit more methane and slightly darker ground look almost alike. **Which one do you choose, and how sure can you be?**

You know this from the ocean. An altimeter passes a place once, and a model has an opinion about the sea level there, too. Nobody throws one of them away. You take a weighted average, and the weights come from the two error bars. That's optimal interpolation, or one step of a Kalman filter. An atmospheric retrieval is the same calculation, and there it's called **optimal estimation** [@rodgers2000].

### Running example: a column of air

We make the pixel up, so that we know the truth. Everything else is real:

| | |
|:--|:--|
| air | the standard atmosphere in 49 layers, with 1.9 ppm of methane |
| all its methane | as much as 16,800 ppm·m in the lowest kilometre of the model (16,000 right at the ground, as in [8.2](#ftm-where-it-bends)) |
| channels | 56, from 2,110 to 2,390 nm, each 5.3 nm wide, like Tanager-1's |
| Sun | 41° from straight up, as over the desert of [chapter 12](#ftm-matched-filter) |
| noise | 0.2 to 0.5 % of the light, as we measured it over that desert |
| ground | the desert's middle brightness, tilt and bend |

We want the extra methane of a plume at the ground. The retrieval doesn't know the ground either. So the **state** $\mathbf{x}$ has four numbers: the gas, and the ground's brightness, tilt and bend.

(ftm-optimal-estimation-idea)=
## The idea

**ELI5: a doctor with a first idea.** You walk in, and the doctor thinks "probably healthy". Then the tests come back. If a test is sharp, they believe the test. If it's blurry, they stay close to the first idea. And a good doctor says which part of the verdict came from the tests.

:::{prf:algorithm} Optimal estimation
:label: ftm-optimal-estimation-alg

**Input:** the light $\mathbf{y}$ and its noise $\mathbf{R}$, a light model $\mathbf{F}$, a guess $\mathbf{x}_a$ and its covariance $\mathbf{S}_a$.

1. Write down the cost of an answer: how far from the light, and how far from the guess ([Step 1](#ftm-optimal-estimation-step-1)).
2. Start at the guess. Draw a straight line through the model there, jump to the best answer for that line, and repeat ([Step 2](#ftm-optimal-estimation-step-2)).
3. At the end, read the error bar off the last line ([Step 3](#ftm-optimal-estimation-step-3)).
4. Ask how much of the answer is data ([Step 4](#ftm-optimal-estimation-step-4)).
:::

(ftm-optimal-estimation-compromise)=
## The compromise

(ftm-optimal-estimation-step-1)=
### Step 1: Two opinions

Take one unknown first, the gas. The guess says 0, give or take $s_a$. The light says 3,000, give or take $\sigma$. For our pixel $\sigma$ is 170 ppm·m.

::::{figure}
:label: fig-ftm-optimal-estimation-opinions

:::{anywidget} figures/optimal_estimation.mjs
:css: figures/start.css

{
  "figure": "opinions",
  "alt": "Three bell curves on an axis of methane. The guess sits at 0 with a width of 168, the light at 3000 with a width of 168, and the answer halfway at 1500 with a width of 119. With a wider guess the answer moves to the light"
}
:::

Move the width of the guess. It starts at 1 % of the air's methane, which is how much clean air changes.
::::

The answer is a weighted average:

$$
\begin{aligned}
\hat{x} &= x_a + a \, (x_\text{light} - x_a),
&\quad
a &= \frac{s_a^2}{s_a^2 + \sigma^2}
\end{aligned}
$$ (ftm-optimal-estimation-eq-scalar)

$a$ is the share of the data. Equal error bars give $a = 1/2$. A guess 1.5 times as wide as the noise gives 0.69, so the answer holds 70 % of the plume.

**Look at the trap.** "The air is clean within 1 %" sounds like a careful guess, and for most pixels it's true. But then there's a plume, and the retrieval reports half of it. The number doesn't warn you: its error bar is even *smaller* than the light's.

With more unknowns and more channels it's the same idea. Every possible answer gets a cost:

:::{important} The cost of an answer

$$
\begin{aligned}
\mathcal{J}(\mathbf{x}) =\;& \tfrac{1}{2} \lVert \mathbf{y} - \mathbf{F}(\mathbf{x}) \rVert^2_{\mathbf{R}^{-1}}
\\
&+ \tfrac{1}{2} \lVert \mathbf{x} - \mathbf{x}_a \rVert^2_{\mathbf{S}_a^{-1}}
\end{aligned}
$$ (ftm-optimal-estimation-eq-cost)

The first line asks how many noises the model is away from the light. The second asks how many error bars the answer is away from the guess. $\lVert \mathbf{v} \rVert^2_{\mathbf{M}}$ is short for $\mathbf{v}^\top \mathbf{M} \mathbf{v}$.
:::

Here $\mathbf{y}$ is the logarithm of the light, because gas takes a *share* of it ([12.2](#ftm-target-step-3)). $\mathbf{R}$ has the noise of each channel on its diagonal, squared.

(ftm-optimal-estimation-step-2)=
### Step 2: Walk

If $\mathbf{F}$ were a straight line, one formula would give the lowest cost. It isn't: a strong line that is dark already can't get much darker ([8.2](#ftm-where-it-bends)). So we do what you'd do on a curved hillside in fog. Feel the slope where you stand, pretend the hill goes on like that, walk to the bottom of the pretended hill, and feel again. That's Gauss and Newton's method:

:::{important} One step

$$
\begin{aligned}
\mathbf{x}_{i+1} = \mathbf{x}_i + \hat{\mathbf{S}}_i \big[ &\mathbf{J}_i^\top \mathbf{R}^{-1} (\mathbf{y} - \mathbf{F}(\mathbf{x}_i))
\\
&- \mathbf{S}_a^{-1} (\mathbf{x}_i - \mathbf{x}_a) \big]
\\[0.5em]
\hat{\mathbf{S}}_i = \big( \mathbf{J}_i^\top &\mathbf{R}^{-1} \mathbf{J}_i + \mathbf{S}_a^{-1} \big)^{-1}
\end{aligned}
$$ (ftm-optimal-estimation-eq-step)

$\mathbf{J}_i$ is the **Jacobian**, the slope of the model at $\mathbf{x}_i$: a row for each channel, a column for each unknown. JAX gives it, as in [9.5](#ftm-slopes).
:::

The first part in the brackets pulls towards the light, and the second pulls back to the guess. $\hat{\mathbf{S}}$ turns the pull into a distance.

Let's do it for a plume of 30,000 ppm·m, which is more methane than in all the air above it. The guess is no plume, give or take 50,000.

::::{figure}
:label: fig-ftm-optimal-estimation-walk

:::{anywidget} figures/optimal_estimation.mjs
:css: figures/start.css

{
  "figure": "walk",
  "alt": "Dots show the light that arrived in 56 channels, against the same ground without gas. They dip to 63 percent near 2370 nanometres. At the guess the line of the model is smooth and rises from 93 to 112 percent, because the guess has no tilt or bend for the ground. After one step it's close, with 25400 ppm m. After two it goes through the dots"
}
:::

Press on, step by step.
::::

| Step | Gas | Cost |
|:--|--:|--:|
| the guess | 0 | 127,000 |
| 1 | 25,400 | 1,600 |
| 2 | 29,900 | 22.6 |
| 3 | 29,950 | 22.1 |

The first step stops short. At the guess the lines are still bright, so the slope is steep there, and the straight line thinks that it takes less gas to get this dark. After three steps we've arrived. The answer is 29,950 ± 220, and the truth was 30,000.

**Is 22 a good cost?** With 56 channels and 4 unknowns, noise alone leaves about $(56 - 4)/2 = 26$, give or take 5. So yes: what's left is noise. That check comes for free, and [15.3](#ftm-together) shows what it looks like when it fails.

(ftm-optimal-estimation-trust)=
## Can you trust it?

(ftm-optimal-estimation-step-3)=
### Step 3: The error bar

The matrix $\hat{\mathbf{S}}$ at the last step is the covariance of the answer, the **posterior**. The square root of its first entry on the diagonal is the gas's error bar.

An error bar makes a promise: in about 68 of 100 cases the truth is inside. We made 4,000 pixels with the same plume and new noise in each, and counted.

::::{figure}
:label: fig-ftm-optimal-estimation-honest

:::{anywidget} figures/optimal_estimation.mjs
:css: figures/start.css

{
  "figure": "honest",
  "alt": "Sixty pixels with a plume of 3000 ppm m, each a dot with an error bar. With a guess for clean air all lie near 1470, and no bar reaches the truth. With a wide guess they scatter around 3000, and about two thirds of the bars reach it"
}
:::

Switch to the wide guess.
::::

| The truth | Guess: 0 ± 168 | inside | Guess: 0 ± 50,000 | inside |
|--:|--:|--:|--:|--:|
| 0 | 0 ± 119 | 84 % | 0 ± 168 | 69 % |
| 500 | 250 ± 119 | 6 % | 501 ± 169 | 68 % |
| 1,000 | 498 ± 119 | 0 % | 1,001 ± 170 | 67 % |
| 3,000 | 1,467 ± 120 | 0 % | 2,998 ± 174 | 69 % |
| 10,000 | 4,655 ± 122 | 0 % | 9,999 ± 188 | 68 % |

So the narrow guess breaks its promise as soon as there's a real plume. Is it a bad guess, then? No, it's a guess for other pixels. We also made 4,000 pixels of *clean* air, where the methane really changes by 1 %. There the narrow guess keeps its promise, with 68 % inside, and it's typically 119 ppm·m off where the wide one is 165 off.

**The guess is part of the measurement.** Its error bar has to describe the thing you look for. If you look for plumes, the guess must allow plumes.

(ftm-optimal-estimation-step-4)=
### Step 4: How much of it is data?

For one unknown that was the number $a$. For many it's a matrix:

:::{important} The averaging kernel

$$
\begin{aligned}
\mathbf{A}_k &= \hat{\mathbf{S}} \, \mathbf{J}^\top \mathbf{R}^{-1} \mathbf{J}
\\[0.4em]
\hat{\mathbf{x}} &\approx \mathbf{x}_a + \mathbf{A}_k (\mathbf{x} - \mathbf{x}_a) + \text{noise}
\end{aligned}
$$ (ftm-optimal-estimation-eq-kernel)

Column $l$ says what the answer does if unknown $l$ really changes by one. If $\mathbf{A}_k$ is the identity, the light decides everything. If it's zero, you get your guess back.
:::

**Check a limit.** Make the guess infinitely wide, $\mathbf{S}_a^{-1} \to \mathbf{0}$. Then $\hat{\mathbf{S}}$ is the inverse of $\mathbf{J}^\top \mathbf{R}^{-1} \mathbf{J}$, and $\mathbf{A}_k = \mathbf{I}$.

To see it at work, ask for too much. We cut the air into ten layers and make the methane of each layer an unknown, next to the ground's three. The guess is today's methane, each layer give or take 10 %, and layers that are close go up and down together. Then we put 30 % more methane into one layer. Where does the answer put it?

::::{figure}
:label: fig-ftm-optimal-estimation-smear

:::{anywidget} figures/optimal_estimation.mjs
:css: figures/start.css

{
  "figure": "smear",
  "alt": "Ten layers of air, the ground at the bottom. The truth is a long bar in one layer, 30 percent more methane. The answer is short bars in all ten layers for channels of 5.3 nanometres. For channels of 0.25 nanometres the answer is bunched in the lowest 6 kilometres, with 31 percent of it in the right layer"
}
:::

Pick the layer. Then switch to an instrument with colours twenty times finer.
::::

Our instrument spreads the gas over the whole column. Of the gas in the lowest kilometre, 14 % ends up there. But look at the sum: the *column* gets 107 % of it. For gas above 20 km it's 66 %. So it can't say where the methane is, and it can say quite well how much there is low down, where the plumes are.

How many numbers does it know? Add up the diagonal of $\mathbf{A}_k$. That's the **degrees of freedom for signal**, and for our ten layers it's 1.2. TROPOMI's colours are fine enough to see the *shape* of a line, and a line from thin air high up is narrower than one from the ground ([7.2](#ftm-voigt-tables)). An instrument like that, with 0.5 % noise, knows 2.5 numbers.

| Each layer's guess | 5.3 nm: numbers known | column, before → after | 0.25 nm: numbers known | column, after |
|:--|--:|--:|--:|--:|
| ± 3 % | 0.8 | 2.0 % → 1.0 % | 1.7 | 0.19 % |
| ± 10 % | 1.2 | 6.6 % → 1.3 % | 2.5 | 0.24 % |
| ± 30 % | 1.8 | 20 % → 1.6 % | 3.1 | 0.27 % |

The count depends on the guess as well. If you say that you know nothing, the light has more to teach you. So never report the degrees of freedom without the guess.

**That's why we have asked for one number so far.** With channels of 5 nm, one number about the methane is about what there is.

(ftm-optimal-estimation-code)=
## The code

`run_gauss_newton` in `radtrax` walks. It wants a list of misfits, the light's and the guess's, each divided by its error bar. Then the cost is half the sum of their squares. The block runs as it is, on `synthetic_table()`, a made-up spectrum that comes with `radtrax`. So its numbers aren't the ones on this page.

:::{dropdown} A retrieval with a guess, an error bar and an averaging kernel
```python
import jax
import jax.numpy as jnp
import numpy as np
from radtrax import ForwardModel
from radtrax.atmosphere import ViewingGeometry, afgl_us_standard
from radtrax.instrument import BandInstrument
from radtrax.retrieval.var3d import run_gauss_newton
from radtrax.solvers import BeerLambert
from radtrax.spectroscopy import TableOpacity
from radtrax.spectroscopy.synthetic import synthetic_table
from radtrax.surface import Lambertian

jax.config.update("jax_enable_x64", True)

air = afgl_us_standard(gases=("CH4",)).with_vmr("CH4", 1.9e-6)
opacity = TableOpacity.from_datasets({"CH4": synthetic_table().isel(wavenumber=slice(None, None, 10))})
centres = jnp.arange(2303.0, 2350.0, 2.5)                       # nm
bands = jnp.exp(-4 * jnp.log(2) * ((1e7 / opacity.nu_cm - centres[:, None]) / 2.5) ** 2)
light = ForwardModel(opacity, BeerLambert(), BandInstrument(opacity.nu_cm, bands / bands.sum(1, keepdims=True)))
angles = ViewingGeometry.from_angles(41.5, 2.7)
ppm_m = 1e-6 * 101325 / (8.314 * 288.15)                        # mol m⁻² in 1 ppm m
u = (centres - centres.mean()) / 23                             # -1 ... 1


def F(x):                                                       # x: gas in 1,000 ppm m, brightness, tilt
    wet = light(air.add_column("CH4", 1000 * x[0] * ppm_m), Lambertian(1.0), angles)
    return jnp.log(wet) + x[1] + x[2] * u                       # (B,)


truth = jnp.array([8.0, -0.7, 0.03])
sigma = 0.003                                                   # of the light, each channel
y = F(truth) + sigma * np.random.default_rng(0).normal(size=len(centres))


def retrieve(x_a, s_a):
    misfits = lambda x: jnp.concatenate([(y - F(x)) / sigma, (x - x_a) / s_a])
    x = jnp.asarray(run_gauss_newton(residual_fn=misfits, initial_state=x_a).state)
    J = jax.jacfwd(F)(x)                                        # (B, 3)
    H = J.T @ J / sigma**2                                      # what the light knows
    S = jnp.linalg.inv(H + jnp.diag(s_a**-2.0))                 # the posterior's covariance
    return x, jnp.sqrt(jnp.diag(S)), S @ H, 0.5 * (misfits(x) ** 2).sum()


for s in (0.1, 1.0, 100.0):                                     # how wide the guess for the gas is
    x, sd, A, cost = retrieve(jnp.array([0.0, -0.5, 0.0]), jnp.array([s, 5.0, 5.0]))
    print(f"guess 0 ± {1000 * s:7,.0f}: {1000 * x[0]:6,.0f} ± {1000 * sd[0]:3.0f} ppm m,"
          f" {100 * A[0, 0]:3.0f} % data, cost {cost:.0f}")
```
:::

Look at the last column of the output. With a guess that's far too narrow the cost goes up. So the cost can warn you, if you look at it. On this page's pixels a plume of 3,000 ppm·m under the narrow guess adds 80 to a cost of 26, which is hard to miss. One of 1,000 adds only 9, and the cost goes up and down by 5 from pixel to pixel anyway.

(ftm-optimal-estimation-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the guess allows the truth | plumes, with a guess for clean air | small answers with tidy error bars | widen the guess, and show the averaging kernel |
| the light model is right | always a little: lines, the Sun, haze | a cost much larger than the noise allows | [15.3](#ftm-together) |
| the ground is flat, tilted or bent | crops, roofs, minerals | gas that follows the fields | more shapes, or a scene's own: [15.3](#ftm-together) |
| the noise is known, channel by channel | stripes, a warm detector | error bars that are too small | learn $\mathbf{R}$ from the scene: [15.2](#ftm-flat-prior) |
| the hill has one valley | very strong plumes with a far-off start | the walk jumps about | shorter steps (Levenberg and Marquardt) |

If you remember one thing: **ask of every answer how much of it is the guess.**

Next, in [15.2](#ftm-flat-prior), we take the guess away, allow one step only, and get an old friend back.

(ftm-optimal-estimation-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}$, $\hat{\mathbf{x}}$ | the state, and its best value: gas and ground | $\mathbb{R}^{D_x}$ | ppm·m, and — for the ground |
| $\mathbf{x}_a$, $\mathbf{S}_a$ | the guess and its covariance | $\mathbb{R}^{D_x}$, $\mathbb{R}^{D_x \times D_x}$ | as $\mathbf{x}$, and squared |
| $\mathbf{y}$ | the logarithm of the light in each channel | $\mathbb{R}^{D_b}$ | — |
| $\mathbf{R}$ | the covariance of the noise of $\mathbf{y}$ | $\mathbb{R}^{D_b \times D_b}$ | — |
| $\mathbf{F}$, $\mathbf{J}$ | the light model and its slope | $\mathbb{R}^{D_x} \to \mathbb{R}^{D_b}$, $\mathbb{R}^{D_b \times D_x}$ | —, 1 per unit of $\mathbf{x}$ |
| $\hat{\mathbf{S}}$ | the covariance of the answer | $\mathbb{R}^{D_x \times D_x}$ | as $\mathbf{x}$, squared |
| $\mathbf{A}_k$ | the averaging kernel | $\mathbb{R}^{D_x \times D_x}$ | — |
| $s_a$, $\sigma$, $a$ | for one unknown: width of the guess, noise of the light's answer, share of the data | $\mathbb{R}_{>0}$ | ppm·m, ppm·m, — |

:::

:::{dropdown} Words

- **Retrieval**: going back from the light to the air.
- **State**: the list of numbers you want to know, the ones you don't care about included.
- **Prior**: the guess before the light arrives, with its error bar. **Posterior**: what you know after.
- **Jacobian**: a table of slopes, each channel against each unknown.
- **Averaging kernel**: a table that says how the answer moves when the truth moves.
- **Degrees of freedom for signal**: how many independent numbers the light has taught you.
:::

Rodgers' book [@rodgers2000] is the source of all of this. Frankenberg and others [@frankenberg2005] brought it to methane and carbon dioxide from space, and Thompson and others [@thompson2018] to imaging spectrometers. The same method for whole maps is in radtrax, in [the variational retrieval](https://jejjohnson.github.io/radtrax/var3d/). The fits and the drawing code are in GeoBench, in [`reports/ftm-retrieval/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-retrieval).
