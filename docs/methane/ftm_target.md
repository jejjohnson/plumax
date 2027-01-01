---
title: "12.2 · The target: unit absorption, linear or finite plume"
subtitle: "Follow the methane · find the gas"
short_title: "12.2 The target"
description: "The matched filter looks for a shape, and this page makes that shape. It depends on the Sun, on the methane that's in the air anyway, and on where the channels sit. We compute it, compare it with what a satellite saw over leaking wells, and see why the logarithm of the light is the better thing to filter."
label: "ftm-target"
date: "2026-12-31"
keywords: ["methane", "matched filter", "unit absorption spectrum", "target", "Beer-Lambert", "log radiance", "strong plumes", "Tanager-1", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

The filter of 12.1 needs to know what methane does to the light. The answer is one slope for each channel, and it comes out of the light model of chapter 9. Some things in it matter and some don't. If you forget that there's methane in the air already, you read 38 % too little. If you double the water vapour, you're off by 1 %. Then we look at two ways to use the slope. On the light itself, the same gas reads 727 over dark sand and 1,130 over bright sand. On the *logarithm* of the light it reads 993 everywhere. And a very strong plume bends the shape: of 42,000 ppm·m the filter reads four fifths.

+++

(ftm-target-problem)=
## The problem

In [12.1](#ftm-matched-filter) the target $\mathbf{t}$ fell from the sky: "what 1 ppm·m does to the light". It decides two things. Its *shape* decides what the filter listens for, and its *size* turns the score into an amount. If it's 10 % too small, every plume is 10 % too large, and so is every leak rate that you compute from it.

**Where does the target come from, and how right must it be?**

### Running example: a desert scene

The same as in 12.1: the oil field near Deir ez-Zor, seen by Tanager-1 with the Sun 41° from straight up, 56 channels from 2,110 to 2,390 nm, and twelve known leaks.

(ftm-target-idea)=
## The idea

**ELI5: a dimmer, not a paintbrush.** Paint adds something to a wall. A dimmer takes a *share* of the light, whatever the lamp. A weak lamp at 98 % and a strong lamp at 98 % both lost 2 %, but the strong one lost more watts. Methane is a dimmer. So ask "which share is gone?", and the lamp doesn't matter any more.

:::{prf:algorithm} The target
:label: ftm-target-alg

**Input:** the light model of [chapter 9](#ftm-sun-to-sensor), the angles, the channels.

1. Take the slope of the logarithm of the light with the gas: the fingerprint $\mathbf{a}$ ([Step 1](#ftm-target-step-1)).
2. Check which of the model's inputs you have to know ([Step 2](#ftm-target-step-2)).
3. Filter the logarithm of the light, with $\mathbf{t} = \mathbf{a}$ ([Step 3](#ftm-target-step-3)).
4. For very strong plumes, use a finite step in place of the slope ([Step 4](#ftm-target-step-4)).
:::

(ftm-target-shape)=
## The fingerprint

(ftm-target-step-1)=
### Step 1: The slope of the logarithm

Beer's law takes a share. If the plume has $\Delta X$ of methane, channel $b$ keeps the share $e^{a_b \Delta X}$ of its light, as long as the plume is weak. Take the logarithm, and the slope is $a_b$:

:::{important} The unit absorption spectrum

$$
\begin{aligned}
a_b &= \left. \frac{\partial \ln y_b}{\partial \Delta X} \right|_{\Delta X = 0}
\end{aligned}
$$ (ftm-target-eq-unit)

$y_b$ is the light of channel $b$ from the full model, and $\Delta X$ is the plume's methane. $a_b$ is negative, and its unit is 1/(ppm·m).
:::

`radtrax` gets it from the model by automatic differentiation, in one line, as we got the slopes in [9.5](#ftm-slopes).

::::{figure}
:label: fig-ftm-target-print

:::{anywidget} figures/target.mjs
:css: figures/start.css

{
  "figure": "print",
  "alt": "The share of the light that 1000 ppm m of methane take from each of 56 channels. It's near zero below 2190 nanometres, has a small peak at 2203, and rises in ragged steps to 2 percent at 2370. With a lower Sun all of it grows"
}
:::

Move the Sun.
::::

**Check the number.** With this Sun the light goes through the plume $1/\cos 41.5° + 1/\cos 2.7° = 2.34$ times its thickness. In the best channel, at 2,370 nm, 1,000 ppm·m take 2.0 % of the light.

**Did the satellite see that shape?** We took the 177 richest pixels of the plumes and divided each by clean ground that looks like it.

::::{figure}
:label: fig-ftm-target-seen

:::{anywidget} figures/target.mjs
:css: figures/start.css

{
  "figure": "seen",
  "alt": "The logarithm of the light of the plumes over the light of ground like it. The dips at 2203, 2301, 2323 and 2370 nanometres are where the computed fingerprint has them. But beyond 2230 nanometres the plumes are darker than methane explains, by about 3 percent. With the smooth part taken out, the two curves have the same ups and downs from 2290 nanometres on"
}
:::

What was seen against what we computed. Then take the smooth part out.
::::

The dips are where they should be, and about as deep. The best fit is 3,030 ppm·m, and the filter reads 3,340 on average in the same pixels. But the match isn't perfect. Without the smooth part the correlation is 0.77. The pixels are also darker than methane makes them, over the whole range beyond 2,230 nm. We don't know why. It isn't the ground: we did the same with 2,801 clean pixels right next to the plumes, and they're off by 0.3 % at most. So it's something in the plume. These are oil wells, so heavier gases are possible, and they absorb near 2.3 µm, too. A methane-only target doesn't know them.

(ftm-target-step-2)=
### Step 2: What do you have to know?

The model wants the Sun, the water, the air, the channels. Which of them matter? We built the target with one wrong input at a time, and asked the filter what it reads when 1 ppm·m is there, and how much noisier it gets:

| The target was made with | 1 reads as | Extra noise |
|:--|--:|--:|
| everything right | 1.00 | — |
| twice the water vapour | 0.99 | 0.1 % |
| half of the water vapour | 1.01 | 0.1 % |
| channels 0.5 nm too low | 0.97 | 1.4 % |
| channels 1 nm too low | 0.90 | 5.3 % |
| channels 1.2 times as wide | 1.05 | 0.3 % |
| the Sun straight up | 1.13 | 0.1 % |
| air of a place at 1,900 m | 1.23 | 0.1 % |
| **no methane in the air yet** | **0.62** | **8.9 %** |

- **The methane that's there anyway** matters most. The air's own 1.9 ppm has already darkened the strong lines, so more gas has less left to take. A target that forgets it is too strong, and reads the plume too weak.
- **The Sun** only sets the length of the way. It scales the target, and hardly changes its shape.
- **The height** looks worse than it is. In thin air 1 ppm·m is simply less gas, by a fifth at 1,900 m. In kilograms nearly all of the 23 % goes away.
- **The channels** have to sit right to half a nanometre. They're 5 nm wide, so that's a tenth of a channel.
- **Water** hardly matters for the *target*. (It still matters for the ground, but there the covariance has learned it.)

(ftm-target-use)=
## The target in the filter

(ftm-target-step-3)=
### Step 3: Filter the logarithm

There are two ways to use $\mathbf{a}$.

:::{important} Two targets

$$
\begin{aligned}
\text{on the light } \mathbf{y}: && \mathbf{t} &= \boldsymbol{\mu} \odot \mathbf{a}
\\
\text{on } \ln \mathbf{y}: && \mathbf{t} &= \mathbf{a}
\end{aligned}
$$ (ftm-target-eq-two)

$\boldsymbol{\mu}$ is the average light of the ground, and $\odot$ multiplies channel by channel. In the second case the mean and the covariance are those of $\ln\mathbf{y}$, too.
:::

The first is what 12.1 did, and it's the classic one. It has a catch: it says that every pixel loses what the *average* pixel would lose. Dark ground has less light to lose.

::::{figure}
:label: fig-ftm-target-bright

:::{anywidget} figures/target.mjs
:css: figures/start.css

{
  "figure": "bright",
  "alt": "What the filter reads of 1000 ppm m against the brightness of the ground. With plain light it climbs in a straight line from 727 over dark ground to 1130 over bright ground. With the logarithm it's 993 everywhere"
}
:::

The same gas over twelve kinds of ground, from dark to bright.
::::

With plain light the reading is just the gas times the brightness. The logarithm turns the share into a sum, and the brightness drops out:

$$
\begin{aligned}
\ln \left( y_b \, e^{a_b \Delta X} \right) &= \ln y_b + a_b \, \Delta X
\end{aligned}
$$ (ftm-target-eq-log)

Now the gas adds to the ground, whatever the brightness. Even the noise over clean desert is smaller, 281 ppm·m in place of 313. That's 10 % for free. Plain light is noisier over bright ground, 342 ppm·m against 275 over dark. With the logarithm the noise is nearly the same everywhere, but for the darkest twelfth of the ground. Others model the logarithm of the ground as a bell curve [@schaum2021]. Ours isn't quite one: dark ground makes a long tail, and [12.4](#ftm-smallest-plume) will meet it. **From here on we filter the logarithm.**

It has one price. Over water or in shadow there's almost no light, and the logarithm of a noisy small number is wild. Leave such pixels out.

(ftm-target-step-4)=
### Step 4: Strong plumes bend the shape

The slope is for the *first* bit of gas. In [8.2](#ftm-where-it-bends) we saw what happens later: the strong lines run out of light, and more gas takes less. So a strong plume reads too small.

::::{figure}
:label: fig-ftm-target-strong

:::{anywidget} figures/target.mjs
:css: figures/start.css

{
  "figure": "strong",
  "alt": "The share of the gas that the filter reads, against the gas that's there. Up to 1000 ppm m both ways read all of it. At 10000 plain light reads 87 percent and the logarithm 94. At 100000 they read 37 and 65 percent. A target made for 10000 ppm m reads 6 percent too much for weak plumes and 71 percent at 100000"
}
:::

Point at an amount.
::::

There are two losses here. Plain light falls behind first, because it takes $e^{x}$ for $1 + x$. The logarithm fixes that one. What's left is the bend of the lines inside each channel.

For a target that's right at a certain strength, take a finite step in place of the slope:

$$
\begin{aligned}
a_b(\Delta X) &= \frac{\ln y_b(\Delta X) - \ln y_b(0)}{\Delta X}
\end{aligned}
$$ (ftm-target-eq-step)

Made for 10,000 ppm·m, it reads 10,000 as 10,000. But it reads weak plumes 5 to 6 % too large, and it's 6 % noisier. Is it worth it? In most plumes, no. The richest pixel of our desert reads 6,770 ppm·m and holds about 7,100, so the loss is 5 %. There's an easier way: read with the slope, and look the true amount up on the blue curve.

**What does it do to a leak?** We added up the gas in four of the plumes, all pixels above 3 noises near the source:

| Plume | Plain light | Logarithm | … with the bend undone | Carbon Mapper |
|:--|--:|--:|--:|--:|
| D | 326 kg | 401 kg | 412 kg | 458 kg |
| I | 208 kg | 248 kg | 251 kg | 229 kg |
| H | 123 kg | 125 kg | 126 kg | 215 kg |
| G | 37 kg | 43 kg | 44 kg | 70 kg |

For plume D the logarithm finds 23 % more gas than plain light, partly because the ground near its source is 11 % darker than average. The bend adds 3 %. Our sums aren't meant to match the last column. How far you follow a plume into the noise changes its mass much more than the target does, and that's [chapter 19](#ftm-ch19).

(ftm-target-code)=
## The code

`unit_absorption_target` gives the slope from any `ForwardModel`. The block runs as it is, on `synthetic_table()`, a made-up spectrum that comes with `radtrax`. So its numbers aren't the ones on this page.

:::{dropdown} A target for weak gas, and one for strong gas
```python
import jax
import jax.numpy as jnp
import numpy as np
from radtrax import ForwardModel
from radtrax.atmosphere import ViewingGeometry, afgl_us_standard
from radtrax.instrument import BandInstrument
from radtrax.retrieval.matched_filter import unit_absorption_target
from radtrax.solvers import BeerLambert
from radtrax.spectroscopy import TableOpacity
from radtrax.spectroscopy.synthetic import synthetic_table
from radtrax.surface import Lambertian

jax.config.update("jax_enable_x64", True)

air = afgl_us_standard(gases=("CH4",)).with_vmr("CH4", 1.9e-6)
opacity = TableOpacity.from_datasets({"CH4": synthetic_table().isel(wavenumber=slice(None, None, 10))})
centres = jnp.arange(2303.0, 2350.0, 5.0)                       # nm
bands = jnp.exp(-4 * jnp.log(2) * ((1e7 / opacity.nu_cm - centres[:, None]) / 5.3) ** 2)
model = ForwardModel(opacity, BeerLambert(), BandInstrument(opacity.nu_cm, bands / bands.sum(1, keepdims=True)))
ground, angles = Lambertian(0.5), ViewingGeometry.from_angles(41.5, 2.7)

# 1. the slope, from mol m⁻² to ppm m at the ground
ppm_m = 1e-6 * 101325 / (8.314 * 288.15)                        # mol m⁻² in 1 ppm m
a = np.asarray(unit_absorption_target(model, air, ground, angles)) * ppm_m          # (B,)
print("1,000 ppm m take, in percent:", (100 * (1 - np.exp(1000 * a))).round(2))


# 2. a finite step: put the gas in the lowest layer, and run the model twice
def log_light(gas):                                             # ppm m -> (B,)
    return jnp.log(model(air.add_column("CH4", gas * ppm_m), ground, angles))


shift = lambda gas: np.asarray(log_light(gas) - log_light(0.0))
for gas in (100.0, 1000.0, 10_000.0, 100_000.0):
    # the filter with a plain covariance: project on the target
    read = shift(gas) @ a / (a @ a)
    print(f"{gas:9,.0f} ppm m read as {read:9,.0f} with the slope")
strong = shift(10_000.0) / 10_000                               # the target for a strong plume
print("and 10,000 with its own target:", round(float(shift(10_000.0) @ strong / (strong @ strong))))
```
:::

(ftm-target-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the plume is at the ground's pressure | it rose a kilometre or two | a few percent off | a target for that layer, as in [9.3](#ftm-slab-or-layers) |
| only methane is in the plume | flares, oil, soot | a poor fit, as above | several gases at once, [13.7](#ftm-several-gases) |
| the channels are where the file says | the instrument warms up or bends | noise, and 1 to 10 % less gas | fit the shift on the air's own lines |
| no haze | dust, smoke | too much or too little gas, by the ground's brightness | [9.4](#ftm-haze) |
| there's light | water, shadow, night | wild scores | leave those pixels out |
| one Sun for the scene | very wide scenes | a slow drift of a percent or so | a target for each angle |

If you remember one thing: **methane takes a share, so filter the logarithm.**

Next, in [12.3](#ftm-covariance), we learn the ground from fewer and fewer pixels, until it breaks.

(ftm-target-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{a}$ | the unit absorption spectrum: the slope of the logarithm of the light | $\mathbb{R}_{<0}^{D_b}$ | 1/(ppm·m) |
| $\Delta X$ | the methane of the plume | $\mathbb{R}$ | ppm·m |
| $\mathbf{t}$ | the target that the filter uses | $\mathbb{R}^{D_b}$ | light per ppm·m, or 1/(ppm·m) |
| $\boldsymbol{\mu}$ | the average light of clean ground | $\mathbb{R}^{D_b}$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\odot$ | multiply channel by channel | — | — |

:::

:::{dropdown} Words

- **Unit absorption spectrum**: the share of the light that one unit of gas takes, in each channel.
- **Finite step**: the change for a real amount of gas, divided by the amount. The slope is the limit of a tiny step.
- **Saturation**: a line that has no light left to take.
- **ppm·m**: at sea level 1,000 ppm·m of methane is 0.65 g per m².
:::

For the theory of absorbing plumes on many kinds of background, see Theiler [@theiler2021]. In radtrax it's in [detecting an absorber](https://jejjohnson.github.io/radtrax/absorptive-detection/). The fits and the drawing code are in GeoBench, in [`reports/ftm-matched-filter/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-matched-filter). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
