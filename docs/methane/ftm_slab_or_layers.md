---
title: "9.3 · Layers against the slab: the error you accept"
subtitle: "Follow the methane · the light through the gas"
short_title: "9.3 Layers against the slab"
description: "One slab is fast, and wrong in a way you can predict. For six bands of five satellites we measure what it does to clean air and to a plume. A slab at the ground gets the plume right to 9 % and the air wrong by up to 14 %. With two well-chosen numbers for the air and two for the plume, the air is right to about 4 % and the plume to 2 %."
label: "ftm-slab-or-layers"
date: "2026-12-31"
keywords: ["methane", "single layer", "slab model", "forward model error", "matched filter", "Sentinel-2", "EMIT", "TROPOMI", "GHGSat", "radtrax"]
abbreviations:
  HITRAN: a public database of the lines of gases
---

+++ {"part": "abstract"}

Many plume tools use one slab of gas in place of the atmosphere, because it's one look-up and not 49. We ask what that costs, for six bands of five satellites. The surprise is that the *same* slab can be good and bad at once. A plume lies near the ground, so a slab at the ground reads it to between 1 and 9 %. The air's own methane is spread over all heights, so the same slab makes it 6 to 14 % too dark. Put the slab at half the pressure, and it's the other way round. The cheap way out is two slabs: one for the air, one for the plume. That's right to 2 % for a plume in all six bands.

+++

(ftm-slab-or-layers-problem)=
## The problem

In [9.1](#ftm-layers) we saw that thin air absorbs with a different voice. In [9.2](#ftm-sun-to-sensor) we built the full chain with 49 layers. It's right, and it's slow: 49 look-ups for each of 72,000 colours, for each pixel.

A satellite image has a million pixels. So people take one slab at the ground. You've met this kind of bargain in the ocean: a reduced-gravity model has one moving layer on top of a still one, and nobody says it's the ocean. It's a good answer to *some* questions.

So: **for which questions is one slab good enough, and what's the error when it isn't?**

### Running example: a desert scene

The scene is the one of 9.2: the Sun at 35°, a satellite straight above, all five gases. We look with six bands of the satellites from [chapter 10](#ftm-who-sees-what): two of Sentinel-2, and one each of EMIT, Tanager-1, TROPOMI and GHGSat. For the plume we take 1,000 ppm·m of methane in the air near the ground.

We count the 49 layers of 9.1 as the truth.

(ftm-slab-or-layers-idea)=
## The idea

**ELI5: one jacket for the whole year.** You may own only one jacket. A winter jacket is right in January and silly in July. A raincoat is so-so all year. Which one is best depends on when you go out.

A slab has one pressure and one temperature. The air's methane lives, on average, at 0.50 atm and 250 K. A plume lives at the ground, at 0.94 atm and 285 K. No single slab can be right for both.

::::{figure}
:label: fig-ftm-slab-or-layers-lines

:::{anywidget} figures/slab_or_layers.mjs
:css: figures/start.css

{
  "figure": "lines",
  "alt": "The light that is left over two inverse centimetres of spectrum, through 49 layers, through a slab at the ground, and through a slab at the mean pressure. The layers have sharp deep lines on wide feet. The slab at the ground has shallow wide lines, and the slab at the mean pressure lies between the two"
}
:::

Compare the slabs with the layers.
::::

Look at the shape of the lines. The layers make sharp needles on wide feet: the needles come from above, the feet from the ground. One slab makes one shape, and it's never this one.

:::{prf:algorithm} What does a slab cost?
:label: ftm-slab-or-layers-alg

**Input:** the layers as the truth, a slab at $(p, T)$, and the band of a satellite.

1. Compute the light through clean air both ways, and compare the darkness ([Step 1](#ftm-slab-or-layers-step-1)).
2. Add a plume to the layers. Ask how much gas the slab needs to explain the same darkness ([Step 2](#ftm-slab-or-layers-step-2)).
3. Add layers until the error is small ([Step 3](#ftm-slab-or-layers-step-3)).
:::

(ftm-slab-or-layers-errors)=
## The errors

(ftm-slab-or-layers-step-1)=
### Step 1: Clean air

First there's no plume. How much of the light does the air's own methane take?

$$
\begin{aligned}
e_\text{air} &= \frac{1 - \langle e^{-A \tau_\text{slab}} \rangle}{1 - \langle e^{-A \tau_\text{layers}} \rangle} - 1
\end{aligned}
$$ (ftm-slab-or-layers-eq-air)

::::{figure}
:label: fig-ftm-slab-or-layers-clean

:::{anywidget} figures/slab_or_layers.mjs
:css: figures/start.css

{
  "figure": "clean",
  "alt": "The error in the darkness of clean air for six bands. A slab at the ground takes 6 to 14 percent too much light, most of all in Sentinel-2's band 11. A slab at the mean pressure takes 2 to 4 percent too much"
}
:::

Choose where the slab is.
::::

| Band | Methane takes | A slab at the ground is off by | A slab at 0.50 atm, 250 K |
|:--|--:|--:|--:|
| Sentinel-2 B11, 1.6 µm | 0.8 % | +14 % | +2.4 % |
| Sentinel-2 B12, 2.2 µm | 5.0 % | +13 % | +2.6 % |
| GHGSat, 1,666 nm | 22 % | +12 % | +3.7 % |
| EMIT, 2,317 nm | 21 % | +8 % | +3.1 % |
| Tanager-1, 2,317 nm | 27 % | +8 % | +3.2 % |
| TROPOMI, 2,317 nm | 70 % | +6 % | +4.1 % |

Both slabs take *too much*. It's the needles again: the layers waste part of their strength on colours that are black already. Press the gas less and the slab gets needles too. At 0.2 atm it takes 10 to 16 % too little. Near 0.4 atm the two mistakes cancel, to about 1 % in all six bands.

For a global map of methane this is a disaster. Turn the darkness back into gas, and the slab at the ground reads the column 10 to 15 % too low. People argue about a trend of 0.5 % a year. That's why TROPOMI's retrieval works in layers.

(ftm-slab-or-layers-step-2)=
### Step 2: A plume

Now comes the plume. Plume tools don't measure the light itself. They compare a pixel with its clean neighbours, so the error in the air mostly drops out. What stays is the extra shadow. We ask how much gas $x$ a slab needs for the shadow that 1,000 ppm·m makes in the layers:

$$
\begin{aligned}
S(x) &= 1 - \frac{\langle e^{-A \tau_\text{air} - A k \, \Delta X(x)} \rangle}{\langle e^{-A \tau_\text{air}} \rangle} \\
S_\text{slab}(x) &= S_\text{layers}(1000)
\end{aligned}
$$ (ftm-slab-or-layers-eq-plume)

::::{figure}
:label: fig-ftm-slab-or-layers-plume

:::{anywidget} figures/slab_or_layers.mjs
:css: figures/start.css

{
  "figure": "plume",
  "alt": "The error of a plume that is read with a slab, against the size of the plume from 100 to 100000 parts per million metre. For small plumes a slab at the ground reads a little too little, a slab at the mean pressure 10 to 17 percent too much, and more for large ones, and two slabs are right to about 1.5 percent"
}
:::

Choose the satellite.
::::

| Band | Slab at the ground | Slab at 0.50 atm | Two slabs |
|:--|--:|--:|--:|
| Sentinel-2 B11 | −3.5 % | +16 % | +0.7 % |
| Sentinel-2 B12 | −2.1 % | +14 % | +0.9 % |
| GHGSat | −8.5 % | +17 % | +0.7 % |
| EMIT | −1.4 % | +11 % | +1.5 % |
| Tanager-1 | −1.5 % | +11 % | +1.5 % |
| TROPOMI | −8.5 % | +12 % | +0.8 % |

It has turned round. The slab at the ground, so bad for the air, is good for the plume. The slab in the middle, so good for the air, reads the plume 11 to 17 % too large, because at half the pressure its lines have narrow feet and the same gas throws less shadow.

And the slab at the ground still misses 8.5 % in the narrow bands of GHGSat and TROPOMI. The plume sits at the right pressure there, but the *air* that it hides behind doesn't.

:::{important} The two-slab trick
Give the air one slab at its **mean** pressure and temperature, and the plume one at the **ground's**:

$$
\begin{aligned}
\tau(\nu) &= k(\nu; \bar T, \bar p) \, X_\text{air} \\
&\quad + k(\nu; T_1, p_1) \, \Delta X
\end{aligned}
$$ (ftm-slab-or-layers-eq-two)

It costs two look-ups in place of 49. A plume of 1,000 ppm·m comes out right to 1.5 % in all six bands, and to 3.1 % with the Sun as low as 70° from straight up.
:::

(ftm-slab-or-layers-step-3)=
### Step 3: How many layers does each satellite need?

If you can pay for a few more layers, how many are enough?

::::{figure}
:label: fig-ftm-slab-or-layers-needed

:::{anywidget} figures/slab_or_layers.mjs
:css: figures/start.css

{
  "figure": "needed",
  "alt": "The error in the light that all gases take, for six bands, with 1 to 10 layers. With one layer it is between 1 and 4 percent, with three below 0.6 percent for every band, and with six about a tenth of a percent"
}
:::

Choose the number of layers, and what you ask for.
::::

Three layers of equal weight bring all six bands to 0.6 %, and six layers to 0.14 %. The layers of a weather model are more than you need. That's also why the model in [9.5](#ftm-slopes) has only 10.

(ftm-slab-or-layers-choose)=
## So which one do I take?

| You want … | Take | Error you accept |
|:--|:--|--:|
| to see if there's a plume at all | one slab at the ground | under 9 % |
| the mass of a plume, from Sentinel-2, EMIT or Tanager-1 | one slab at the ground | 1 to 4 % |
| the mass of a plume, from GHGSat or TROPOMI | two slabs | about 1 % |
| the methane of the whole column | six layers or more | under 0.4 % |
| a truth to test the others against | all 49 | the lines themselves, a few percent |

Compare that with the rest of the budget. The wind alone often gives a leak rate an error of tens of percent. If you're after leaks, the slab is the least of your problems. If you're after the global mean, it's the first.

(ftm-slab-or-layers-code)=
## The code

Any piece of the atmosphere can be an `AtmosphericState`. So a slab is just a state with one layer, and the same `opacity(state)` works on both.

The block runs as it is, on `synthetic_table()`, a made-up spectrum that comes with `radtrax`. So its numbers aren't the ones on this page.

:::{dropdown} From 49 layers to one
```python
import jax
import numpy as np
from radtrax.atmosphere import AtmosphericState, afgl_us_standard
from radtrax.spectroscopy import TableOpacity
from radtrax.spectroscopy.synthetic import synthetic_table

jax.config.update("jax_enable_x64", True)

air = afgl_us_standard(gases=("CH4",)).with_vmr("CH4", 1.9e-6)
opacity = TableOpacity.from_datasets({"CH4": synthetic_table()})
nu = np.asarray(opacity.nu_cm)
band = np.exp(-4 * np.log(2) * ((1e7 / nu - 2317.0) / 8.8) ** 2)
A = 1 / np.cos(np.deg2rad(35.0)) + 1                             # down at 35°, and straight up
light = lambda depth: (band * np.exp(-A * depth)).sum() / band.sum()


def layers(count):
    """The same air and the same gas in `count` layers of about equal weight."""
    n = np.asarray(air.air_column())
    part = np.minimum((np.cumsum(n) - n / 2) / n.sum() * count, count - 1).astype(int)
    total = np.bincount(part, n, count)
    mean = lambda v: np.bincount(part, n * np.asarray(v), count) / total
    p, t = mean(air.p_pa), mean(air.t_k)
    dz = total * 1e4 * 1.380649e-23 * t / p                      # m, so that a layer holds its air
    return AtmosphericState(p_pa=p, t_k=t, z_m=np.cumsum(dz) - dz / 2, dz_m=dz,
                            vmr={"CH4": np.full(count, 1.9e-6)})


truth = 1 - light(np.asarray(opacity(air)).sum(axis=0))
for count in (1, 2, 3, 4, 6, 10):
    dark = 1 - light(np.asarray(opacity(layers(count))).sum(axis=0))
    print(f"{count:2d} layers: the band loses {100 * dark:.2f} %, {100 * (dark / truth - 1):+.2f} % off")
```
:::

(ftm-slab-or-layers-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| 49 layers are the truth | the lines themselves are only known to a few percent | every way is off together | compare with a ground station |
| the plume stays near the ground | a blowout or a flare lifts it 2 km high | the plume's slab is at the wrong pressure | give the plume the pressure it has |
| only lines absorb | near 2.2 µm, on wet days | water between the lines, from [9.2](#ftm-sun-to-sensor-between) | add it: it's smooth, so it hardly touches the shape |
| light goes straight | dust and haze | errors that are far larger than these | [9.4](#ftm-haze) |

If you remember one thing: **put each gas at the pressure where it lives. For a plume that's the ground, for the air it's half of that.**

Next, in [9.4](#ftm-haze), the light stops going straight.

(ftm-slab-or-layers-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\tau_\text{layers}$, $\tau_\text{slab}$ | the optical depth, straight down, by layers and by a slab | $\mathbb{R}_{\geq 0}$ | — |
| $A$ | the air mass, 2.22 here | $\geq 2$ | — |
| $\langle \cdot \rangle$ | the mean over the colours of a band | | |
| $e_\text{air}$ | the share by which a slab is too dark | $\mathbb{R}$ | — |
| $S$ | the share of a band's light that a plume takes | $[0, 1]$ | — |
| $\Delta X$ | the methane of the plume, on top of the air's | $\mathbb{R}_{\geq 0}$ | kg m⁻² |
| $\bar p$, $\bar T$ | the mean pressure and temperature of the air's molecules | $\mathbb{R}_{>0}$ | atm, K |
| $p_1$, $T_1$ | the pressure and temperature of the lowest layer | $\mathbb{R}_{>0}$ | atm, K |

:::

:::{dropdown} Words

- **Slab**: all the gas in one layer with one pressure and one temperature.
- **Forward model error**: what's wrong because the physics was simplified, and not because of noise.
- **ppm·m**: the methane in a plume, as a share of the air times the length of the way through it. 1,000 ppm·m is 0.65 g over a square metre.
- **Column**: all the gas above a square metre.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-full-light/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-full-light).
