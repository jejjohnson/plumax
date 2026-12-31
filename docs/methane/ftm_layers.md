---
title: "9.1 · An atmosphere in layers"
subtitle: "Follow the methane · the light through the gas"
short_title: "9.1 An atmosphere in layers"
description: "The same methane absorbs differently at every height, because the pressure and the heat change the shape of its lines. We cut the air into 49 layers, listen to each one, and add up what they take. One slab at the ground takes 4 % too much light in a band, and five layers are already right to 0.2 %."
label: "ftm-layers"
date: "2026-12-31"
keywords: ["methane", "standard atmosphere", "pressure broadening", "optical depth", "layers", "line shape", "AFGL", "HITRAN", "radtrax"]
abbreviations:
  HITRAN: a public database of the lines of gases
  AFGL: the Air Force Geophysics Laboratory, which made the standard atmospheres
---

+++ {"part": "abstract"}

In chapter 8 we pressed all the methane above our heads into one slab at the ground. Real air gets thinner and colder on the way up, and the same molecule answers to that. At 16 km a line of methane is seven times as tall as at the ground, and a sixth as wide. So we cut the air into 49 layers, give each one its own pressure and temperature, and add up their optical depths. The darkest line comes out three times as deep as in the slab, and still the band loses *less* light. We also ask how many layers you need, and the answer is surprisingly few.

+++

(ftm-layers-problem)=
## The problem

In [8.1](#ftm-one-slab) we took the 11 g of methane above one square metre and pressed them into a slab at the pressure of the ground. That was wrong on purpose. Half of the air is above 5.5 km. Up there it's cold and thin, and methane has a different voice.

So the question of this page is: **what does the light meet on its way through air that changes with height?**

You've done this with the sea. Nobody computes the speed of sound in the ocean from one temperature and one pressure. You take a CTD profile, cut the water into layers, give each layer its own numbers, and add up the travel times. We do the same here, with light in place of sound.

### Running example: the column of air

It's the same column as in 8.1, one square metre of ground and everything above it. Now we don't squeeze it.

- **The air.** The US standard atmosphere of the AFGL [@afgl1986], in 49 layers. They're 1 km thick near the ground and 2.5 to 5 km higher up.
- **The gas.** 1.9 ppm of methane in every layer. That's 10.87 g over the square metre, exactly the slab's.
- **The lines.** HITRAN's [@hitran2024], computed for 16 pressures and 8 temperatures as in [7.2](#ftm-voigt-tables). `radtrax` reads between them.
- **The band.** The one of 8.1: 8.5 nm wide, at 2317 nm.

::::{figure}
:label: fig-ftm-layers-pillar

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "pillar",
  "alt": "The temperature of the air against the altitude, and the methane in each layer. It falls from 12 degrees near the ground to minus 57 at 11 kilometres, stays there, and rises again above 20 kilometres. The layers near the ground hold the most methane, 1.2 grams in the first kilometre, and each one higher up holds less"
}
:::

Point at a layer.
::::

The first kilometre holds 1.23 g of methane. The one at 10 km holds 0.41 g and the one at 16 km 0.16 g. The share of methane is the same everywhere, but there's less and less air to have a share of.

(ftm-layers-idea)=
## The idea

**ELI5: a choir in a crowd.** Every methane molecule sings the same few notes. Near the ground it's packed in a crowd, and it's bumped all the time while it sings. So its notes come out smeared. High up there's nobody around, and every note is clean and sharp. The song is the same, but the sound is not.

A sharp note is *tall and narrow*. It swallows its own colour completely and leaves the neighbours alone. A smeared note is *low and wide*. It takes a bit from many colours. For a satellite that listens to a whole band, that makes all the difference.

:::{prf:algorithm} The light through layered air
:label: ftm-layers-alg

**Input:** pressure $p_l$, temperature $T_l$ and methane $X_l$ in each layer $l$.

1. Look up how strongly each colour is absorbed in each layer, $k(\nu; T_l, p_l)$ ([Step 1](#ftm-layers-step-1)).
2. Multiply by the gas of the layer, and add the layers ([Step 2](#ftm-layers-step-2)).
3. Take the exponential, and average over the band ([Step 3](#ftm-layers-step-3)).

**Output:** the share of the light that each colour and each band keeps.
:::

(ftm-layers-steps)=
## The layers

(ftm-layers-step-1)=
### Step 1: Each layer has its own voice

Three things shape a line:

- **Pressure** makes it wide. Collisions cut the note short, and a short note isn't pure. The width grows in proportion to the pressure.
- **Heat** moves strength between the lines. A warm gas has more molecules that already spin fast, and those absorb other colours.
- **Motion** smears a line a little, because molecules fly towards you or away from you. It's the Doppler effect, and it's all that's left when the pressure is gone.

::::{figure}
:label: fig-ftm-layers-voices

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "voices",
  "alt": "How strongly a kilogram of methane absorbs, over two inverse centimetres of spectrum. At the ground the lines are low and wide and run into each other. At 16 kilometres the same lines are narrow needles seven times as tall, with clear gaps between them"
}
:::

Go up through the air, and watch the lines.
::::

Here's the tallest line in that piece of spectrum, near 4315.7 cm⁻¹:

| Altitude | Pressure, atm | Height, m² kg⁻¹ | Half width, cm⁻¹ | Area |
|--:|--:|--:|--:|--:|
| 0 km | 0.94 | 120 | 0.079 | 91 |
| 5 km | 0.50 | 216 | 0.042 | 101 |
| 10 km | 0.24 | 424 | 0.023 | 114 |
| 16 km | 0.09 | 831 | 0.013 | 117 |

*The area is that of the whole piece of spectrum, 2 cm⁻¹ wide.*

Half the pressure, half the width, twice the height. The **area** hardly moves. The last column does grow a little, by a quarter, and that isn't the pressure's work. It's the cold, which favours the lines in this piece.

:::{note} Where our table stops
Our table has a value every 0.01 cm⁻¹. Above 16 km a line is about as narrow as one step, so there we don't see its true top. That air holds a tenth of the gas, and it matters little for a band.
:::

(ftm-layers-step-2)=
### Step 2: Add the layers up

Beer's law from [8.1](#ftm-one-slab-step-2) holds in every layer, and the light goes through one after the other. So the transmittances multiply, and the optical depths add:

:::{important} The law, for air in layers

$$
\begin{aligned}
\tau(\nu) &= \sum_{l=1}^{N_L} k(\nu; T_l, p_l) \, X_l \\
\mathcal{T}(\nu) &= e^{-\tau(\nu)}
\end{aligned}
$$ (ftm-layers-eq-sum)

$X_l$ is the methane in layer $l$, in kg m⁻², and $N_L = 49$ is the number of layers.
:::

**Check the units.** $k$ is in m² kg⁻¹ and $X_l$ in kg m⁻², so every term is a plain number, and so is the sum.

**Check the number.** Put every layer at one $T$ and one $p$. Then $k$ comes out of the sum, $\sum_l X_l = X$, and you're back at the slab of 8.1.

::::{figure}
:label: fig-ftm-layers-way-down

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "way_down",
  "alt": "The light that is left after the layers down to a chosen altitude. From the top down to 16 kilometres only needles are missing at the middle of the lines. Further down the shadows get wider, and at the ground the darkest line keeps 2 percent of its light"
}
:::

Let the light come down.
::::

Drag the slider from the top to the ground and look at the order of things. First the middle of each line goes black, high up, where the lines are needles. The wide shadows come last, from the air near the ground.

At the darkest colour (4315.68 cm⁻¹) the layers add up to $\tau = 3.74$. Only 2.4 % of the light is left. The slab had $\tau = 1.22$ there, and 29 % left.

(ftm-layers-step-3)=
### Step 3: The band loses less

So the layers are darker than the slab at the lines. You'd think the band gets darker too. It doesn't:

| | One slab at the ground | 49 layers |
|:--|--:|--:|
| light left at the darkest colour | 29 % | 2.4 % |
| light lost in the band, 8.5 nm wide | 12.5 % | **12.0 %** |
| light lost in a gap between the lines | 0.39 % | **0.26 %** |

It's Jensen's inequality from [8.1](#ftm-one-slab-step-3) again. A needle that's black already has nothing left to take. The same absorption, spread out by collisions, would find fresh light on both sides. So thin air wastes its strength.

The band's 4 % sounds small. In the gap between the lines it's 52 %, because a gap is made of the feet of the lines, and only collisions give a line wide feet. [9.3](#ftm-slab-or-layers) goes through the bands of real satellites one by one.

(ftm-layers-enough)=
## How many layers are enough?

49 layers mean 49 look-ups for each colour. Can we do with fewer? We cut the air into pieces of equal *weight*, and give each one its mean pressure and its mean temperature.

::::{figure}
:label: fig-ftm-layers-enough

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "enough",
  "alt": "The error of the darkness against the number of layers, for the band, a strong line and a gap between the lines. With one layer the band is off by 2.5 percent, with two by 1.1, with five by 0.2, and with ten by 0.04 percent"
}
:::

Choose the number of layers.
::::

| Layers | The band is off by | A narrow channel on a strong line | A gap between the lines |
|--:|--:|--:|--:|
| 1 | 2.5 % | 4.5 % | 2.0 % |
| 2 | 1.1 % | 1.9 % | 0.5 % |
| 5 | 0.2 % | 0.3 % | 0.1 % |
| 10 | 0.04 % | 0.05 % | 0.01 % |

Look at the first row. One layer at the *mean* pressure, 0.50 atm and 250 K, is off by 2.5 %. That's better than the slab at the ground, with its 4.2 %. If you can only have one layer, don't put it at the ground.

And five layers are right to 0.3 % everywhere. In oceanography you'd say that five standard depths resolve the profile.

**What about the weather?** The standard atmosphere is a mean, and a real day is warmer or colder. With every layer 10 K warmer and the same gas in it, the band loses only 0.6 % *less* light, because our band adds up many lines and heat takes from some what it gives to others. The narrow channel on a strong line loses 2.3 % less. So the narrower the channel, the more you need the weather, and a real retrieval takes its layers from a weather model.

(ftm-layers-code)=
## The code

`afgl_us_standard` gives the layers, and `TableOpacity` the optical depth of each. `opacity(air)` is Step 1 and the product of Step 2 in one call.

The block runs as it is, on `synthetic_table()`, a made-up spectrum that comes with `radtrax`. So its numbers aren't the ones on this page, but they lean the same way.

:::{dropdown} Forty-nine layers, one band
```python
import jax
import numpy as np
from radtrax.atmosphere import afgl_us_standard
from radtrax.spectroscopy import TableOpacity
from radtrax.spectroscopy.synthetic import synthetic_table

jax.config.update("jax_enable_x64", True)

air = afgl_us_standard(gases=("CH4",)).with_vmr("CH4", 1.9e-6)   # 49 layers, from the ground up
opacity = TableOpacity.from_datasets({"CH4": synthetic_table()})
nu = np.asarray(opacity.nu_cm)                                   # cm⁻¹                 (G,)

tau = np.asarray(opacity(air))                                   # τ of every layer     (L, G)
grams = np.asarray(air.air_column() * air.vmr["CH4"]) / 6.02214076e23 * 1e4 * 16.0425
print(f"{air.n_layers} layers, {grams.sum():.2f} g of methane over a square metre")

# the band of 8.1: 8.5 nm wide around 2317 nm
band = np.exp(-4 * np.log(2) * ((1e7 / nu - 2317.0) / 8.5) ** 2)
lost = lambda depth: 1 - (band * np.exp(-depth)).sum() / band.sum()
print(f"in layers the band loses {100 * lost(tau.sum(axis=0)):.1f} %")

# the same gas, all of it in the air of one layer
n = np.asarray(air.air_column())
for i in (0, 10, 20):
    one = tau[i] * n.sum() / n[i]                                # as if every layer were like layer i
    print(f"all of it at {float(air.p_pa[i]) / 1013.25:5.1f} % of the pressure of the ground:",
          f"{100 * lost(one):.1f} %")
```
:::

(ftm-layers-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a standard day | in the tropics, in winter, in a heat wave | for each 10 K, 0.6 % of the darkness in a band and 2.3 % on a strong line | layers from a weather model |
| 1.9 ppm everywhere | above 12 km, where methane is broken up. The AFGL's own profile holds 13 % less gas than ours | too much gas where the lines are narrow | a profile with a shape, as the retrievals of [chapter 12](#ftm-ch12) use |
| 0.01 cm⁻¹ is fine enough | above 16 km | the tops of the needles are cut | a finer grid, if you want the light of one colour |
| the light goes straight down | always: it comes at an angle and goes up again | half of the path is missing | the whole trip, in [9.2](#ftm-sun-to-sensor) |

If you remember one thing: **the gas is the same everywhere, but collisions decide how much light it can reach.**

Next, in [9.2](#ftm-sun-to-sensor), we put a Sun on top, a desert at the bottom and a satellite above it all.

(ftm-layers-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\nu$ | the colour of the light, as a wavenumber | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $l$ | the number of a layer, from the ground up | $1 \dots N_L$ | — |
| $p_l$, $T_l$ | the pressure and the temperature of a layer | $\mathbb{R}_{>0}$ | atm, K |
| $X_l$ | the methane in a layer, over a square metre | $\mathbb{R}_{\geq 0}$ | kg m⁻² |
| $k(\nu; T, p)$ | how strongly a kilogram of methane absorbs a colour | $\mathbb{R}_{\geq 0}$ | m² kg⁻¹ |
| $\tau(\nu)$ | the optical depth of all layers together | $\mathbb{R}_{\geq 0}$ | — |
| $\mathcal{T}(\nu)$ | the share of the light that is left | $[0, 1]$ | — |

:::

:::{dropdown} Words

- **Standard atmosphere**: a mean profile of pressure, temperature and gases that everybody agreed on.
- **Pressure broadening**: collisions make a line wider. Also called Lorentz or collisional broadening.
- **Doppler broadening**: the motion of the molecules makes a line wider.
- **Voigt profile**: the shape of a line with both.
- **Saturation**: a line is black already, and more gas makes no difference.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-full-light/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-full-light). The sum over the layers and `radtrax`'s whole model agree there to 14 digits.
