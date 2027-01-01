---
title: "14.3 · Simulate it: surfaces through the full light model"
subtitle: "Follow the methane · find the gas"
short_title: "14.3 Simulate the background"
description: "Take a measured surface, put it under the right Sun and the right air, and you get the light of a pixel that never held any gas. We rebuild 41,000 pixels of Buenos Aires that way, from the bands that methane leaves alone. The copy looks right, is off by 7 % in the bands of methane, and a simple judge still tells it from the real city 97 times in 100."
label: "ftm-simulated-ground"
date: "2027-01-01"
keywords: ["methane", "simulation", "reflectance library", "background", "water vapour", "Tanager-1", "Buenos Aires", "classifier two-sample test", "radtrax"]
abbreviations:
  PCA: principal component analysis
  AUC: area under the curve
---

+++ {"part": "abstract"}

To find methane you need the scene without it. You can't photograph that scene, but you can compute it: a surface, the Sun above it, and the air on the way. In this page we do it for every pixel of a city. A library of 2,671 measured spectra says what grounds can look like. The bands where methane does nothing say which ground it is, and how much water vapour hangs over it. Then the light model of chapter 9 fills in the bands of methane. We check the copy in three ways: band by band, with a judge that has to tell it from the real city, and with a reader that looks for methane in both.

+++

(ftm-simulated-ground-problem)=
## The problem

In [14.2](#ftm-other-bands) the scene itself was the teacher. Thousands of pixels showed how the bands of methane follow the other bands. But what if the gas lies over the whole scene? Then every pixel that could teach you is spoiled. Over a landfill, or in a valley full of gas, there's nobody to learn from.

Physics doesn't have that problem. It knows what light does in air, whether there's gas in the picture or not. **Can we compute the light of a pixel without ever seeing that pixel clean?**

It's the choice between two ways to forecast the sea. You can regress tomorrow's temperature on yesterday's, or you can run an ocean model. The regression is better on a normal day. The model is the one you can ask about something that hasn't happened.

### Running example: Buenos Aires

The east of the city on 13 March 2025, as Tanager-1 saw it, in pixels of 30 m. The Sun was 38.5° from straight up. After taking out clouds, water and deep shadow, 40,984 pixels are left. We leave out the west, because the gas of the Norte III landfill really does lie over it.

(ftm-simulated-ground-idea)=
## The idea

**ELI5: a stage set.** A theatre wants a street in Buenos Aires. It has a store full of painted walls, a lamp for the Sun, and coloured foil for the air. The designer looks at a photo through a filter that hides one colour. They pick the walls and the foil that match what they can see. Then they take the filter off and look at the hidden colour *on stage*. If the store, the lamp and the foil are good, it's the colour of the real street.

:::{prf:algorithm} A background by simulation
:label: ftm-simulated-ground-alg

**Input:** the light of a pixel, the angles of the Sun and the camera, a library of surfaces.

1. Write the light as Sun, times ground, times air ([Step 1](#ftm-simulated-ground-step-1)).
2. Find the ground and the water vapour from the bands that methane leaves alone ([Step 2](#ftm-simulated-ground-step-2)).
3. Compute the bands of methane, with no plume in the air, and measure what the copy misses ([Step 3](#ftm-simulated-ground-step-3)).
4. Ask a judge whether the copy could be real ([Step 4](#ftm-simulated-ground-step-4)).
:::

(ftm-simulated-ground-light)=
## Building the copy

(ftm-simulated-ground-step-1)=
### Step 1: Sun, times ground, times air

[9.2](#ftm-sun-to-sensor) has the whole chain. In a logarithm it's a sum, and that makes everything after it easy:

:::{important} The light of a pixel without a plume

$$
\begin{aligned}
\ln \hat{\mathbf{y}} &= \ln \mathbf{e} + \ln \boldsymbol{\rho} + \mathbf{a}(w)
\end{aligned}
$$ (ftm-simulated-ground-eq-light)

$\mathbf{e}$ is the Sun's light in each band, on a flat white ground. $\boldsymbol{\rho}$ is the share of it that the ground sends back. $\mathbf{a}(w)$ is the logarithm of what the air lets through, when it holds $w$ times the water vapour of the standard atmosphere.
:::

The Sun and the angles are known. The normal methane, CO₂ and N₂O of the air are known well enough. Only two things change from pixel to pixel: the **ground**, and the **water**.

::::{figure}
:label: fig-ftm-simulated-ground-build

:::{anywidget} figures/simulated_ground.mjs
:css: figures/start.css

{
  "figure": "build",
  "alt": "The light of one pixel of Buenos Aires from 2050 to 2375 nanometres, built in three steps. The Sun alone is a smooth slope. The ground takes most of it. The air cuts notches into it. In the bands up to 2190 nanometres, which are fitted, the copy lies on the measured light. Beyond that the copy is darker, by a tenth and more"
}
:::

Build the pixel step by step, and try a dark and a bright one.
::::

(ftm-simulated-ground-step-2)=
### Step 2: Which ground, and how much water?

The library holds roofs, roads and walls that were measured in Santa Barbara [@herold2004], and the soils, rocks and plants that NASA's EMIT mission uses. In the logarithm we take the mean spectrum $\bar{\mathbf{r}}$ and the first 12 patterns $\mathbf{P}$, as in [14.2](#ftm-other-bands). A ground is then 12 numbers $\mathbf{z}$:

$$
\begin{aligned}
\ln \boldsymbol{\rho} &= \bar{\mathbf{r}} + \mathbf{P} \mathbf{z}
\end{aligned}
$$ (ftm-simulated-ground-eq-ground)

So a pixel has 13 unknowns, and 41 bands between 1,545 and 2,190 nm where methane does next to nothing. We look for the $\mathbf{z}$ and the $w$ that explain those bands best, and we hold them near what the library and a normal sky say. That's ridge regression, and since the water bends the light a little, we repeat it three times.

The water comes out at 1.14 times the standard atmosphere, from 1.04 to 1.27 over the city. Nobody measured it for us on that day, so we can't check it. But it's what you'd expect of mild weather, and it's found in every pixel.

(ftm-simulated-ground-step-3)=
### Step 3: What does the copy miss?

Now the copy has to say something about bands that it hasn't seen.

In the bands that were fitted it's right to 1.2 %. In the bands of methane it's off by **7.1 %**. And it isn't random:

::::{figure}
:label: fig-ftm-simulated-ground-camera

:::{anywidget} figures/simulated_ground.mjs
:css: figures/start.css

{
  "figure": "camera",
  "alt": "The mean of the real light minus the copy in each band, for two scenes. Up to 2190 nanometres both are near zero. Beyond, both climb, to 8 percent over Buenos Aires and 7 over Flevoland at 2300 nanometres, and to 11 and 12 at 2375. If water took nothing between its lines, the error would be 3 percent at 2375 nanometres and still 6 at 2300"
}
:::

Point at a band.
::::

Real light is brighter than the copy, by 8 % at 2,300 nm and 11 % at 2,375. Nearly the same happens over the fields of Flevoland, with another Sun, another sky and another ground. So it isn't Buenos Aires. It's something in the lamp, in the foil or in the camera.

One suspect is the faint absorption of water between its lines, which [9.2](#ftm-sun-to-sensor) added. Take it out altogether, and most of the error at 2,375 nm is gone. But at 2,300 nm three quarters of it stay. So it may be part of the story, and it isn't all of it. The spectrum of the Sun and the calibration of the camera are left, and from one scene we can't tell them apart.

What we do know is that the error hardly changes from place to place, and that's enough to take it out:

| What we take out | The copy is off by |
|:--|--:|
| nothing | 7.1 % |
| the mean error of each band in *Flevoland*, half a world away | 3.6 % |
| the mean error of each band in Buenos Aires | 2.7 % |
| … and in each column of the detector | **2.5 %** |

Look at the second row. It uses no clean pixel of the city at all. You can learn the camera's errors wherever there's no gas, and take them with you.

(ftm-simulated-ground-trust)=
**Don't trust the model too much.** Step 2 has a setting that looks harmless: how well we believe the light model in each band that we fit. We said 3 %. Say 1 %, and the copy fits better where we look and worse where we don't:

| We believe the model to | Off in the fitted bands | Off in the bands of methane |
|--:|--:|--:|
| 0.3 % | 1.0 % | **19.5 %** |
| 1 % | 1.1 % | 11.7 % |
| **3 %** | 1.2 % | **7.1 %** |
| 6 % | 1.4 % | 6.1 % |
| 10 % | 1.6 % | 6.1 % |

You know this from any fit that is carried on beyond its data, a cubic through the last week of sea level, say. The camera and the model disagree by a percent or so in the bands we fit. If we don't admit it, the 12 patterns bend to explain it, and what was 1 % where they're held becomes 10 % where they're free. A good fit tells you about the bands you fitted.

(ftm-simulated-ground-wrong)=
**And if the sky is wrong?** Then the copy is wrong too, in a way that looks like gas.

::::{figure}
:label: fig-ftm-simulated-ground-wrong

:::{anywidget} figures/simulated_ground.mjs
:css: figures/start.css

{
  "figure": "wrong",
  "alt": "The change of the copy in the bands of methane when the sky is wrong. Without water vapour the copy is 10 percent too bright on average and 40 percent too bright at 2375 nanometres, with a jagged pattern. With the Sun 10 degrees too high it changes by 1 to 3 percent, and with the standard water by 1 to 4"
}
:::

Put the wrong sky over the city.
::::

Leaving out the water makes the copy up to 39 % too bright, with a jagged pattern. A Sun that's 10° too high changes 1.3 % on average. So does the standard atmosphere's water, 1.2 %, where this city has 14 % more. And 1,000 ppm·m of methane takes 1.5 % of the light in the band at 2,320 nm. So you can't leave the water out, and being a bit wrong in it costs about as much as being 10° wrong in the Sun. (We kept the ground as it was in all three tries, and we left out that a higher Sun also lights the ground more. That part is the same in every band.)

(ftm-simulated-ground-judge)=
## Could it be real?

(ftm-simulated-ground-step-4)=
### Step 4: Ask a judge

A copy that's off by 2.5 % sounds good. But people train detectors on such copies, and a detector notices things that you don't. There's an honest test for that, a **classifier two-sample test** [@lopezpaz2017]. Give a machine real pixels and copies, let it learn the difference in one half of the scene, and ask it about pairs in the other half. If it's right half of the time, it's guessing, and the copy is perfect.

We make the copy better in steps. First any surface from the library, just as bright as the pixel. Then the surface that fits. Then the camera's errors, its noise, and at last what the library can't say, drawn at random with the right size and the right ties between bands.

::::{figure}
:label: fig-ftm-simulated-ground-pictures

:::{anywidget} figures/simulated_ground.mjs
:css: figures/start.css

{
  "figure": "pictures",
  "alt": "A part of Buenos Aires in infrared light as red, green and blue. Parks are dark red, houses pale. With any surface from the library the picture is the same city, covered in coloured glitter. With the right surfaces the copy can't be told from the real picture by eye"
}
:::

Can you see the difference? Switch between the real city and the copies.
::::

::::{figure}
:label: fig-ftm-simulated-ground-judge

:::{anywidget} figures/simulated_ground.mjs
:css: figures/start.css

{
  "figure": "judge",
  "alt": "How often two judges tell a real pixel from a copy. Boosted trees are right in 100 percent of the pairs for the first two copies, in nearly all for the third, then in 99 and 97. Two Gaussians fall from 100 to 92. A third button shows the false gas that a reader of methane finds: 310 parts per million metre in the real city and 358 in the last copy"
}
:::

Choose a judge.
::::

To your eye the last copies are perfect. To the judge they aren't, by far. Boosted trees pick the right one in 97 % of the pairs, and even two simple Gaussians do in 92 %. What's left gives them away. In the real city it depends on what stands there: a tin roof leaves something else than a street. Here we drew it from one bell curve, whatever the ground.

Does that matter? It depends on who uses the copy. The third button asks a reader of methane, the one of [14.2](#ftm-other-bands), to look for gas in each of the cities. None of them has any. In the real one a typical pixel shows ± 310 ppm·m that isn't there, and in the last copy ± 358. That's close.

But have a careful look at the other bars. "Any surface" gets 319, nearly the right number, with a city made of glitter. **One right number doesn't make a right copy.** And the clean copy, "the right surface", gets 0. In that city methane is easy, and a detector that trained there would be in for a shock.

(ftm-simulated-ground-code)=
## The code

`ForwardModel` of `radtrax` makes a pixel: lines of the gases, air, a ground, a camera. Here's a small version of this page. It makes up a ground with a bit of colour, hides the bands of methane, finds the ground from the others, and fills in the rest. It runs as it is, on a made-up spectrum that comes with `radtrax`, so its numbers aren't the ones above.

:::{dropdown} A pixel, from the bands that methane leaves alone
```python
import jax
import numpy as np
from radtrax import ForwardModel
from radtrax.atmosphere import ViewingGeometry, afgl_us_standard
from radtrax.instrument import BandInstrument
from radtrax.solvers import BeerLambert
from radtrax.spectroscopy import TableOpacity
from radtrax.spectroscopy.synthetic import synthetic_table
from radtrax.surface import Lambertian

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)

# the light model: lines, air, a white ground, and 32 bands of 5 nm
opacity = TableOpacity.from_datasets({"CH4": synthetic_table()})
nu = np.asarray(opacity.nu_cm)
nm = np.linspace(2289.0, 2362.0, 32)
bands = np.exp(-4 * np.log(2) * ((1e7 / nu - nm[:, None]) / 5.3) ** 2)
camera = BandInstrument(nu, bands / bands.sum(1, keepdims=True))
model = ForwardModel(opacity, BeerLambert(), camera)
angles = ViewingGeometry.from_angles(38.5, 0.0)
air = afgl_us_standard(gases=("CH4",))
white = lambda ppm: np.log(np.asarray(model(air.with_vmr("CH4", ppm * 1e-6), Lambertian(1.0), angles)))
none, clean, leaky = white(1e-6), white(1.9), white(2.9)               # ln light        (B,)

# a library of smooth grounds, and its first patterns
t = (nm - nm.mean()) / 50
library = np.log(0.3) + rng.normal(size=(500, 3)) @ np.stack([np.ones_like(t), 0.3 * t, 0.2 * t**2])
mean = library.mean(0)
P = np.linalg.svd(library - mean, full_matrices=False)[2][:3].T             # (B, 3)

# a pixel with a ground of its own, a plume, and 0.2 % noise
ground = np.log(0.3) + np.array([0.4, -0.2, 0.1]) @ np.stack([np.ones_like(t), t, t**2])
y = ground + leaky + 0.002 * rng.normal(size=nm.size)

# the ground from the bands that methane leaves alone, then all bands
free = none - clean < 0.002
z = np.linalg.lstsq(P[free], (y - clean - mean)[free], rcond=None)[0]       # (3,)
copy = clean + mean + P @ z
print(f"{free.sum()} of {nm.size} bands are free of methane")
print(f"there the copy is off by {100 * np.std((y - copy)[free]):.1f} %")
shadow = clean - leaky                                                      # what the plume took  (B,)
print(f"of the plume's shadow we find {100 * (copy - y) @ shadow / (shadow @ shadow):.0f} %")
```
:::

It finds 80 % of the plume. Change the seed of the random numbers, and you get anything from 30 to 170 %. The six free bands sit at the two ends, and 0.2 % of noise in them swings the middle. That's the lesson of the last table once more.

The real thing is in [`surfaces.py`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background/surfaces.py) and [`light.py`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background/light.py) of the report.

(ftm-simulated-ground-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the library holds every ground | plastic greenhouses, solar panels, paint with its own bands near 2.3 µm | a roof that looks like methane | more spectra, or the scene itself, as in [14.2](#ftm-other-bands) |
| one air for all pixels, but for the water | mountains: less air above a summit | a methane map with the shape of the hills | a height for each pixel |
| no light from haze | dust and smoke | dark pixels too bright | [9.4](#ftm-haze) |
| the camera's errors stay the same | months go by, or the detector warms up | the 3.6 % grows | learn them again on a clean scene |
| the background has normal methane | a city full of small leaks | the excess is too small | the methane of a model of the air |

If you remember one thing: **a simulation knows what it has been told. Check it where you can see, before you trust it where you can't.**

Next, in [14.4](#ftm-learned-ground), we hand the whole job to a network.

(ftm-simulated-ground-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\hat{\mathbf{y}}$ | the light of the copy | $(D_b,)$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\mathbf{e}$ | the Sun's light off a flat white ground, without air | $(D_b,)$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\boldsymbol{\rho}$ | the share of the light that the ground sends back | $(D_b,)$ | — |
| $\mathbf{a}(w)$ | the logarithm of what the air lets through | $(D_b,)$ | — |
| $w$ | the water vapour, over that of the standard atmosphere | scalar | — |
| $\bar{\mathbf{r}}$, $\mathbf{P}$ | the mean and the patterns of the library, in the logarithm | $(D_b,)$, $(D_b, 12)$ | — |
| $\mathbf{z}$ | the ground as 12 numbers | $(12,)$ | — |

:::

:::{dropdown} Words

- **Background**: the light of a pixel as it would be without the plume.
- **Reflectance**: the share of the light that a ground sends back, band by band.
- **Spectral library**: reflectances that somebody measured, with a label.
- **Forward model**: from the state of the world to what the camera sees.
- **Ridge regression**: least squares that is held near a first guess.
- **Classifier two-sample test**: if a machine can't tell two samples apart, they're alike enough.
- **AUC**: how often a judge picks the right one of a pair. 0.5 is a coin.
- **Detector column**: one of the camera's cells. It draws one line on the ground as the satellite flies, so its errors are stripes.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-background/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-background). The scene is Tanager-1 open data, © Planet Labs PBC, CC BY 4.0. The urban spectra come with `isofit`, the others with EMIT's open code, both Apache 2.0.
