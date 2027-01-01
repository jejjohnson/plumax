---
title: "9.4 · Scattering: Rayleigh, aerosol, two streams"
subtitle: "Follow the methane · the light through the gas"
short_title: "9.4 Scattering and haze"
description: "Haze sends light into the satellite that never touched the ground, and it makes other light take longer ways. Over dark ground that hides methane, over bright ground it fakes it. We put made-up desert dust over a real image of Madrid, and the map of the city shows up as methane. We work it out with photons, one by one, and with layers of haze."
label: "ftm-haze"
date: "2026-12-31"
keywords: ["methane", "scattering", "aerosol", "Rayleigh", "two-stream", "adding-doubling", "Monte Carlo", "albedo bias", "desert dust", "haze"]
abbreviations:
  AOD: aerosol optical depth
  AERONET: a network of sun photometers on the ground
---

+++ {"part": "abstract"}

Until now each photon had one way to go: down, off the ground, up. Real air holds dust and droplets, and they push photons off that way. Two things happen. Some photons turn round in the haze and miss part of the methane, and others zigzag or bounce twice and see more of it. Which one wins depends on how bright the ground is. So a haze that's the same everywhere paints the *ground* into the methane map. With made-up desert dust over Madrid, somebody who forgot the haze finds 21 ppb too much methane over asphalt, 98 too much over a bright roof, and 105 too little over water. A plume of 1,000 ppm·m is 113 ppb. We follow single photons first, then build a fast solver for layers of haze, and check one against the other.

+++

(ftm-haze-problem)=
## The problem

In [9.2](#ftm-sun-to-sensor) light only got lost. A photon was absorbed, or it went straight on. Then the length of its way is known, $A$ times the height of the air, and from the shadow you get the gas.

But look at a hazy city from a plane. The dark river isn't dark. There's a veil of light over it, and that light has never been in the river. **What does a satellite make of the methane when some of its light took another way?**

You know this veil from ocean colour. Over open water up to nine tenths of the blue light that a satellite sees is the sky's, and the sea is what's left. In the short-wave infrared we're luckier, as we'll see, but we ask for much more: a tenth of a percent.

### Running example: a city scene

A piece of the south-east of Madrid, 3.2 by 2.4 km, seen by Sentinel-2 in July 2024. It has a pond, asphalt, dry grass, bare soil and bright roofs, and the ground reflects from 4 % to more than half of the light. Deep, clear water is darker than that pond, so the tables take 1 % for water.

Over it we put two skies. Both are made up, with sizes like the ones that AERONET measures [@dubovik2002]:

| | City haze | Desert dust |
|:--|--:|--:|
| optical depth at 550 nm, where you see it | 0.3 | 0.5 |
| … at 2,320 nm, where methane is | **0.05** | **0.38** |
| from the ground up to | 2 km | 4 km |
| share of the light it doesn't absorb, $\varpi$ | 0.90 | 0.97 |
| how much it throws forward, $g$ | 0.60 | 0.70 |

To the eye the two are alike. In the infrared they aren't. Smoke from traffic is made of grains that are much smaller than the wave, and at 2.3 µm the light doesn't notice them. Dust grains are larger than the wave, and they stop it as well as before.

(ftm-haze-idea)=
## The idea

**ELI5: snooker in the fog.** Without haze a photon plays one bank shot: off the cushion and into the pocket. Now put some balls on the table. Some shots hit a ball right away and come back without ever touching the cushion. Others hit the cushion, then a ball, then the cushion again. If you count the length of the way to find out how much felt there was, the first kind says "less" and the second kind says "more".

So we split the light in three.

:::{prf:algorithm} The light of a hazy scene
:label: ftm-haze-alg

**Input:** the gases and the haze in each layer, the angles, and the ground's reflectance $\rho$.

1. Follow photons one by one, to see what can happen ([Step 1](#ftm-haze-step-1)).
2. Sum them up in three numbers for each colour: the **path** light, the **way** down and up, and the share that comes back to the ground **again** ([Step 2](#ftm-haze-step-2)).
3. Compute the three fast, by stacking thin layers of haze ([Step 3](#ftm-haze-step-3)).
4. Hand the light to somebody who doesn't know about the haze, and see what methane they find ([Step 4](#ftm-haze-step-4)).
:::

(ftm-haze-light)=
## The light

(ftm-haze-step-1)=
### Step 1: One photon at a time

The honest way is to roll dice. A photon flies a random distance and hits a grain. It's absorbed, or it turns by a random angle, mostly forward. If it gets to the ground, it bounces. We do that 400,000 times, and count at every turn how much light goes straight up to the satellite.

::::{figure}
:label: fig-ftm-haze-photons

:::{anywidget} figures/haze.mjs
:css: figures/start.css

{
  "figure": "photons",
  "alt": "Sixty photons that come in at an angle through a layer of dust 4 kilometres thick. Most go straight to the ground and leave it in all directions. Some are turned in the dust on the way, and three turn back before they reach the ground"
}
:::

Look at the photons that touched the ground, and at the ones that never did.
::::

Over bright ground ($\rho = 0.45$) and in desert dust, 4.3 % of the light that goes up to the satellite never touched the ground. Its way through the dust layer is 0.87 times the straight one. The rest went to the ground at least once, and its way is 1.17 times the straight one. **Short ways hide gas, and long ways fake it.**

(ftm-haze-step-2)=
### Step 2: Three numbers for each colour

You don't need the photons again for every ground. For matt ground, the light at the satellite is always the same sum:

:::{important} The light over any ground

$$
\begin{aligned}
R(\nu) &= P(\nu) + \frac{\rho \, W(\nu)}{1 - \rho \, S(\nu)}
\end{aligned}
$$ (ftm-haze-eq-three)

$R$ is how bright the ground *looks*, as a reflectance. $P$ is the **path** light, which never touched the ground. $W$ is the **way**, the share that gets down and up. $S$ is the share of the light from the ground that the haze sends back, to try **again**.
:::

The fraction is an old friend, the sum of all the bounces: once is $\rho W$, twice is $\rho S \cdot \rho W$, and so on. $1 + \rho S + (\rho S)^2 + \dots = 1/(1 - \rho S)$.

**Check the limit.** Without haze $P = S = 0$ and $W = e^{-A\tau}$. That's the model of 9.2.

**Check the number.** In a gap between the lines, desert dust has $P = 0.019$, $W = 0.888$ and $S = 0.098$. A ground with $\rho = 0.08$ looks like $0.019 + 0.071/0.992 = 0.091$. A dark ground looks brighter than it is.

::::{figure}
:label: fig-ftm-haze-three

:::{anywidget} figures/haze.mjs
:css: figures/start.css

{
  "figure": "three",
  "alt": "The light at the satellite split in three. Over a ground that reflects 8 percent and under desert dust, 21 percent of it never touched the ground, 78 percent went down and up once, and under 1 percent bounced more than once. Over darker ground the first part grows, over brighter ground the last"
}
:::

Make the ground brighter or darker.
::::

(ftm-haze-colours)=
**And the air itself?** Air scatters too. That's **Rayleigh** scattering, and it makes the sky blue. It falls with the fourth power of the wavelength:

$$
\begin{aligned}
\tau_\text{Ray} &\approx 0.0086 \left( \frac{\lambda}{1\,\mu\text{m}} \right)^{-4}
\end{aligned}
$$ (ftm-haze-eq-rayleigh)

With two small extra terms, that's 0.36 at 400 nm and 0.0003 at 2,320 nm, a thousand times less. For methane you can forget it.

::::{figure}
:label: fig-ftm-haze-colours

:::{anywidget} figures/haze.mjs
:css: figures/start.css

{
  "figure": "colours",
  "alt": "The light that the sky alone sends up, from 400 to 2500 nanometres, on a scale of powers of ten. All three skies start between 10 and 20 percent in the blue. Clear air falls in a straight line to 0.01 percent at 2300 nanometres. City haze falls to 0.25 percent. Desert dust stays near 2 percent"
}
:::

Point at a colour.
::::

So haze, not air, is the problem in the infrared, and dust more than smoke. If you judge a day by how it looks to the eye, you'll misjudge the methane.

(ftm-haze-step-3)=
### Step 3: Layers of haze, stacked

Photons are honest and slow. A spectrum has thousands of colours, and each needs its own photons. There's a trick that is as old as computers, called **adding and doubling**.

1. Take a layer of haze that's so thin that light is scattered at most once. For that layer you can write down what comes back, $\mathbf{R}$, and what gets through, $\mathbf{T}$.
2. Lay it on a copy of itself. Light bounces between the two, and the sum of the bounces is one matrix inverse. Now the layer is twice as thick.
3. Do it 16 times, and it's $2^{16} = 65{,}536$ times as thick.
4. Put different layers on top of each other in the same way.

$\mathbf{R}$ and $\mathbf{T}$ are matrices because the light may come from any angle and leave at any other one. So we have to choose a few angles.

**Two streams** is the smallest choice: one angle up, one angle down. It's in every climate model. Is it enough here? We compared each choice with the 400,000 photons, for the dust over bright ground:

| Angles each way | All the light | The path light alone |
|--:|--:|--:|
| 1 (two streams) | −3.5 % | **−69 %** |
| 2 | +0.7 % | +11 % |
| 4 | 0.0 % | +3 % |
| **8** | **−0.1 %** | **+0.8 %** |
| 16 | −0.1 % | −0.3 % |

Two streams get the total nearly right, because over bright ground most of the light comes from the ground. That's the climate model's question: how much energy goes up? But our question is how much light goes in *one direction* without touching the ground, and there it misses two thirds. We use 8 angles.

(ftm-haze-methane)=
## The methane

(ftm-haze-step-4)=
### Step 4: What somebody reads who forgot the haze

Now we play a trick on a good retrieval. It has eleven bands like EMIT's, from 2,280 to 2,354 nm. It knows the air, and it fits four numbers: the brightness of the ground, its slope over the colours, the methane and the water. It only doesn't know that there's haze.

::::{figure}
:label: fig-ftm-haze-misread

:::{anywidget} figures/haze.mjs
:css: figures/start.css

{
  "figure": "misread",
  "alt": "The methane that is misread against the brightness of the ground, under desert dust. Over very dark ground it's 140 parts per billion too little. It crosses zero near a reflectance of 5 percent, and over a bright ground of 45 percent it's about 100 too much. A real plume of 125 is read as 64 over water and 143 over a bright roof"
}
:::

Change the haze, and point at a ground.
::::

| Ground | Reflects | City haze fakes | Desert dust fakes |
|:--|--:|--:|--:|
| water | 1 % | −24 ppb | −105 ppb |
| asphalt | 8 % | +4 ppb | +21 ppb |
| dry grass | 12 % | +6 ppb | +40 ppb |
| bare soil | 25 % | +9 ppb | +70 ppb |
| a bright roof | 45 % | +13 ppb | +98 ppb |

It's the two kinds of photons again. Over dark ground the path light wins. It turned round in the dust, so it has seen a tenth less methane than it should, and some gas seems to be missing. Over bright ground the longer ways win. The dust makes light zigzag down to the ground and up again, and some of it bounces twice, so there seems to be more. If we forbid the second bounce, the roof still fakes 56 ppb of its 98. In between, near 5 % for the dust, the two cancel. It isn't that the haze does nothing there. Two mistakes happen to agree.

**The plume suffers too.** A plume of 1,000 ppm·m is 113 ppb of the column. Our reader finds 125 without any haze: it scales the methane of the *whole* column, and a plume sits near the ground, where a kilogram counts more ([9.5](#ftm-slopes) shows why). In desert dust it finds 143 over a bright roof and only 64 over water.

Now a whole city:

::::{figure}
:label: fig-ftm-haze-city

:::{anywidget} figures/haze.mjs
:css: figures/start.css

{
  "figure": "city",
  "alt": "A map of the methane that is read over 3.2 by 2.4 kilometres of Madrid. With clean air it's even. With desert dust the city itself appears: a pond is blue, for too little, and bare soil and roofs are orange, for too much. A button adds a leak, and its plume is a long orange wedge"
}
:::

The methane that somebody reads who forgot the dust. Choose another sky, and open the leak.
::::

There's no methane source on that map until you press the button. With dust, the pond, the roads and the bare soil all show up in it. The haze is the same everywhere. What differs is the ground.

This is why people who map plumes are wary of a "plume" that has the shape of a field or a roof. It's a good habit: **put the methane map next to the image, and see if you can recognise the ground.**

(ftm-haze-do)=
## What can you do about it?

- **Look at the neighbours.** Within a few hundred metres the haze is even. Over even ground its error is even too, and it drops out when you compare. That's how plume tools work, and it's why deserts are easy and cities hard.
- **Divide by a second gas.** Carbon dioxide at 1.6 µm goes through the same haze on the same ways, and we know how much there is. The ratio of the two is nearly free of haze. It's called the **proxy** method.
- **Fit the haze.** Oxygen at 760 nm never changes, so its lines measure the length of the way. TROPOMI's full-physics retrieval works like that.
- **Throw the pixel away.** Most products do that with the dustiest ones, and with water.

(ftm-haze-code)=
## The code

`radtrax` doesn't scatter light yet. So here's Step 1 in 40 lines of NumPy: dust, a ground, and photons. It gives the three parts of Step 2 without gas, and it takes two seconds.

:::{dropdown} Photons through dust
```python
import numpy as np

rng = np.random.default_rng(0)
N, top = 200_000, 4.0                            # photons, and km of dust
depth, keeps, g = 0.376, 0.97, 0.70              # the dust: how much, how white, how much forward
mu0 = np.cos(np.deg2rad(35.0))                   # the Sun
phase = lambda c: (1 - g**2) / (1 + g**2 - 2 * g * c) ** 1.5   # Henyey and Greenstein's law


def seen(ground, bounces=30):
    """The light that goes straight up: all of it, and the part that never touched the ground."""
    z, down = np.full(N, top), np.full(N, -mu0)  # height, and the cosine of the direction
    weight, landed = np.ones(N), np.zeros(N, bool)
    everything = never = 0.0
    for _ in range(bounces):
        z = z + down * rng.exponential(size=N) * top / depth     # km to the next hit
        out, soil = z >= top, z <= 0
        weight, z = np.where(out, 0.0, weight), np.clip(z, 0, top)
        landed |= soil
        # the chance to leave straight up from here, and to get through what lies above
        up = np.where(soil, ground, keeps * phase(down) / 4) * np.exp(-depth * (1 - z / top))
        everything += (weight * up).sum() / N
        never += (weight * up)[~landed].sum() / N
        weight *= np.where(soil, ground, keeps)
        # a new direction: anywhere above the ground, or close to the old one in the dust
        u = rng.uniform(size=N)
        turn = (1 + g**2 - ((1 - g**2) / (1 - g + 2 * g * u)) ** 2) / (2 * g)
        side = np.sqrt((1 - turn**2) * (1 - down**2)) * np.cos(2 * np.pi * rng.uniform(size=N))
        down = np.where(soil, np.sqrt(rng.uniform(size=N)), np.clip(down * turn + side, -1, 1))
    return everything, never


for name, ground in {"water": 0.01, "asphalt": 0.08, "soil": 0.25, "bright roof": 0.45}.items():
    light, path = seen(ground)
    print(f"{name:12s} reflects {ground:.2f} and looks like {light:.3f},",
          f"{100 * path / light:.0f} % of that never touched it")
```
:::

Asphalt that reflects 0.08 looks like 0.091, as in the check of Step 2. The solver with layers and doubling is in [`scatter.py`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-full-light/scatter.py) of the report. It's 100 lines more.

(ftm-haze-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the haze is even over the scene | near a chimney, a fire, a dust front | the haze has the shape of a plume | a haze map from the visible bands |
| flat layers, no sideways light | a dark pixel beside a bright one | the bright one shines into the dark one, up to a few kilometres in dust | photons in three dimensions |
| round grains, one mean angle $g$ | real dust is ragged | another path light, by tens of percent | measured phase functions |
| only lines absorb | near 2.2 µm and beyond | 3.5 % too much light in a band of EMIT | the water between the lines, from [9.2](#ftm-sun-to-sensor) |
| no clouds | a thin cirrus at 10 km | light that has seen only a quarter of the methane | a band at 1.38 µm, where only cirrus is bright |
| the haze sits at the bottom, evenly | dust from far away comes in at 3 km | more methane is hidden | the height from a lidar |

If you remember one thing: **haze doesn't add a constant. It prints the ground into the gas.**

Next, in [9.5](#ftm-slopes), we ask the model for its slopes, and make a copy of it that's fast.

(ftm-haze-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\varpi$ | the share of the stopped light that is scattered and not absorbed | $[0, 1]$ | — |
| $g$ | the mean cosine of the angle by which light is turned: 1 is straight on, 0 is any direction | $(-1, 1)$ | — |
| $\rho$ | the ground's reflectance | $[0, 1]$ | — |
| $R$ | how bright the ground looks from above | $\mathbb{R}_{\geq 0}$ | — |
| $P$ | the light that never touched the ground | $\mathbb{R}_{\geq 0}$ | — |
| $W$ | the share that gets down and up, once | $[0, 1]$ | — |
| $S$ | the share of the ground's light that comes back to it | $[0, 1)$ | — |
| $\tau_\text{Ray}$ | the optical depth of the air's own scattering | $\mathbb{R}_{>0}$ | — |
| $\mathbf{R}$, $\mathbf{T}$ | what a layer sends back and lets through, from each angle to each | $\mathbb{R}^{n \times n}$ | — |

:::

:::{dropdown} Words

- **Aerosol**: small solid or liquid grains in the air. Haze, smoke and dust are aerosols.
- **Aerosol optical depth (AOD)**: how much of a straight ray they stop.
- **Rayleigh scattering**: scattering by the molecules of the air.
- **Henyey–Greenstein**: a simple law for the angles by which grains turn the light. We use it for both skies.
- **Two-stream**: a model with one direction up and one down.
- **Adding–doubling**: build a thick layer out of thin ones, twice as thick each time.
- **Monte Carlo**: roll dice many times and take the mean.
- **Albedo bias**: an error in the gas that follows the brightness of the ground.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-full-light/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-full-light). The formula for Rayleigh scattering is Hansen and Travis' [@hansen1974]. The city is modified Copernicus Sentinel data of 2024.
