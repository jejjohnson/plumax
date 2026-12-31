---
title: "9.2 · Sun, surface, layers, sensor: radiance end to end"
subtitle: "Follow the methane · the light through the gas"
short_title: "9.2 Sun to sensor"
description: "Everything between the Sun and a number in a satellite image, in one line of maths: the Sun, its slant, the ground, the air with all its gases, and the bands of the sensor. Then we test it on 82 clear passes of Sentinel-2 over one piece of the Algerian desert."
label: "ftm-sun-to-sensor"
date: "2026-12-31"
keywords: ["methane", "radiance", "solar spectrum", "surface reflectance", "forward model", "water vapour continuum", "Sentinel-2", "EMIT", "Langley plot", "radtrax"]
abbreviations:
  HITRAN: a public database of the lines of gases
  EMIT: an imaging spectrometer on the space station
  SNR: signal-to-noise ratio
---

+++ {"part": "abstract"}

This is the page where the pieces meet. We start with the light of the Sun above the air, tilt it, bounce it off a desert, send it twice through 49 layers with five gases, and let a satellite add up its bands. Out comes a radiance, the number that a satellite really measures. At 2317 nm the Sun sends 68 mW on each square metre and nanometre, and 7.1 mW a steradian come back. Then we ask if any of this is true. A piece of the Algerian desert hardly changes through a year, so we use it as a lamp and look at it through the air on 82 clear passes. With all the water in the model, it gets the change of the light right to a fifth. Without the faint absorption *between* the water lines, it's wrong by a factor of two.

+++

(ftm-sun-to-sensor-problem)=
## The problem

So far we only talked about *shares* of light. "The band loses 12 %." But a satellite doesn't report a share. It reports how much light it got, and it has never seen the scene without air.

So the question of this page is: **what number does the satellite measure, and which part of it is the methane?**

It's the ocean-colour problem, turned upside down. There you measure the light above the air, take away what the air did, and keep the sea. Here the air is what we want, and the ground is in the way. The chain from the Sun to the sensor is the same one.

### Running example: a desert scene

- **The ground.** Dunes and gravel near Hassi Messaoud in Algeria. It's bright and dry, and it reflects 55 % of the light near 2.2 µm.
- **The light.** The Sun is 35° from straight up, and the satellite looks straight down.
- **The Sun.** Kurucz's spectrum of the Sun above the air, with a value every 0.1 nm. It's the one that `isofit` [@thompson2018] brings along, the open code that turns EMIT's images into reflectance.
- **The air.** The 49 layers of [9.1](#ftm-layers), now with methane, water vapour, carbon dioxide, nitrous oxide and carbon monoxide.
- **The sensor.** Bands as wide as those of EMIT, 8.8 nm, one every 7.4 nm.

(ftm-sun-to-sensor-idea)=
## The idea

**ELI5: a letter with many stamps.** The light is a letter that travels from the Sun to the satellite. Every office on the way puts its stamp on it: the Sun, the slant, the air, the ground, the air again, the camera. You only get to see the envelope at the end. To read the stamp of the methane, you have to know what all the other stamps look like.

Luckily each stamp is a multiplication. So we can go through them one by one.

:::{prf:algorithm} From the Sun to a band
:label: ftm-sun-to-sensor-alg

**Input:** the Sun's spectrum $E(\nu)$, the ground $\rho$, the layers of the air, two angles, and the bands $B_b(\nu)$.

1. Tilt the sunlight and bounce it off the ground ([Step 1](#ftm-sun-to-sensor-step-1)).
2. Take out what the air absorbs on the way down and up ([Step 2](#ftm-sun-to-sensor-step-2)).
3. Add up the light in each band ([Step 3](#ftm-sun-to-sensor-step-3)).

**Output:** the radiance $y_b$ of each band.
:::

::::{figure}
:label: fig-ftm-sun-to-sensor-chain

:::{anywidget} figures/sun_to_sensor.mjs
:css: figures/start.css

{
  "figure": "chain",
  "alt": "Light against the wavelength from 2060 to 2385 nanometres, in four stages. Above the air it falls smoothly with small dark lines. Off the ground it has the same shape and is weaker. After the air it's full of deep shadows, most of all beyond 2300 nanometres and below 2080. In the bands only 44 dots are left"
}
:::

Go through the stages with the buttons, and move the Sun and the ground.
::::

(ftm-sun-to-sensor-steps)=
## The chain

(ftm-sun-to-sensor-step-1)=
### Step 1: The Sun, its slant and the ground

Above the air the Sun sends $E(\nu)$ through each square metre that faces it. The ground doesn't face it. At an angle $\theta_s$ the same beam covers more ground, so each square metre gets $\cos\theta_s$ of it.

A share $\rho$ comes back. We assume it goes equally bright in all directions. Then a satellite sees $\rho/\pi$ of what fell on the ground, in each steradian:

$$
\begin{aligned}
I_0(\nu) &= \frac{\cos\theta_s}{\pi} \, E(\nu) \, \rho(\nu)
\end{aligned}
$$ (ftm-sun-to-sensor-eq-ground)

:::{prf:assumption} The ground is matt
:label: ftm-sun-to-sensor-matt

The ground looks equally bright from everywhere. It's called a **Lambertian** surface. Sand is close to it. Water isn't: it's a mirror.
:::

**Why $\pi$ and not $2\pi$?** Half a sphere has $2\pi$ steradians. But light that leaves close to the horizon is spread over a tilted patch, just like the sunlight was. If you add that up, half a sphere counts for $\pi$.

(ftm-sun-to-sensor-step-2)=
### Step 2: Down and up through the air

The light goes through every layer twice, down at an angle and straight up. That's the air mass from [8.3](#ftm-light-path), $A = 1/\cos\theta_s + 1/\cos\theta_v = 2.22$. The optical depth is the sum over the layers from [9.1](#ftm-layers-step-2), and now over the gases $g$ as well:

:::{important} The light on top of the air

$$
\begin{aligned}
I(\nu) &= \frac{\cos\theta_s}{\pi} \, E(\nu) \, \rho(\nu) \, e^{-A \tau(\nu)} \\
\tau(\nu) &= \sum_g \sum_l k_g(\nu; T_l, p_l) \, X_{g,l}
\end{aligned}
$$ (ftm-sun-to-sensor-eq-top)

:::

Which gas takes which colour?

::::{figure}
:label: fig-ftm-sun-to-sensor-gases

:::{anywidget} figures/sun_to_sensor.mjs
:css: figures/start.css

{
  "figure": "gases",
  "alt": "The light that gets through each gas. Methane takes most between 2200 and 2385 nanometres, with its deepest shadows beyond 2300. Water vapour takes a little everywhere and a lot beyond 2350. Carbon dioxide has two bands below 2080 nanometres. Nitrous oxide and carbon monoxide have weak bands near 2110 and 2260"
}
:::

Switch the gases on and off, and point at a colour.
::::

At 2320 nm methane alone takes 22 %, and water vapour 5 %. Carbon dioxide does nothing there. So water is the one to watch. It's also the one that changes: our standard air holds 1.4 cm of water, and over this desert we'll see everything from 0.4 to 3.2 cm.

(ftm-sun-to-sensor-between)=
**Water between the lines.** There's one more thing about water, and it's easy to miss. Between its lines there's a faint, smooth absorption that no list of lines contains. It's the **water-vapour continuum** from [7.3](#ftm-line-by-line-continuum), and it has been measured many times. We take it from the MT_CKD model [@mlawer2012]. Remember it, because the desert will ask for it.

(ftm-sun-to-sensor-step-3)=
### Step 3: The sensor adds up its bands

Each band $b$ reports the mean of the light, weighed with its response:

$$
\begin{aligned}
y_b &= \frac{\int B_b(\nu) \, I(\nu) \, \mathrm{d}\nu}{\int B_b(\nu) \, \mathrm{d}\nu}
\end{aligned}
$$ (ftm-sun-to-sensor-eq-band)

Here's the whole budget for three satellites. The band of TROPOMI is a narrow channel that sits on a strong methane line, at 2317.1 nm:

| mW per m² and nm | Sentinel-2 B12 | EMIT, 2317 nm | TROPOMI, 2317.1 nm |
|:--|--:|--:|--:|
| the Sun, above the air | 82.3 | 67.9 | 66.2 |
| … on flat ground, Sun at 35° | 67.4 | 55.6 | 54.2 |
| … that the ground sends back | 37.1 | 30.6 | 29.8 |
| … towards the satellite, for each steradian | 11.8 | 9.7 | 9.5 |
| … **after the air** | **10.6** | **7.1** | **2.6** |

**Check the units.** $E$ is in W m⁻² nm⁻¹. $\rho$, the cosine and the exponential have no unit, and $1/\pi$ is per steradian. So $y$ is in W m⁻² nm⁻¹ sr⁻¹. That's a **radiance**.

**Check the number.** For EMIT, $67.9 \times 0.819 \times 0.55 / \pi = 9.7$. The air leaves 73 % of that, so 7.1.

(ftm-sun-to-sensor-forget)=
## What if you forget a stage?

This is the table I'd put on the wall. Each row leaves out or simplifies one thing, and shows how much the light changes:

| You forget … | Sentinel-2 B12 | EMIT | TROPOMI |
|:--|--:|--:|--:|
| the slant of the sunlight | +22 % | +22 % | +22 % |
| that the Sun is farther away in July | +3.4 % | +3.4 % | +3.4 % |
| the Sun's real spectrum (you take a black body at 5,772 K) | −9.3 % | −7.6 % | −5.3 % |
| that the light comes *down* through the air too | +5.4 % | +16 % | +83 % |
| the water vapour | +5.3 % | +8.5 % | +7.4 % |
| … only the part between its lines | +1.3 % | +3.5 % | +3.5 % |
| the carbon dioxide | +0.2 % | 0 | 0 |

The first two rows look terrible, and they're harmless. They change every colour by the same share, so they look like a brighter ground. Methane is a *pattern* over the colours. What hurts is the rows where the pattern moves.

(ftm-sun-to-sensor-sunlines)=
### The Sun has dark lines of its own

The Sun has an atmosphere too, and gases in it. So its light arrives with dark lines already in it, before it has met any air.

::::{figure}
:label: fig-ftm-sun-to-sensor-narrow

:::{anywidget} figures/sun_to_sensor.mjs
:css: figures/start.css

{
  "figure": "narrow",
  "alt": "Two curves from 2305 to 2385 nanometres, in channels a quarter of a nanometre wide. What our air leaves falls to a few percent in many lines. What the Sun's own gases leave stays near 100 percent, with dips of up to 9 percent"
}
:::

Point at a colour. The green curve is the Sun alone.
::::

In a channel as narrow as TROPOMI's, a line of the Sun takes up to 9 %. That's more than a plume does. So a satellite with narrow channels needs a good solar spectrum, or it looks at the Sun directly now and then and divides by that.

(ftm-sun-to-sensor-noise)=
## A plume against the noise

Now we can ask the real question in real units. Put a plume of 1,000 ppm·m into the air at the ground. How much light does it take, and is that more than the noise of the sensor?

The noise comes from a few numbers for each band of EMIT, also from `isofit`. It grows with the square root of the light, because light comes in photons.

::::{figure}
:label: fig-ftm-sun-to-sensor-noise

:::{anywidget} figures/sun_to_sensor.mjs
:css: figures/start.css

{
  "figure": "noise",
  "alt": "The light that a plume takes in each band, counted in noises of that band. For 1000 parts per million metre the bands beyond 2220 nanometres see between one and a half and five and a half times their noise, and the ones below 2190 see less than one"
}
:::

Change the plume and the ground.
::::

At 2343 nm the plume takes 1.5 % of the light. The light there is 373 times its noise, so the plume is 5.6 noises deep. If you add up all the bands you get 18. Make the ground dark, and the plume drowns.

That 18 is the best case. It holds if you know the ground and the air exactly, and nobody does. On real images the bumps of the ground are worse than the noise, and [chapter 13](#ftm-ch13) is about that.

(ftm-sun-to-sensor-lamp)=
## Is it true? A desert as a lamp

A model that agrees with itself proves nothing. So let's ask the real air.

In the 1900s, long before satellites, people measured the Sun through the air again and again while it sank. The Sun stays the same, so what changes is the air. It's called a **Langley plot**. We do it with the desert. A piece of 2.4 by 3.2 km of dunes near Hassi Messaoud hardly changes in a year, and Sentinel-2 passed over it on many clear days of 2024. We found 82 passes. Each time there was a different amount of water in the air, and the Sun stood at a different height.

:::{prf:algorithm} The desert as a lamp
:label: ftm-sun-to-sensor-lamp-alg

**Input:** what the satellite saw on each clear pass at 2.2 µm (B12) and 1.6 µm (B11), the angles, and the water in the air.

1. Divide the two bands. Whatever dims both in the same way drops out.
2. Compute the same ratio with our air, for the water and the angles of that day.
3. Allow the ground a ratio of its own, one number for each of the two satellites. They have slightly different bands, too.
4. Compare the ups and downs.
:::

The water comes with ESA's product. It's read from another band, at 945 nm, so our model has no hand in it.

::::{figure}
:label: fig-ftm-sun-to-sensor-lamp

:::{anywidget} figures/sun_to_sensor.mjs
:css: figures/start.css

{
  "figure": "lamp",
  "alt": "The measured ratio of the two bands against the computed one, a dot for each clear pass. With the whole model the dots follow the dashed line of a perfect model, and rise a little faster than it does. Without the water between the lines they rise twice as fast. The days with much water are at the lower left"
}
:::

Each dot is a clear pass. Point at one, and switch the water between the lines off.
::::

| | The satellite sees, for each 1 % that the model expects | 90 % range | What's left over |
|:--|--:|:-:|--:|
| the lines of all gases only | 2.09 % | 1.96 to 2.21 | 1.2 % |
| … and the water between the lines | **1.18 %** | 1.12 to 1.24 | **0.6 %** |

A perfect model would say 1. With the lines only, the real air does *twice* what we expect. Now add the faint absorption between the lines, the one that sounded like a detail. Most of the gap closes.

It doesn't close completely. The real air still does a fifth more than our model, and the range doesn't include 1. We can think of four reasons, and this test can't tell them apart: haze, which is thicker on wet summer days, a small bias in ESA's water, a ground that changes a little with the Sun's height, or a continuum that is stronger than MT_CKD's. If it were stronger by half, the 1.18 would be 0.97, with 1 inside the range.

One suspect looks innocent. We use the same standard air every day, and Algeria is hotter. But with 20 K more in every layer, all year, the 1.18 becomes 1.31, and that's farther from 1.

:::{note} The other thing we don't match
This test looks at *changes*. How much the air takes in total is a harder question. ESA's own correction says that 82 % of B12's light gets through on average, and 89 % of B11's. Ours says 90 % and 95 %. Theirs has haze in it and ours doesn't, but we haven't checked if that's all.
:::

(ftm-sun-to-sensor-code)=
## The code

`ForwardModel` is three parts in a row. `TableOpacity` gives the optical depths, `BeerLambert` carries the light and holds the Sun, and an instrument turns it into bands.

The block runs as it is, on a black-body Sun and on `synthetic_table()`, a made-up spectrum that comes with `radtrax`. So its numbers aren't the ones on this page.

:::{dropdown} The whole chain, and the same by hand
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

opacity = TableOpacity.from_datasets({"CH4": synthetic_table()})
nu = np.asarray(opacity.nu_cm)                                  # cm⁻¹                  (G,)
nm = 1e7 / nu

# 1. the Sun above the air, as a black ball at 5,772 K, W m⁻² nm⁻¹
x = nm * 1e-9
E = 2 * np.pi * 6.62607e-34 * 2.99792e8**2 / x**5 / np.expm1(0.0143878 / x / 5772.0)
E = E * 1e-9 * 4.6524e-3**2

# 2. the air, the ground, and the angles of the Sun and the satellite
air = afgl_us_standard(gases=("CH4",)).with_vmr("CH4", 1.9e-6)
ground = Lambertian(0.55)
angles = ViewingGeometry.from_angles(35.0, 0.0)

# 3. the bands of the satellite                                                       (B, G)
centres = np.array([2310.0, 2317.4, 2324.8, 2332.2])
bands = np.exp(-4 * np.log(2) * ((nm - centres[:, None]) / 8.8) ** 2)
bands /= bands.sum(axis=1, keepdims=True)

model = ForwardModel(opacity, BeerLambert(E), BandInstrument(nu, bands))
y = np.asarray(model(air, ground, angles))                      # W m⁻² nm⁻¹ sr⁻¹       (B,)

# the same by hand: the Sun, its slant, the ground, and the way through the air
A = 1 / np.cos(np.deg2rad(35.0)) + 1
tau = np.asarray(opacity(air)).sum(axis=0)
hand = bands @ (E * np.cos(np.deg2rad(35.0)) / np.pi * 0.55 * np.exp(-A * tau))
print("the model:", (1000 * y).round(3), "mW per m², nm and steradian")
print("by hand:  ", (1000 * hand).round(3))
```
:::

(ftm-sun-to-sensor-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| light only gets lost | haze, dust, thin clouds | light that never touched the ground | scattering, in [9.4](#ftm-haze) |
| the ground is matt | water, wet sand, fresh snow | a mirror that is dark or blinding | `RossLi` in `radtrax`, or a model of the waves |
| the ground has one brightness | vegetation, minerals, roofs | a colour of the ground that looks like a gas | many bands, in [chapter 12](#ftm-ch12) |
| the air sends no light itself | beyond 3 µm, and at night | a glow | thermal emission |
| no water between the lines | always, near 2.2 µm and beyond | a quarter to a half of the water's effect is missing | the continuum |

If you remember one thing: **what changes all colours alike is harmless. What changes the pattern looks like gas.**

Next, in [9.3](#ftm-slab-or-layers), we ask how much of this you could have had with one slab.

(ftm-sun-to-sensor-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $E(\nu)$ | the sunlight above the air | $\mathbb{R}_{>0}$ | W m⁻² nm⁻¹ |
| $\theta_s$, $\theta_v$ | the angle of the Sun and of the satellite, from straight up | $[0, 90)$ | degrees |
| $\rho(\nu)$ | the share of the light that the ground sends back | $[0, 1]$ | — |
| $A$ | the air mass, the length of the way over straight down once | $\geq 2$ | — |
| $\tau(\nu)$ | the optical depth of all gases in all layers | $\mathbb{R}_{\geq 0}$ | — |
| $k_g$, $X_{g,l}$ | the absorption of gas $g$, and its amount in layer $l$ | $\mathbb{R}_{\geq 0}$ | m² kg⁻¹, kg m⁻² |
| $I(\nu)$ | the light on top of the air, towards the satellite | $\mathbb{R}_{\geq 0}$ | W m⁻² nm⁻¹ sr⁻¹ |
| $B_b(\nu)$ | how much band $b$ listens to a colour | $\mathbb{R}_{\geq 0}$ | — |
| $y_b$ | what band $b$ reports | $\mathbb{R}_{\geq 0}$ | W m⁻² nm⁻¹ sr⁻¹ |

:::

:::{dropdown} Words

- **Irradiance**: the light that falls on a square metre, from everywhere.
- **Radiance**: the light that goes in one direction, for each square metre and steradian. It's what a camera measures.
- **Reflectance**: the share of the light that a surface sends back.
- **Lambertian**: matt, equally bright from all sides.
- **Fraunhofer lines**: the dark lines in the light of the Sun.
- **Continuum**: the smooth absorption between the lines of a gas.
- **Langley plot**: a steady lamp, seen through more and less air, to learn what the air does.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-full-light/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-full-light). The satellite data are modified Copernicus Sentinel data of 2024, and the water between the lines is MT_CKD 4.3, © Atmospheric and Environmental Research, Inc.
