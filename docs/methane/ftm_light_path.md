---
title: "8.3 · The light path: Sun, ground, satellite"
subtitle: "Follow the methane · the light through the gas"
short_title: "8.3 The light path"
description: "The light meets a plume twice, once on the way down and once on the way up. One number, the air mass, takes care of that. It runs from 2.1 in June to 2.9 in December over the Algerian desert. But a longer path doesn't give a stronger signal in proportion, and for gas high above the ground the plume throws two shadows."
label: "ftm-light-path"
date: "2026-12-31"
keywords: ["methane", "air mass factor", "solar zenith angle", "viewing geometry", "slant column", "plane-parallel", "background methane", "plume shadow", "desert", "radtrax", "radiomax"]
abbreviations:
  AMF: air-mass factor
  HITRAN: a public database of the lines of gases
---

+++ {"part": "abstract"}

A satellite doesn't look at sunlight. It looks at sunlight that came down through the air at an angle, hit the ground, and went up again. So each kilogram of gas is met more than once, and how often is one number, the air mass $A$. We follow it through a year at a desert oil field, where a satellite passes in the morning: it goes from 2.1 in June to 2.9 in December. That's 42 % more path, but a plume gets only 22 % darker, because the air's own methane uses up the rest. If you forget that methane, you expect 1.5 to 2 times too much signal. And one slab hides something else: with a low Sun, gas that is 200 m up throws two shadows on the ground, and the richest pixel reads 61 % too low. The sum over the plume is still right.

+++

(ftm-light-path-problem)=
## The problem

In [8.1](#ftm-one-slab) the light went through the gas once, straight down. In [8.2](#ftm-where-it-bends) we wrote $A = 2.22$ and $X_0 = 11$ g and went on. Now we look at both.

It matters because satellites come back. Say you watch the same leak in June and in December, and the plume looks darker in December. **Did the leak grow, or did the Sun sink?**

You have the same problem with ocean colour. The light that leaves the water in winter took a longer way through the air than in summer, and nobody would compare the two before correcting for that.

### Running example: a desert scene

Hassi Messaoud is an oil field in the Algerian desert, at 31.7° N. The ground is bright and flat and there are few clouds, so it's a good place to see methane. The satellite passes at 10:30 by the Sun, all year. For comparison we also look at the equator, the Permian Basin in Texas, London, and the gas fields of Yamal at 70° N.

::::{figure}
:label: fig-ftm-light-path-path

:::{anywidget} figures/light_path.mjs
:css: figures/start.css

{
  "figure": "path",
  "alt": "A flat slab of air on the ground. An arrow comes down from the Sun at 35 degrees from straight up, and another goes up to a satellite right above. The way down is 1.22 slabs long and the way up one, so the air mass is 2.22. With the Sun at 75 degrees and the satellite at 60 it is 5.86"
}
:::

Move the Sun and the satellite.
::::

(ftm-light-path-idea)=
## The idea

**ELI5: a slice of bread.** Cut a loaf straight down and the slice is small. Cut it at a slant and the slice gets long, though the loaf is the same. Light at a slant cuts a long slice through the air, and there's more gas on it.

The light makes two cuts, one on the way down and one on the way up. Add their lengths, count them in "straight up" units, and that's the air mass.

:::{prf:algorithm} Put the path into the law
:label: ftm-light-path-alg

**Input:** the angles of the Sun and the satellite, the height of the ground, and a plume.

1. Get the air mass from the two angles ([Step 1](#ftm-light-path-step-1)).
2. Follow it through the year before you compare two visits ([Step 2](#ftm-light-path-step-2)).
3. Add the methane that is there anyway, for the height of the ground ([Step 3](#ftm-light-path-step-3)).
4. Check if the plume is low enough to be crossed twice in the same pixel ([Step 4](#ftm-light-path-step-4)).

**Output:** the slant column $A (X_0 + \Delta X)$ that goes into the exponential.
:::

(ftm-light-path-steps)=
## The angles

(ftm-light-path-step-1)=
### Step 1: The air mass

Take the air as a flat slab. A ray at an angle $\theta$ from straight up cuts a path through it that is $1 / \cos \theta$ times as long as the slab is thick. That's all the geometry there is:

:::{prf:assumption} The air is a flat slab
:label: ftm-light-path-a1
:enumerator: A1

$$
\begin{aligned}
A &= \frac{1}{\cos \theta_s} + \frac{1}{\cos \theta_v}
\end{aligned}
$$

with $\theta_s$ the angle of the Sun and $\theta_v$ the angle of the satellite, both from straight up.
:::

The optical depth of the round trip is then $\tau = A \, k \, X$. The column $X$ is still the gas straight above the ground. What the light meets, $A X$, is called the **slant column**.

$A$ can't be less than 2, since the light always goes down and up. And it doesn't matter which of the two angles is large.

**Is the Earth flat?** For this it is, until the Sun gets really low. We compare with a round Earth and the layers of a standard atmosphere, with the satellite straight above:

| Sun, from straight up | $A$, flat | $A$, round, all the air | $A$, round, near the ground |
|--:|--:|--:|--:|
| 30° | 2.15 | 2.15 | 2.15 |
| 60° | 3.00 | 2.99 | 3.00 |
| 75° | 4.86 | 4.80 | 4.86 |
| 80° | 6.76 | 6.56 | 6.74 |
| 85° | 12.5 | 11.2 | 12.4 |

At 75° the flat slab is off by 1 %. For a plume it's better still, because the gas is near the ground, and down there the ground looks flat. So the air mass isn't what limits you with a low Sun. The lack of light is.

(ftm-light-path-step-2)=
### Step 2: The same place through the year

The angle of the Sun follows from the place, the day and the hour, and `radiomax` computes it.

::::{figure}
:label: fig-ftm-light-path-year

:::{anywidget} figures/light_path.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "The air mass at half past ten through the year for five places. At Hassi Messaoud it falls from 2.9 in January to 2.1 in June and rises again. The equator stays near 2.1 all year. London goes from 5.6 in winter to 2.2 in summer. Yamal has no curve in winter, when the Sun is too low or below the horizon"
}
:::

Choose a place, tilt the satellite, and point at a day.
::::

At Hassi Messaoud $A$ goes from 2.08 in early June to 2.95 in late December. So December has 42 % more path. Does the plume get 42 % darker?

No, only 22 %. A plume of 1,000 ppm·m takes 1.25 % of the light in June and 1.53 % in December. The longer path goes through *all* the methane, not only through the plume, and the air's own share blackens the lines a bit more. The next step shows how much.

So back to the question at the top. If your plume is 22 % darker in December and the wind is the same, the leak hasn't changed at all. And if you had divided by $A$ to correct for the Sun, you'd say that the leak got smaller.

(ftm-light-path-there)=
## The gas that is there anyway

(ftm-light-path-step-3)=
### Step 3: The background goes into the exponential

We measure a pixel in the plume against one next to it. Both have today's methane $X_0$ above them. It's tempting to say that it cancels. For one colour it does:

$$
\begin{aligned}
\frac{e^{-A k (X_0 + \Delta X)}}{e^{-A k X_0}} &= e^{-A k \Delta X}
\end{aligned}
$$ (ftm-light-path-eq-cancel)

But for a band it doesn't, because the mean is taken before the ratio:

$$
\begin{aligned}
r &= \frac{\langle e^{-A k (X_0 + \Delta X)} \rangle}{\langle e^{-A k X_0} \rangle} \neq \langle e^{-A k \Delta X} \rangle
\end{aligned}
$$ (ftm-light-path-eq-band)

::::{figure}
:label: fig-ftm-light-path-there

:::{anywidget} figures/light_path.mjs
:css: figures/start.css

{
  "figure": "there",
  "alt": "How much a plume of 1,000 ppm metres darkens the band, against the angle of the Sun. In the air that is there it rises slowly from 1.2 percent to 1.7 at 70 degrees. In air without methane it would rise from 1.8 to 3.5 percent. With less methane in the air the lower curve moves up to the other one"
}
:::

Take the methane out of the air with the slider, and see the two curves meet.
::::

| Sun, from straight up | $A$ | In the air that is there | In empty air | Too much by |
|--:|--:|--:|--:|--:|
| 0° | 2.00 | 1.22 % | 1.82 % | 1.5 × |
| 30° | 2.15 | 1.28 % | 1.96 % | 1.5 × |
| 45° | 2.41 | 1.37 % | 2.19 % | 1.6 × |
| 60° | 3.00 | 1.54 % | 2.70 % | 1.8 × |
| 70° | 3.92 | 1.75 % | 3.50 % | 2.0 × |

In empty air the signal nearly follows $A$. In real air it doesn't. The strong lines are already dark, and a low Sun makes them darker.

**High ground has less of it.** The column above a plateau is shorter, so there's less methane in the way. With the Sun at 35° the same 1,000 ppm·m gives:

| Ground, m | Share of the air above it | The plume takes |
|--:|--:|--:|
| 0 | 100 % | 1.30 % |
| 1,000 | 89 % | 1.36 % |
| 2,000 | 78 % | 1.41 % |
| 4,000 | 61 % | 1.52 % |

That's a small effect, 4 % at 1,000 m, but it's the same for each pixel on the plateau, so it doesn't average out. We only changed the amount of air here. The lines are also a bit narrower up there, and that's for [chapter 9](#ftm-ch9).

(ftm-light-path-twice)=
## Two crossings, two places

(ftm-light-path-step-4)=
### Step 4: Where does the light meet the plume?

$A \, \Delta X$ says that the light meets the plume on the way down *and* on the way up. Look at the drawing, though. The ray that comes down through the plume doesn't hit the ground below it. It lands further on, away from the Sun:

::::{figure}
:label: fig-ftm-light-path-twice

:::{anywidget} figures/light_path.mjs
:css: figures/start.css

{
  "figure": "twice",
  "alt": "A plume above the ground, seen from the side. The light from the Sun crosses it at a slant and lands to the left. The light that goes straight up to the satellite crosses it above another place. With the Sun at 45 degrees and the plume 100 metres up, the two places are 100 metres apart, or 3.3 pixels of 30 metres"
}
:::

Lift the plume, and lower the Sun.
::::

For a satellite straight above, the two places are this far apart, with $z$ the height of the gas:

$$
\begin{aligned}
d &= z \tan \theta_s
\end{aligned}
$$ (ftm-light-path-eq-shift)

If $d$ is much smaller than a pixel, both crossings fall into one pixel and $A \, \Delta X$ is right. If it's larger, the plume throws two shadows, a real one below it and a second one at the side. You've seen this with a bird over a sunny field: there's the bird, and there's its shadow.

What does the satellite read then? We take a leak of 1,000 kg an hour with the Sun *across* the wind, which is the worst case, and read each pixel with the exact law from [8.2](#ftm-where-it-bends-step-4):

::::{figure}
:label: fig-ftm-light-path-shadows

:::{anywidget} figures/light_path.mjs
:css: figures/start.css

{
  "figure": "shadows",
  "alt": "Plumes from above, with the wind blowing up the picture. Released at 200 metres with the Sun at 60 degrees there are two plumes next to each other, and the one at the left, the shadow, is stronger. The richest pixel reads 39 percent of the truth, and the whole plume 100 percent. Released at 5 metres there is one plume, a bit wider and paler to one side"
}
:::

Compare the truth with the three Suns, for a leak near the ground and one high up. The Sun is on the right.
::::

| Released at | Sun | The whole plume reads | The richest pixel reads | Pixels above 500 ppm·m (truth: 115) |
|--:|--:|--:|--:|--:|
| 5 m | 0° | 100 % | 100 % | 115 |
| 5 m | 30° | 100 % | 96 % | 106 |
| 5 m | 60° | 100 % | 76 % | 90 |
| 200 m | 30° | 100 % | 49 % | 91 |
| 200 m | 60° | 100 % | 39 % | 30 |

This is good news and bad news.

- **The sum survives.** What's missing in one shadow is in the other. So a method that adds up the whole plume gets the right mass, as long as the mask covers *both* shadows.
- **The shape doesn't.** The peak is lower, the plume is wider, and fewer pixels pass a threshold. So the leak is harder to find, and a mask around one of the shadows loses the rest.

At 60° the left shadow is the stronger one. The Sun's ray crosses the plume at a slant, so it meets twice the gas.

Even a leak near the ground isn't safe, because its plume grows upwards as it goes. A kilometre downwind the gas is some 50 m up, and with a low Sun that's a few pixels.

(ftm-light-path-code)=
## The code

`ViewingGeometry` holds the angles, and `solar_zenith` from `radiomax` says where the Sun is. The block runs on the made-up spectrum of `radtrax`, so the darkness differs from the page. The angles don't.

:::{dropdown} From a date to a slant column
```python
import numpy as np
from radiomax.geometry import solar_zenith, utc_day_seconds
from radtrax.atmosphere import ViewingGeometry
from radtrax.instrument.srf import SpectralResponseFunction
from radtrax.slab import build_nb_lut, lookup_nb
from radtrax.spectroscopy.synthetic import synthetic_table

lat, lon = 31.7, 6.1                              # Hassi Messaoud
passes = np.array(["2025-06-09T10:06", "2025-12-27T10:06"], dtype="datetime64[m]")  # UTC, 10:30 by the Sun
day, seconds = utc_day_seconds(passes)
suns = np.asarray(solar_zenith(lon, lat, day, seconds))   # degrees from straight up

table = synthetic_table()                         # σ(ν; T, p), cm² a molecule
today = 1.9e-6 * 101325 / 9.80665 / 28.9647e-3    # mol m⁻² of methane in the air
ppm_m = 1e-6 * 101325 / (8.314462618 * 288.0)     # mol m⁻² in 1 ppm·m
wavelength = np.linspace(2295.0, 2355.0, 12001)   # nm
band = SpectralResponseFunction(wavelength, np.array([2317.0]), np.array([8.5]), ("band",))


def darkness(A, plume, there):
    """The share of the light that a plume in ppm·m takes, over `there` mol m⁻² of methane."""
    lut = build_nb_lut(table, band, T_K=288.0, p_atm=1.0, amf=A,
                       background_column=there, max_delta_column=1.0, n_grid=201)
    return 1 - lookup_nb(np.array([[plume * ppm_m]]), lut)[0, 0, 0]


for when, sun in zip(passes, suns):
    A = float(ViewingGeometry.from_angles(float(sun), 0.0).air_mass())
    real, empty = darkness(A, 1000.0, today), darkness(A, 1000.0, 0.0)
    print(f"{when}: Sun {sun:.0f}° from straight up, A = {A:.2f},",
          f"1,000 ppm·m takes {100 * real:.2f} %, in empty air {100 * empty:.2f} %")

for height in (10.0, 50.0, 200.0):
    print(f"gas {height:.0f} m up, Sun at 60°: the shadows are",
          f"{height * np.tan(np.deg2rad(60)) / 30:.1f} pixels of 30 m apart")
```
:::

(ftm-light-path-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#ftm-light-path-a1), a flat slab | the Sun is more than 80° from straight up | $A$ is too large | a round Earth, layer by layer |
| the ground is flat | mountains | the way down and the way up end at different heights | the height and slope of each pixel |
| the plume is crossed in one pixel | $z \tan \theta_s$ is more than a pixel | two shadows, or a wide and pale plume | a mask that covers both, or a model with the two paths |
| light comes only from the Sun's direction | haze and dust, common in a desert | the shadow is weaker than $A$ says | scattering, [chapter 9](#ftm-ch9) |
| the background is even | a gas field with many leaks | the pixel next to the plume isn't clean | a background from further away, [chapter 13](#ftm-ch13) |

(ftm-light-path-which)=
## Which one to use

| You want to | Do |
|---|---|
| compare two visits | turn each into $\Delta X$ first, with its own $A$ and $X_0$. Never compare the darkness |
| read a plume at sea level | today's column, 11 g on each square metre |
| read a plume on a plateau | the same, times the pressure there over that at sea level |
| measure the mass | add up a wide mask, on the side away from the Sun too |
| find small leaks | a high Sun and a satellite from above, so that the two shadows fall together |

If you remember one thing: **the light meets everything twice, and the gas that was there before counts too.**

That's one slab. In [chapter 9](#ftm-ch9) we cut the air into layers, because the methane at 10 km doesn't absorb like the methane at your feet.

(ftm-light-path-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\theta_s$, $\theta_v$ | the angles of the Sun and the satellite, from straight up | $[0, \pi/2)$ | rad, quoted in degrees |
| $A$ | the air mass | $\mathbb{R}_{\geq 2}$ | — |
| $X_0$, $\Delta X$ | the methane that is there anyway, and the extra of the plume | $\mathbb{R}_{\geq 0}$ | kg m⁻² |
| $k(\nu)$ | how strongly a kilogram of methane absorbs a colour | $\mathbb{R}_{\geq 0}$ | m² kg⁻¹ |
| $r$ | the light of a pixel in the plume, over that of one next to it | $(0, 1]$ | — |
| $z$ | the height of the gas above the ground | $\mathbb{R}_{\geq 0}$ | m |
| $d$ | the distance between the two shadows | $\mathbb{R}_{\geq 0}$ | m |

:::

:::{dropdown} Words

- **Air mass**, or air-mass factor: how much longer the light's path through the air is than once straight up.
- **Zenith angle**: the angle from straight up. The Sun at 0° is right above you, and at 90° it's on the horizon.
- **Slant column**: the gas along the path of the light. The vertical column is the gas straight above the ground.
- **Background**: what the pixel would show without the leak.
- **Mask**: the pixels that you count as plume.
:::

How a column comes out of a measured spectrum is in the [derivation of the column retrieval](https://jejjohnson.github.io/geostack/column-retrieval/). The lines are from HITRAN [@hitran2020]. The fits and the drawing code are in GeoBench, in [`reports/ftm-beer-lambert/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-beer-lambert).
