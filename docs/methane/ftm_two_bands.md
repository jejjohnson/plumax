---
title: "11.1 · One pass, two bands: MBSP, SBMP and MBMP"
subtitle: "Follow the methane · find the gas"
short_title: "11.1 One pass, two bands"
description: "Sentinel-2 was built to look at fields and forests, and it can see a large methane leak. We find a real leak in the Algerian desert in three ways, from two colours, from two days, and from both, and then hide leaks of a known size to see how much of each way to believe."
label: "ftm-two-bands"
date: "2026-12-31"
keywords: ["methane", "Sentinel-2", "band ratio", "MBSP", "SBMP", "MBMP", "multi-band multi-pass", "Hassi Messaoud", "plume detection", "radtrax"]
abbreviations:
  MBSP: multi-band single-pass, two bands on one day
  SBMP: single-band multi-pass, one band on two days
  MBMP: multi-band multi-pass, two bands on two days
---

+++ {"part": "abstract"}

Sentinel-2 has two bands in the shortwave infrared. Methane darkens one of them, at 2.2 µm, and hardly touches the other, at 1.6 µm. That's enough to see a big leak, if you find something to divide by that has the ground in it and not the gas. There are three choices: the other band, another day, or both. We try them on a leak in an oil field in Algeria that ran for ten months. Two bands on one day leave the empty desert with a scatter of 7,400 ppm·m, one band on two days leaves 6,500, and both together leave 2,500. Then we hide leaks of our own in pictures from before it began. For 10 t/h, the best way reads between 0.86 and 1.15 times the true mass in two of three tries. For 1 t/h it's 0.57 to 1.45.

+++

(ftm-two-bands-problem)=
## The problem

In part III we followed the light down through the air and up into a satellite. Now we turn around. We have the picture, and we want the gas.

The trouble is the size of the thing. Put 1,000 ppm·m of methane over a pixel of Sentinel-2. In the band at 2.2 µm it takes 0.35 % of the light. The bare desert varies by 3 or 4 % anyway over a few kilometres, because of dunes and tracks and gravel. The ground is ten times louder than the gas.

You know this from the sea. An altimeter measures a sea surface height that is mostly the shape of the Earth, tens of metres of it, and the eddy you want is 10 cm on top. Nobody models the seafloor to get the eddy. You subtract the mean of many passes, and the geoid goes away. So:

**What can we divide by that has the ground in it, but not the gas?**

### Running example: a leak that ran for ten months

- **The place.** A device beside an oil well in the Hassi Messaoud field in Algeria. @varon2021 showed that Sentinel-2 can see single leaks, and this is one of their two cases. They counted 101 plumes from 9 October 2019 to 9 August 2020.
- **The picture.** 20 November 2019, the day that they show in their paper. We take the open archive of what the satellite measured above the air.
- **The other day.** 4 October 2019, five days before the first plume.
- **The bands.** B11 at 1.6 µm and B12 at 2.2 µm, in pixels of 20 m. The light passes the air $A = 2.69$ times on that day, because the Sun is low.

::::{figure}
:label: fig-ftm-two-bands-pictures

:::{anywidget} figures/two_bands.mjs
:css: figures/start.css

{
  "figure": "pictures",
  "alt": "Four grey pictures of the same two kilometres of desert, in two bands on two days. They look almost the same, with bright patches, dark streaks and a straight line at the right. In the picture at 2.2 micrometres with the leak there is one extra dark streak that points up from the middle"
}
:::

Switch between the four pictures. The leak starts in the middle.
::::

Can you see it? There's a dark streak that starts in the middle and points up. It's there at 2.2 µm on 20 November, and not in the other three. That's the whole method. The rest of this page is about doing it with numbers.

(ftm-two-bands-idea)=
## The idea

**ELI5: a smudge on your glasses.** You see a grey spot on a wall. Is it on the wall, or on your glasses? Look through the other lens. If the spot is gone, it was on the first lens. Or look at a photo of the wall from last week. If the wall was clean then, something is new. One check can fool you: the lenses may have different tints, and somebody may have painted the wall. Do both, and few excuses are left.

The first lens is B12 and the second is B11. The photo is the reference day.

:::{prf:algorithm} From two bands to a map of the gas
:label: ftm-two-bands-alg

**Input:** the bands $R_{11}, R_{12}$ of the day, the bands $R_{11}', R_{12}'$ of a day without gas, and the air mass $A$.

1. Divide by something that has the same ground, and take the logarithm ([Step 1](#ftm-two-bands-step-1)).
2. Scale, so that the empty pixels lie around zero ([Step 2](#ftm-two-bands-step-2)).
3. Turn the signal into gas with a curve ([Step 3](#ftm-two-bands-step-3)).

**Output:** a map of $\Delta X$, the methane on top of the usual air.
:::

(ftm-two-bands-steps)=
## Three ways to divide

(ftm-two-bands-step-1)=
### Step 1: Divide the ground away

What does a pixel hold? From [9.2](#ftm-sun-to-sensor) we know that everything on the way multiplies. So in band $b$ we write

$$
\begin{aligned}
R_b &= \rho_b \, h_b \, e^{-A k_b \Delta X}
\end{aligned}
$$ (ftm-two-bands-eq-pixel)

where $\rho_b$ is the ground, $h_b$ is everything that the whole picture shares (the usual air, haze, the Sun), and the last factor is the leak. Methane has $k_{12} = 2.03$ m² kg⁻¹ in B12 and only $k_{11} = 0.31$ in B11. These are for Sentinel-2A, the satellite of both days. Its twin 2B listens to slightly different colours and needs numbers of its own.

A logarithm turns the product into a sum, and a division into a difference. Here are the three choices: two bands on one day, one band on two days, and two bands on two days.

:::{important} Three signals
$$
\begin{aligned}
s_{\text{MBSP}} &= -\ln \frac{c \, R_{12}}{R_{11}} \\
s_{\text{SBMP}} &= -\ln \frac{c \, R_{12}}{R_{12}'} \\
s_{\text{MBMP}} &= -\ln \frac{c \, R_{12} / R_{11}}{c' \, R_{12}' / R_{11}'}
\end{aligned}
$$ (ftm-two-bands-eq-signals)
:::

The names are from @varon2021, and they're easier than they look. **MB** is multi-band, **SB** is single-band, **SP** is single-pass and **MP** is multi-pass.

Put equation [](#ftm-two-bands-eq-pixel) in, and look at what's left of the ground:

| | What cancels | What stays and looks like gas |
|:--|:--|:--|
| MBSP | how bright the ground is | a ground with another *colour* than its neighbours |
| SBMP | everything about the ground that is the same on both days | ground that got *brighter or darker* since |
| MBMP | both | ground that changed its *colour* since |

The first two ask for different things. MBSP wants a desert of one colour. SBMP wants one that looks the same on both days. MBMP asks for less than either: whatever colour a pixel has, it should keep it.

(ftm-two-bands-step-2)=
### Step 2: The scale factor

The factor $c$ takes care of $h_b$. Between two days the whole picture may get 5 % brighter, since the Sun moved or the air got drier. That isn't gas. So we pick $c$ such that the two sides agree over the empty pixels. For MBSP it's the least-squares line through the origin, $R_{11} \approx c \, R_{12}$:

$$
\begin{aligned}
c &= \frac{\sum_i R_{12,i} \, R_{11,i}}{\sum_i R_{12,i}^2}
\end{aligned}
$$ (ftm-two-bands-eq-scale)

It has a price, and it's worth saying aloud. After this step *zero* means "like the usual pixel here". If the whole picture is full of gas, we won't notice.

And the sum should run over pixels without gas, which we don't know yet. So we do it twice: once with every pixel, then again without the ones that looked like gas. [11.2](#ftm-reference-day-frame) shows how much that matters.

(ftm-two-bands-step-3)=
### Step 3: From the signal to the gas

For a faint plume, equation [](#ftm-two-bands-eq-pixel) gives a straight line. For the two ways with two bands it's

:::{important} The gas of a faint plume
$$
\begin{aligned}
\Delta X &\approx \frac{s}{A \, (k_{12} - k_{11})}
\end{aligned}
$$ (ftm-two-bands-eq-faint)
:::

and for SBMP it's the same with $k_{12}$ alone. B11 sees a little of the gas too, so dividing by it throws away 15 % of the signal. That's cheap for what it buys.

**Check the units.** $k$ is in m² kg⁻¹ and $\Delta X$ in kg m⁻². The air mass and the signal have no unit. So it fits.

**Check the number.** 1,000 ppm·m near the ground is $6.46 \times 10^{-4}$ kg m⁻². Then $s = 2.69 \times 1.72 \times 6.46 \times 10^{-4} = 0.0030$. That's 0.3 % for two bands.

A strong plume bends the line, because the middles of the methane lines go black first ([8.2](#ftm-where-it-bends)). So in the maps we don't use equation [](#ftm-two-bands-eq-faint). We compute the curve with the model of [chapter 9](#ftm-sun-to-sensor), with 49 layers and five gases, and read it backwards.

::::{figure}
:label: fig-ftm-two-bands-curve

:::{anywidget} figures/two_bands.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "The signal against the gas in a pixel up to 100,000 parts per million metre. Two curves rise and bend, the one of 2.2 micrometres alone to 23 percent and the one of both bands to 19 percent. Dashed straight lines start with them and end far above"
}
:::

Move the signal and read off the gas. The dashed lines are the faint-plume rule.
::::

At a signal of 8.6 %, the straight line says 29,000 ppm·m and the curve says 35,000.

(ftm-two-bands-leak)=
## The leak, three times

::::{figure}
:label: fig-ftm-two-bands-three

:::{anywidget} figures/two_bands.mjs
:css: figures/start.css

{
  "figure": "three",
  "alt": "Three maps of the same two kilometres. With two bands on one day the plume points up from the middle among many orange and blue patches of the ground. With one band on two days the patches change and stay strong. With both the ground is pale and the plume stands out, narrow and dark at the source and wide at the top"
}
:::

Pick a way. Point at a pixel to read it with all three.
::::

The plume is in all three. What changes is the desert around it:

| | Scatter of the empty desert | … as a share of the air's own methane | @varon2021 found |
|:--|--:|--:|--:|
| MBSP, two bands | 7,400 ppm·m | 46 % | 48 % |
| SBMP, two days | 6,500 ppm·m | 40 % | 49 % |
| **MBMP, both** | **2,500 ppm·m** | **16 %** | 21 % |

Our numbers are close to the published ones, and a bit lower. We cut a frame of our own and use another model of the air, so they shouldn't be the same.

The richest pixel of the plume reads 34,900 ppm·m with MBMP. That's twice all the methane that's normally above it, and 14 times the scatter. MBSP reads 49,200 in its richest pixel. That's no better view of the plume, only a pixel with gas *and* a ground of the wrong colour.

(ftm-two-bands-smear)=
**What about the fainter arm to the left?** Look at the MBMP map again. Beside the plume there's a second, paler smear. It would be easy to draw it as gas. But gas moves with the wind, so it should be gone on other days. We measured that patch on the 28 clear days between 7 October and the end of the year, always against the same early pictures. It reads more than 1,000 ppm·m on 27 of them, whatever the wind did. So it's most likely the ground, which changed there early in the leak and stayed changed. MBMP can't tell, and [11.2](#ftm-reference-day) is about exactly this.

::::{figure}
:label: fig-ftm-two-bands-season

:::{anywidget} figures/two_bands.mjs
:css: figures/start.css

{
  "figure": "season",
  "alt": "A map of 1.1 kilometres around the source for each second clear day from October 2019 to August 2020. On most days an orange plume leaves the middle, and it points in another direction each time. On some days in August the middle is blue"
}
:::

Press *Play* to go through eleven months. The plume turns with the wind, the ground doesn't.
::::

In the middle of August 2020 the source turns blue, less gas than none. That's a flame. @varon2021 report that a flare was lit there and the plume was gone. A flame glows at 2.2 µm, so the pixel gets brighter in place of darker.

(ftm-two-bands-planted)=
## How much to believe?

Nobody stood beside that leak with a scale. So we can't check the 34,900. But we can do what you'd do with an ocean model: a twin experiment. Take pictures from before the leak, hide a leak in them that *we* made, and see what comes back.

:::{prf:algorithm} Leaks of a known size
:label: ftm-two-bands-planted-alg

**Input:** ten clear days before the first plume.

1. Draw two of the days, a place and a wind direction. Do that 60 times.
2. Let a Gaussian plume darken both bands of the first day, in a wind of 3 m s⁻¹.
3. Find the gas in all three ways, with the second day as the reference.
4. Add up the gas where the true plume has more than 1,000 ppm·m, and divide by the truth.
:::

::::{figure}
:label: fig-ftm-two-bands-planted

:::{anywidget} figures/two_bands.mjs
:css: figures/start.css

{
  "figure": "planted",
  "alt": "The mass that is read over the true mass, for leaks from 1 to 50 tonnes an hour, with a bar for two of three tries. For one tonne the bar of MBSP runs from minus 0.7 to 3.6, that of SBMP from 0.2 to 1.9 and that of MBMP from 0.6 to 1.5. From two tonnes on, all bars shrink towards one, MBMP first"
}
:::

Point at a size of leak. The bars hold two of three tries. The buttons switch between the curve and the straight line.
::::

| Size of the leak | MBSP | SBMP | MBMP |
|--:|:-:|:-:|:-:|
| 1 t/h | −0.69 to 3.58 | 0.23 to 1.87 | 0.57 to 1.45 |
| 5 t/h | −0.49 to 2.77 | 0.61 to 1.45 | 0.77 to 1.25 |
| 10 t/h | 0.11 to 2.12 | 0.72 to 1.26 | 0.86 to 1.15 |
| 50 t/h | 0.74 to 1.32 | 0.91 to 1.05 | 0.94 to 1.03 |

*The mass that comes back over the true mass, in the middle two thirds of 60 tries.*

Three things to take from it:

- **With MBSP you can get a negative leak.** For 1 to 5 t/h the colours of the desert win. It's a way to find very large plumes, not to weigh small ones.
- **The straight line loses gas in big leaks.** For 50 t/h it reads 0.83 of the mass in the usual try. The curve reads 0.98.
- **This is the easy version.** We told the method where to look, and we hid the leak with the same curve that finds it. So the test says how much the *desert* gets in the way. An error in the spectroscopy or in the air would come on top, and so would the wind when you turn mass into a rate ([chapter 17](#ftm-ch17)).

(ftm-two-bands-code)=
## The code

`mbsp_signal`, `sbmp_signal` and `mbmp_signal` in `radtrax` are the three equations. Each fits its own scale factors, over the pixels in `mask`.

The block runs as it is. Its desert is made up, 100 by 100 pixels with a ground that has a brightness and a colour of its own in each one. So its numbers aren't those of this page, but the order of the three is.

:::{dropdown} Three ways to find one plume
```python
import numpy as np
from radtrax.retrieval.mbmp import (
    background_mask, mbmp_signal, mbsp_signal, sbmp_signal,
)

rng = np.random.default_rng(0)
n = 100
noise = lambda size: 1 + size * rng.standard_normal((n, n))

A, k11, k12 = 2.69, 0.31, 2.03                 # air mass; m² kg⁻¹
unit = 6.46e-4                                 # kg m⁻² in 1,000 ppm·m

# 1. a plume that blows to the right, in units of 1,000 ppm·m                          (n, n)
y, x = np.mgrid[0:n, 0:n] - np.array([50, 30])[:, None, None]
width = 1 + 0.12 * np.clip(x, 0, None)
plume = np.where(x >= 0, 30 / width * np.exp(-0.5 * (y / width) ** 2), 0.0)

# 2. the ground: a brightness, a colour, and what changed between the days             (n, n)
bright, colour = 0.55 * noise(0.03), noise(0.02)
B11_ref, B12_ref = bright, bright * colour
later = noise(0.015)                           # brighter or darker, the same in both bands
B11 = 1.04 * bright * later * np.exp(-A * k11 * plume * unit)
B12 = 1.06 * bright * later * colour * noise(0.006) * np.exp(-A * k12 * plume * unit)

# 3. a first look with every pixel, then scale factors without the gas
first = np.asarray(mbmp_signal(B11, B12, B11_ref, B12_ref)) / (A * (k12 - k11) * unit)
empty = background_mask(first, threshold=8.0)  # True where there is no gas            (n, n)

two = A * (k12 - k11) * unit                   # signal of 1,000 ppm·m, for two bands
one = A * k12 * unit                           # and for one
found = {
    "MBSP": np.asarray(mbsp_signal(B11, B12, mask=empty)) / two,
    "SBMP": np.asarray(sbmp_signal(B12, B12_ref, mask=empty)) / one,
    "MBMP": np.asarray(mbmp_signal(B11, B12, B11_ref, B12_ref, mask=empty)) / two,
}
inside = plume > 1
for way, gas in found.items():
    print(f"{way}: the empty ground scatters by {1000 * gas[empty].std():6,.0f} ppm·m, "
          f"mass over truth {gas[inside].sum() / plume[inside].sum():.2f}")
```
:::

The block uses the straight line both ways. For real pictures you read the curve, with `BandTable` from `radtrax.retrieval.band_table`: `table.invert(signal, A)`.

(ftm-two-bands-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the ground has the same colour on both days | rain, a harvest, new roads, spilled oil | a plume that doesn't move with the wind | another reference day, in [11.2](#ftm-reference-day) |
| the reference has no gas | a leak that runs for months | half a plume, or a blue one | an older day, or many days |
| most of the picture is empty | a small frame, a huge leak | all the gas a bit too small | scale factors from the empty pixels |
| only the gas can darken B12 | dark ground, shadows, smoke, liquid water | a plume with the shape of a road or a cloud | look at the other bands, in [chapter 14](#ftm-ch14) |
| the ground sends no light itself | flames | less gas than none | look for a hot pixel first |

If you remember one thing: **don't ask how dark the pixel is, ask what it's darker than.** The best thing to compare it with is itself, in another colour, on another day.

Next, in [11.2](#ftm-reference-day), we go where this gets hard: irrigated fields.

(ftm-two-bands-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $R_{11}$, $R_{12}$ | what the satellite reports in B11 and B12, as a reflectance | $\mathbb{R}_{>0}$ | — |
| $R_{11}'$, $R_{12}'$ | the same on the reference day | $\mathbb{R}_{>0}$ | — |
| $\rho_b$ | the share of the light that the ground sends back in band $b$ | $[0, 1]$ | — |
| $h_b$ | what the whole picture shares: the usual air, haze, the Sun | $\mathbb{R}_{>0}$ | — |
| $c$, $c'$ | the scale factors of the day and of the reference | $\mathbb{R}_{>0}$ | — |
| $s$ | the signal, how much darker than expected | $\mathbb{R}$ | — |
| $A$ | the air mass, the length of the way over straight down once | $\geq 2$ | — |
| $k_{11}$, $k_{12}$ | how strongly methane absorbs in the band, for a faint plume | $\mathbb{R}_{>0}$ | m² kg⁻¹ |
| $\Delta X$ | the methane on top of the usual air | $\mathbb{R}$ | kg m⁻² |

:::

:::{dropdown} Words

- **Band**: a range of colours that a sensor adds up into one number.
- **Pass**: one flight of the satellite over the place.
- **Reference day**: a day without the leak, to compare with.
- **Scatter**: here it's the standard deviation over the empty pixels, as in the paper we compare with.
- **ppm·m**: one part per million over a path of one metre. The air's own methane is about 16,000 of them.
- **Flare**: a flame that burns gas on purpose.
- **Twin experiment**: a test on data that you made yourself, so that you know the truth.
:::

The derivations are in GeoStack: [the three signals](https://jejjohnson.github.io/geostack/mbmp/) and [from light to a column](https://jejjohnson.github.io/geostack/column-retrieval/). The fits and the drawing code are in GeoBench, in [`reports/ftm-band-ratios/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-band-ratios). The pictures are modified Copernicus Sentinel data of 2019 and 2020.
