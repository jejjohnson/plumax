---
title: "8.2 · Linear, Taylor or exact: where the line bends"
subtitle: "Follow the methane · the light through the gas"
short_title: "8.2 Where the line bends"
description: "Most fast methods pretend that a shadow is proportional to the gas. We test that on a leaking compressor station. A straight line misses 5 % of a pixel at 2,800 ppm·m and 40 % in the middle of a very large plume. A line that starts from empty air is worse: it's wrong by a third for every leak, small ones too."
label: "ftm-where-it-bends"
date: "2026-12-31"
keywords: ["methane", "Beer-Lambert", "Taylor expansion", "linearisation", "saturation", "matched filter", "look-up table", "compressor station", "Gaussian plume", "radtrax"]
abbreviations:
  HITRAN: a public database of the lines of gases
  LUT: look-up table
---

+++ {"part": "abstract"}

[8.1](#ftm-one-slab) gave us the exact law, and it's curved. Nearly every fast method for plumes bends it straight. When can you do that? We put a leaking compressor station under a band near 2.3 µm and read its plume with three shortcuts. A straight line from today's air misses 1.8 % of a pixel with 1,000 ppm·m, 16 % at 10,000 and 64 % at 100,000. Over a whole plume that's 0.7 % for a leak of 1,000 kg an hour, and 32 % for one of 100,000. A line from *empty* air is wrong by 36 % before the leak has even started. And the exact law costs no more than a table with 201 numbers.

+++

(ftm-where-it-bends-problem)=
## The problem

The matched filter, the fastest tool that we have for finding plumes, says that a pixel gets darker by the same amount for each kilogram of gas. So do most quick retrievals, and any inversion with a matrix in it.

[8.1](#ftm-one-slab-step-3) told us that this can't be true. The first kilogram takes the easy light, and the next one finds less of it. So a straight line reads a strong plume **too low**. For a faint leak nobody will notice. For a blowout it matters. The well that blew out in Kazakhstan in 2023 lost about 131,000 tonnes in some 200 days [@guanter2024blowout], which is about 27 tonnes *an hour* on average.

It's the same thing you do when you linearise an ocean model around a mean state. Nothing's wrong with that. But you should know how far you can walk from the mean before the tangent leaves the surface, and **which state you took the tangent at**.

So the question is: **for which plumes will a straight line do?**

### Running example: a compressor station

Take a station that leaks, a steady wind of 3 m/s, and pixels of 30 m. The Sun is 35° from straight up and the satellite is right above. We let the leak be small (100 kg an hour), large (1,000), very large (10,000) and enormous (100,000).

::::{figure}
:label: fig-ftm-where-it-bends-picture

:::{anywidget} figures/where_it_bends.mjs
:css: figures/start.css

{
  "figure": "picture",
  "alt": "A plume from above, in pixels of 30 metres, widening to the right. At 1,000 kilograms an hour the straight line misses 0.7 percent of the whole plume and 6 percent in the richest pixel. At 100,000 it misses 32 percent of the plume and 86 percent in the richest pixel, and the misses sit along the middle of the plume, near the source"
}
:::

Make the leak larger, and then look at the share that is missed. You can also point at a pixel.
::::

The line goes wrong where the gas is thick, so close to the source. Far downwind the same gas is spread out, and the line is fine again. Keep that in mind, we'll use it at the end.

(ftm-where-it-bends-idea)=
## The idea

**ELI5: the speed on the first kilometre.** You drive out of a city and count: one kilometre takes me two minutes. So 100 km takes 200 minutes? That's a bad guess, because you measured in the city. Measure on the road where you *are*, and you guess the next few kilometres well. For the next hundred you still need a map.

- Measured in the city: a line from **empty air**.
- Measured where you are: a line from **today's air**.
- The map: the **exact law**.

:::{prf:algorithm} Pick a shortcut, or none
:label: ftm-where-it-bends-alg

**Input:** a band, the air mass $A$, today's methane $X_0$, and the largest plume you expect.

1. Write the signal of a plume on top of today's air ([Step 1](#ftm-where-it-bends-step-1)).
2. Choose where the line starts ([Step 2](#ftm-where-it-bends-step-2)).
3. Work out the plume at which it misses 5 % ([Step 3](#ftm-where-it-bends-step-3)).
4. If your plumes are stronger, look the exact law up in a table ([Step 4](#ftm-where-it-bends-step-4)).

**Output:** the extra gas $\Delta X$ of each pixel, and how far off it is.
:::

(ftm-where-it-bends-steps)=
## Three ways to read a shadow

(ftm-where-it-bends-step-1)=
### Step 1: The plume, on top of the air

The light comes down and goes up, so it meets every kilogram $A$ times. Here $A = 2.22$ ([8.3](#ftm-light-path) says why). A pixel in the plume has $X_0 + \Delta X$ of methane above it, and the pixel next to it only $X_0$. We measure the ratio of the two:

$$
\begin{aligned}
r(\Delta X) &= \frac{\langle e^{-A k (X_0 + \Delta X)} \rangle}{\langle e^{-A k X_0} \rangle}
\end{aligned}
$$ (ftm-where-it-bends-eq-ratio)

The mean $\langle \cdot \rangle$ is over the colours of the band. Plumes are usually given in ppm·m, and near the ground 1 ppm·m is $6.8 \times 10^{-7}$ kg m⁻². So today's whole column of methane is some 16,000 ppm·m. That's good to remember when somebody shows you a plume of 1,000.

(ftm-where-it-bends-step-2)=
### Step 2: Where does the line start?

Take the slope of the curve at one point, and go on straight. If the point is today's air you get

:::{prf:assumption} The shadow is proportional to the extra gas
:label: ftm-where-it-bends-a1
:enumerator: A1

$$
\begin{aligned}
r(\Delta X) &\approx 1 - A \, \bar{k} \, \Delta X \\
\bar{k} &= \frac{\langle k \, e^{-A k X_0} \rangle}{\langle e^{-A k X_0} \rangle}
\end{aligned}
$$

so $\bar{k}$ is the mean of $k$, and each colour counts by the light that is still left in it.
:::

That's the first term of a **Taylor** series around today's air. If you start from empty air instead (a **Maclaurin** series), every colour counts the same and you get the plain mean $\langle k \rangle$. The two are not close:

| Start | Mean absorption, m² kg⁻¹ |
|:--|--:|
| empty air, $\langle k \rangle$ | 13.7 |
| today's air, $\bar{k}$ | 8.8 |

The strong lines are dark before the plume arrives, so they can't give much more. A line from empty air doesn't know this. It expects 1.6 times the shadow, finds less, and reads **every** plume 36 % too low, even the faintest.

::::{figure}
:label: fig-ftm-where-it-bends-lines

:::{anywidget} figures/where_it_bends.mjs
:css: figures/start.css

{
  "figure": "lines",
  "alt": "The light that is left against the methane above the ground, from none to three times today's. For one colour on a strong line the exact law has fallen to 7 percent at today's air. The line from today's air touches it there and is below zero at 1.5 times. The line from empty air is below zero before half of today's air. For the band the curve is much flatter, and the line from today's air stays close to it up to about 1.5 times"
}
:::

The dot is today's air. Switch between one colour and the band.
::::

Try the single colour. At 1.5 times today's methane 1.7 % of the light is left. The line from today says −2.4 %, and the line from empty air says −308 %. Negative light! A band is kinder, because its clear gaps keep the curve flat.

There's a third shortcut that costs nothing. Take the **logarithm** first:

$$
\begin{aligned}
-\log r(\Delta X) &\approx A \, \bar{k} \, \Delta X
\end{aligned}
$$ (ftm-where-it-bends-eq-log)

For a single colour this isn't an approximation at all, because the logarithm undoes the exponential. For a band it helps only a bit, because the mean sits inside the logarithm.

(ftm-where-it-bends-step-3)=
### Step 3: How far can you go?

So we read plumes of different strengths with each shortcut. We do it for our band, and for two narrow ones of 0.25 nm, about as narrow as a high-resolution spectrometer has them: one on a strong line and one in a gap.

::::{figure}
:label: fig-ftm-where-it-bends-errors

:::{anywidget} figures/where_it_bends.mjs
:css: figures/start.css

{
  "figure": "errors",
  "alt": "The share of a plume that is missed, against its strength from 100 to 300,000 ppm metres. In the wide band the line passes 5 percent at 2,800 ppm metres and reaches 64 percent at 100,000. The logarithm does a little better. The line from empty air misses 36 percent from the start. Narrow and on a strong line, the straight line passes 5 percent at 1,200, and the logarithm only at 12,000. Between the lines nothing bends until 190,000"
}
:::

Switch the band, and point at a plume.
::::

Here is the wide band in numbers, as the share that each way misses:

| Plume, ppm·m | The band loses | Line, today's air | Logarithm | Line, empty air |
|--:|--:|--:|--:|--:|
| 1,000 | 1.3 % | 1.8 % | 1.2 % | 37 % |
| 3,000 | 3.8 % | 5.3 % | 3.4 % | 39 % |
| 10,000 | 11 % | 16 % | 10 % | 46 % |
| 30,000 | 26 % | 35 % | 25 % | 59 % |
| 100,000 | 48 % | 64 % | 51 % | 77 % |

You don't need to run any of this for your own band. Look at the next term of the series, the first one that the line leaves out. It gives you the share that is missed:

:::{important} A rule for the size of the error

$$
\begin{aligned}
\text{share missed} &\approx \frac{A}{2} \, \frac{\overline{k^2}}{\bar{k}} \, \Delta X
\end{aligned}
$$ (ftm-where-it-bends-eq-rule)

where $\overline{k^2}$ is the mean of $k^2$, with the same weights as $\bar{k}$.
:::

It's small when *all* colours are weak, and large when a few are strong. Put 5 % on the left:

| Band | The rule says | Measured |
|:--|--:|--:|
| wide, 8.5 nm | 2,700 ppm·m | 2,840 |
| narrow, on a strong line | 1,130 ppm·m | 1,180 |
| narrow, between lines | 185,000 ppm·m | 192,000 |

So the choice of the band is a trade. On a strong line you see small plumes, and it bends early. In a gap nothing bends, but 1,000 ppm·m takes 0.05 % of the light and you'd never see it.

(ftm-where-it-bends-step-4)=
### Step 4: The exact law, from a table

Nothing forces you to use a line. The ratio {eq}`ftm-where-it-bends-eq-ratio` only depends on $\Delta X$ once the band, the angles and today's air are fixed. So compute it once for a range of $\Delta X$, store it, and interpolate. It only goes down, so you can read it backwards too.

How many entries do you need? This is the largest error in the ratio $r$, up to 2.4 million ppm·m, for a table with small steps at faint plumes and larger ones at strong plumes (entry $i$ of $n$ sits at $(i/n)^2$ of the largest plume, which is what `radtrax` does):

| Entries | Largest error in $r$ |
|--:|--:|
| 11 | 0.037 |
| 51 | 0.0018 |
| 201 | 0.0001 |
| 1,001 | 0.000005 |

A good band has an error of about 0.005 in the light. So 201 numbers are plenty, and reading them is hundreds of times faster than the average over 8,600 colours. Don't space them evenly, though. The curve bends most at the start, and with 201 *even* steps the largest error is 0.006, more than the band's own. At that price the exact law isn't slower than the line. It's just one more thing to keep, and one for each pair of angles.

(ftm-where-it-bends-plume)=
## What it does to a whole plume

A pixel is one thing. What you want in the end is the leak, and for that you add up all the gas in the plume. Go back to [the first figure](#fig-ftm-where-it-bends-picture) with these numbers next to it:

| Leak, kg/h | Richest pixel, ppm·m | Line misses there | Line misses in the whole plume | Line from empty air |
|--:|--:|--:|--:|--:|
| 100 | 354 | 0.7 % | 0.07 % | 36 % |
| 1,000 | 3,540 | 6.3 % | 0.7 % | 37 % |
| 10,000 | 35,400 | 40 % | 6.0 % | 40 % |
| 100,000 | 354,000 | 86 % | 32 % | 57 % |

Two things to take from this:

1. **For ordinary leaks the bend doesn't matter.** Most of the gas is far from the source and spread thin. At 1,000 kg an hour the line loses 0.7 % of it, and the wind alone makes an error of tens of percent ([chapter 21](#ftm-ch21)).
2. **Where you start matters for every leak.** Forget the air that was there, and a third of the gas is gone at any size. This error doesn't get smaller when the plume does, so no faint test plume will show it to you.

And with the exact law, is everything fine? Nearly. It misses 0.13 % at 10,000 kg an hour and 0.5 % at 100,000. The gas inside a pixel of 30 m isn't spread evenly, so the average bends once more. No table can fix that, only smaller pixels.

(ftm-where-it-bends-code)=
## The code

`build_nb_lut` makes the table for a band, with `background_column` for today's air. Leave that out and you're back in empty air. The block runs on the made-up spectrum of `radtrax`, so its numbers differ from those on this page.

:::{dropdown} Three shortcuts against the table
```python
import numpy as np
from radtrax.atmosphere import ViewingGeometry
from radtrax.instrument.srf import SpectralResponseFunction
from radtrax.slab import build_nb_lut, lookup_nb
from radtrax.spectroscopy.synthetic import synthetic_table

table = synthetic_table()                        # σ(ν; T, p), cm² a molecule
A = float(ViewingGeometry.from_angles(35.0, 0.0).air_mass())
today = 1.9e-6 * 101325 / 9.80665 / 28.9647e-3   # mol m⁻² of methane in the air
ppm_m = 1e-6 * 101325 / (8.314462618 * 288.0)    # mol m⁻² in 1 ppm·m

wavelength = np.linspace(2295.0, 2355.0, 12001)  # nm
band = SpectralResponseFunction(wavelength, np.array([2317.0]), np.array([8.5]), ("band",))
slab = dict(T_K=288.0, p_atm=1.0, amf=A, max_delta_column=20.0, n_grid=2001)
here = build_nb_lut(table, band, background_column=today, **slab)
empty = build_nb_lut(table, band, **slab)        # as if there were no methane at all

step = 1.0 * ppm_m                               # a plume so faint that the curve is straight
slope_here = (1 - lookup_nb(np.array([[step]]), here)[0, 0, 0]) / step
slope_empty = (1 - lookup_nb(np.array([[step]]), empty)[0, 0, 0]) / step
print(f"A = {A:.2f}; the line from empty air expects {slope_empty / slope_here:.2f} × the shadow")

plume = np.array([1e3, 3e3, 1e4, 3e4, 1e5])      # ppm·m
r = lookup_nb((plume * ppm_m)[None], here)[0, 0] # the light that is left
axis = np.linspace(0, 20.0, 20001)
curve = lookup_nb(axis[None], here)[0, 0]
read = {
    "line, today's air": (1 - r) / slope_here,
    "logarithm": -np.log(r) / slope_here,
    "line, empty air": (1 - r) / slope_empty,
    "exact": np.interp(-r, -curve, axis),
}
for way, gas in read.items():
    print(f"{way:18s}", np.round(100 * (gas / ppm_m / plume - 1), 1), "%")
```
:::

(ftm-where-it-bends-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#ftm-where-it-bends-a1), a straight line | the plume passes the limit of [the rule](#ftm-where-it-bends-eq-rule) | the core of a large plume reads too low, and its edges are fine | the logarithm, or the table |
| today's air is known | high ground, or a day with a lot of methane around | all plumes of the scene are off by the same share | take $X_0$ from the height of the ground ([8.3](#ftm-light-path-step-3)) |
| the gas is even inside a pixel | near the source, with a plume thinner than a pixel | a little too low, whatever you use | smaller pixels |
| the plume is as warm as the air | flares and hot vents | lines of another shape | a table for its temperature |

(ftm-where-it-bends-which)=
## Which one to use

| You have | Use |
|---|---|
| a search for plumes over a whole scene | the line from today's air, it's what a matched filter does |
| leaks up to a few tonnes an hour, and you want the rate | the line or the logarithm. The wind is your problem |
| a blowout, or pixels of a few metres | the table |
| a narrow band on a strong line | the logarithm at least |
| any of these | never the line from empty air |

If you remember one thing: **a straight line is fine for most leaks, if it starts from the air that is there.**

Next, [8.3](#ftm-light-path) looks at the two numbers that we took for granted here: $A$ and $X_0$.

(ftm-where-it-bends-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $X_0$ | the methane that is above the ground anyway | $\mathbb{R}_{>0}$ | kg m⁻² |
| $\Delta X$ | the extra methane of the plume | $\mathbb{R}_{\geq 0}$ | kg m⁻², or ppm·m |
| $A$ | the air mass, how often the light meets each kilogram | $\mathbb{R}_{\geq 2}$ | — |
| $k(\nu)$ | how strongly a kilogram of methane absorbs a colour | $\mathbb{R}_{\geq 0}$ | m² kg⁻¹ |
| $r$ | the light of a pixel in the plume, over that of one next to it | $(0, 1]$ | — |
| $\langle \cdot \rangle$ | the mean over the colours of a band | | |
| $\bar{k}$, $\overline{k^2}$ | the means of $k$ and $k^2$, weighted by the light that is left | $\mathbb{R}_{\geq 0}$ | m² kg⁻¹, m⁴ kg⁻² |

:::

:::{dropdown} Words

- **Taylor series**: a curve written as a line plus corrections, around a point that you choose.
- **Maclaurin series**: the same around zero, here empty air.
- **Saturation**: a line is black already, and more gas makes no difference.
- **Look-up table**: the exact answer for a list of plumes, and a straight line between neighbours.
- **ppm·m**: a layer of one metre with one part in a million of methane. 1,000 ppm·m near the ground is 0.68 g on each square metre.
- **Matched filter**: a fast way to find a known shape in a noisy picture. It comes in [chapter 13](#ftm-ch13).
:::

The plume is plumax's Gaussian plume for a slightly unstable day, as wide at the source as if it had travelled 100 m already. The lines are from HITRAN [@hitran2024]. The fits and the drawing code are in GeoBench, in [`reports/ftm-beer-lambert/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-beer-lambert).
