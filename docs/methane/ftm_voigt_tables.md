---
title: "7.2 · The shape of a line, and a table of cross-sections"
subtitle: "Follow the methane · the light through the gas"
short_title: "7.2 Voigt and tables"
description: "Speed and collisions together give each line the Voigt shape. We add up 6,525 of them, find out how fine the grid of colours has to be, and store the sum in a table of 16 pressures and 8 temperatures that is 400 times faster and off by 0.025 %."
label: "ftm-voigt-tables"
date: "2026-12-31"
keywords: ["methane", "Voigt profile", "cross-section", "look-up table", "spectral sampling", "Doppler", "line wings", "HITRAN", "radtrax", "TableOpacity"]
abbreviations:
  HITRAN: a public database of the lines of gases
  AFGL: Air Force Geophysics Laboratory, which published the standard atmospheres we use
---

+++ {"part": "abstract"}

[7.1](#ftm-lines) gave us the place, the strength and the two widths of every line of methane. Here we make a spectrum of them. Each line gets the Voigt shape, which is what you get when fast molecules also bump into each other. Then we add up thousands of lines, and three practical questions come up. How fine must the grid of colours be? With one sample every 0.2 cm⁻¹, twice as fine as what TROPOMI can tell apart, the methane is off by 9 %. How far out do you follow a line? 25 cm⁻¹, by agreement. And how do you avoid doing this sum again for every pixel of every orbit? You do it once, for 16 pressures and 8 temperatures, and look it up. That's 400 times faster and off by 0.025 %.

+++

(ftm-voigt-tables-problem)=
## The problem

To know how much light a layer of air takes, we need the cross-section $k(\nu; T, p)$, the shadow of one molecule of methane at each colour. In [7.1](#ftm-lines) we saw that it's a sum of lines, and that every line changes with the temperature and the pressure.

The sum is easy to write and slow to do. Between 4300 and 4320 cm⁻¹, a stretch of 11 nm, 6,525 lines count. For 2,000 colours and 39 layers of air that makes half a billion shapes for one spectrum, and a satellite brings home millions of spectra a day.

You meet the same problem in ocean modelling with the equation of state. The density of seawater is a long polynomial in salinity, temperature and pressure. A model needs it at every grid cell and every time step, so many models don't evaluate the full thing. They use a fit or a table. We do the same with light.

### Running example: the column of air

- **The air.** The US standard atmosphere of AFGL [@afgl1986] in 39 layers up to 70 km, with 1.9 ppm of methane.
- **The lines.** Methane in HITRAN2024 [@hitran2024], as in [7.1](#ftm-lines).
- **The colours.** 4300 to 4320 cm⁻¹, or 2315 to 2326 nm. It's a crowded stretch, with the strongest line of TROPOMI's window in it.
- **The light.** The Sun stands 45° from straight up and the satellite looks straight down. So the light crosses 2.41 times the column.

With everything done as well as we can, on a grid of 0.001 cm⁻¹, the methane takes **23.9 %** of the light in this stretch. That's the truth of this page. To judge a shortcut we ask: *how much methane would change the light as much?* One percent more methane adds 0.16 points, so a shortcut that takes 0.16 points too much is like 1 % too much methane. A fit that uses the shortcut then errs the other way: its model absorbs too much, so it needs less methane to match the real light.

(ftm-voigt-tables-idea)=
## The idea

**ELI5: a choir.** Every singer hits a slightly different pitch, so even a perfect note from a choir is a bit wide. Now let each singer also run out of breath after a moment. A short note has no clear pitch, so each single voice is blurred too. What you hear is the blur of the voices *on top of* the spread of the singers.

The spread of the singers is the speed of the molecules, and it has a clean edge: hardly anyone is far off. The shortness of breath is the collisions, and it has long feet: a short note has a little bit of every pitch in it. Together they make a shape with a round head and long feet.

:::{prf:algorithm} A table of cross-sections
:label: ftm-voigt-tables-alg

**Input:** the lines of a gas, a grid of colours, some pressures and temperatures.

1. Give each line its Voigt shape ([Step 1](#ftm-voigt-tables-step-1)).
2. Add up the lines, each out to 25 cm⁻¹ ([Step 2](#ftm-voigt-tables-step-2)).
3. Do it on a grid that is fine enough ([Step 3](#ftm-voigt-tables-step-3)).
4. Store the sum at every pressure and temperature ([Step 4](#ftm-voigt-tables-step-4)).

**Output:** a table. To use it, look up each layer of air at its own pressure and temperature.
:::

(ftm-voigt-tables-steps)=
## Step by step

(ftm-voigt-tables-step-1)=
### Step 1: The Voigt shape

The speed of the molecules spreads the line into a bell with the standard deviation $\sigma_D$. Collisions give each molecule a Lorentz shape with the half width $\gamma$. A molecule with speed $u$ is a Lorentz shape that is moved a little, so we add up all the speeds, each weighed by how common it is:

$$
\begin{aligned}
V(\nu) &= \int G(u) \; L(\nu - u) \, \mathrm{d}u \\
G(u) &= \frac{1}{\sigma_D \sqrt{2 \pi}} \, e^{-u^2 / 2 \sigma_D^2} \\
L(\nu) &= \frac{1}{\pi} \, \frac{\gamma}{\nu^2 + \gamma^2}
\end{aligned}
$$ (ftm-voigt-tables-eq-voigt)

Here $\nu$ is the distance from the middle of the line, and $u$ is the Doppler shift of one molecule, also in cm⁻¹. It's a convolution, a blur of a blur. $G$ and $L$ both have area one, so $V$ has too.

The integral has no simple formula, but it's a famous function. It's the real part of the Faddeeva function $w$, which SciPy and JAX have as `wofz`:

$$
\begin{aligned}
V(\nu) &= \frac{1}{\sigma_D \sqrt{2 \pi}} \; \text{Re} \; w(z) \\
z &= \frac{\nu + i \gamma}{\sigma_D \sqrt{2}}
\end{aligned}
$$ (ftm-voigt-tables-eq-faddeeva)

**Check the limits.** Without collisions $z$ is real, and the real part of $w(z)$ is $e^{-z^2}$: the bell is back. Far from the middle $w(z) \approx i / (z \sqrt{\pi})$, and that gives $\gamma / (\pi \nu^2)$: the feet of the Lorentz shape.

::::{figure}
:label: fig-ftm-voigt-tables-shape

:::{anywidget} figures/voigt_tables.mjs
:css: figures/start.css

{
  "figure": "shape",
  "alt": "The Voigt shape at 0.19 atmospheres and 217 kelvin with the bell of the speed and the Lorentz shape of the collisions. The Voigt shape lies almost on the Lorentz shape, and its peak is 22 percent of the bell's. On a log scale the bell falls away within 0.03 per centimetre and the other two have long feet"
}
:::

Slide the pressure, and look at the feet on the log scale.
::::

At the ground the Voigt shape is a Lorentz shape for all practical purposes. Above 30 km it has the head of the bell. But the feet always belong to the collisions, even up there, because the bell drops so fast that nothing else is left.

How wide is the result? The widths don't simply add up. A good formula for half the width at half the height is

$$
\begin{aligned}
\gamma_V &\approx 0.5346 \, \gamma + \sqrt{0.2166 \, \gamma^2 + \gamma_D^2} \\
\gamma_D &= \sqrt{2 \ln 2} \; \sigma_D
\end{aligned}
$$ (ftm-voigt-tables-eq-width)

**Do we need both?** Take the whole column and leave one of them out:

::::{figure}
:label: fig-ftm-voigt-tables-without

:::{anywidget} figures/voigt_tables.mjs
:css: figures/start.css

{
  "figure": "without",
  "alt": "The light that is left between 4313 and 4318 per centimetre after the methane of the column. With collisions alone the curve is the same to the eye. With the speed alone the lines are thin black needles with bright gaps between them"
}
:::

Take one of the two away.
::::

| Shape | The methane takes | Like a change in methane of |
|:--|--:|--:|
| both | 23.9 % | |
| collisions alone | 23.8 % | −0.6 % |
| speed alone | 11.9 % | −60 % |

With the speed alone, each line is a thin black needle, and once it's black, more methane changes little. A fit with these needles would need more than *five times* the real methane to match the light. The light is lost on the flanks, and only collisions make flanks. For the methane of the whole column you could almost do without the speed. You keep it because 0.6 % is more than half of what a satellite is allowed to be wrong in total, and because the middle of each line depends on it.

(ftm-voigt-tables-step-2)=
### Step 2: Add up the lines

Now the cross-section is a sum over all lines $l$:

$$
\begin{aligned}
k(\nu; T, p) &= \sum_{|\nu - \nu_l| \leq 25} S_l \; V_l(\nu - \nu_l)
\end{aligned}
$$ (ftm-voigt-tables-eq-sum)

with the distances in cm⁻¹. Both $S_l$ and the widths in $V_l$ depend on $T$, and the widths on $p$ too. The feet of a Lorentz shape never end, so you have to stop somewhere. The custom is 25 cm⁻¹ on each side. How much does that matter?

| Lines end at | The methane takes | Like a change in methane of |
|--:|--:|--:|
| 2 cm⁻¹ | 23.70 % | −1.5 % |
| 5 cm⁻¹ | 23.87 % | −0.4 % |
| 10 cm⁻¹ | 23.92 % | −0.1 % |
| 25 cm⁻¹ | 23.95 % | |
| 100 cm⁻¹ | 23.96 % | +0.1 % |

2 cm⁻¹ is 30 half widths, and still it costs 1.5 % of the methane. One foot is nothing, but thousands of them overlap in the gaps between the lines, and the gaps are where most of the light comes through.

Why not go on to 100 cm⁻¹? Because that far out the Lorentz shape is no longer true. A collision isn't instantaneous, and real feet fall off in their own way. For water this matters so much that everybody agreed on 25 cm⁻¹ and put the rest into a separate term, the continuum. We meet it in [7.3](#ftm-line-by-line).

(ftm-voigt-tables-step-3)=
### Step 3: A grid that is fine enough

A computer has $k$ only at some colours. Each pixel of TROPOMI near 2.3 µm sees a stretch about 0.25 nm wide at half its height, which is 0.46 cm⁻¹. So it's tempting to use one sample every 0.2 cm⁻¹ and save time.

Try it. The upper picture shows the real spectrum in grey, and what the grid makes of it in orange.

::::{figure}
:label: fig-ftm-voigt-tables-steps

:::{anywidget} figures/voigt_tables.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "Above, the light that is left between 4314.6 and 4317, with samples every 0.2 per centimetre that miss most of the lines. Below, the typical error in the methane against the step: 19 percent at 1, 9 at 0.2, 1 at 0.1, and 0.02 at 0.01 per centimetre"
}
:::

Make the grid finer, and move its start.
::::

The answer depends on *where the grid starts*, and that's the sign that it's wrong. With one sample every 0.2 cm⁻¹ you find anything between 21.7 and 25.8 % of the light missing. Some grids hit the lines and some hit the gaps. It's aliasing, like a satellite that passes at the same hour every day and mistakes the tide for a slow current.

| Step | Typical error in the methane |
|--:|--:|
| 1 cm⁻¹ | 19 % |
| 0.2 | 9 % |
| 0.1 | 1.0 % |
| 0.05 | 0.5 % |
| 0.01 | 0.02 % |
| 0.002 | 0.004 % |

The error collapses once the step is smaller than the width of a line at the ground, which is 0.13 cm⁻¹ from one side to the other. That's the rule to remember: **the lines decide the grid, not the sensor.** The sensor's blur comes afterwards, when you average the light.

We use 0.01 cm⁻¹. The narrowest lines, high up, have a half width of 0.006 cm⁻¹, so this grid is too coarse for them one by one. Over 20 cm⁻¹ these misses cancel. Over the 0.46 cm⁻¹ of a single pixel they don't always: the worst pixel is off by 0.7 % of the light without gas, more than the noise that we assume in [7.3](#ftm-line-by-line). If you care about single pixels, take a finer grid.

(ftm-voigt-tables-step-4)=
### Step 4: Store the sum

The sum depends on three things: the colour, the temperature and the pressure. The gas in the atmosphere only visits a small part of that space, and in it $k$ changes smoothly. So we compute $k$ at a few pressures $p_i$ and temperatures $T_j$, and draw straight lines between them, in $\ln p$ and in $T$:

$$
\begin{aligned}
k(\nu; T, p) &\approx \sum_{i, j} a_i(\ln p) \; b_j(T) \; k(\nu; T_j, p_i)
\end{aligned}
$$ (ftm-voigt-tables-eq-table)

Only four of the weights $a_i b_j$ aren't zero, those of the four corners around $(\ln p, T)$. We use $\ln p$ because pressure falls by the same *factor* with each kilometre, so steps in $\ln p$ are steps in height.

`radtrax`'s grid has 16 pressures from 0.01 to 1.1 atm, 8 temperatures from 180 to 320 K, and 250,001 colours. That's one page of 16 by 8 numbers for each colour:

::::{figure}
:label: fig-ftm-voigt-tables-table

:::{anywidget} figures/voigt_tables.mjs
:css: figures/start.css

{
  "figure": "table",
  "alt": "Above, a stretch of the spectrum. Below, one page of the table: 16 pressures by 8 temperatures for the colour of the strongest line. The cross-section is largest at low pressure and falls by a factor of 12 towards the ground"
}
:::

Pick a colour, then point at the page.
::::

In the middle of the strong line the page is darkest at low pressure, where the line is tall. Slide to a gap between two lines and it turns around: there the pressure *fills* the gap. The temperature matters less than the pressure in both.

**How many knots do you need?** We compare every table with the full sum, and with something simpler that people try first: put all the methane at one pressure.

::::{figure}
:label: fig-ftm-voigt-tables-knots

:::{anywidget} figures/voigt_tables.mjs
:css: figures/start.css

{
  "figure": "knots",
  "alt": "How much methane each simple choice is worth, on a log scale. All the methane at the pressure of the ground is like 13 percent more, at 12 kilometres like 18 percent less. A table of 2 pressures is 4 percent off, 4 pressures by 8 temperatures 0.13 percent, 16 by 8 is 0.025 percent"
}
:::

Orange is one layer of air. Blue is a table for 39 layers.
::::

- **One layer isn't enough.** The same methane takes too much light at the pressure of the ground (like 13 % more methane) and too little at the pressure of 12 km, 0.18 atm (like 18 % less). At the mean pressure it's still 4 % off, and single colours are off by up to 20 % of the light.
- **Two temperatures aren't enough either.** 16 pressures with only the coldest and the warmest temperature give 0.9 %.
- **The full table is off by 0.025 %.** That's as small as the error of the grid of colours, and 40 times less than what a satellite needs.

All these tables see a bit too much absorption. At two colours out of three $k$ is curved like a hanging chain between two knots, and a straight line between two points of a chain lies above it. On the flanks of a line it's often the other way round, but the chains win on average.

And it's fast. The sum for our stretch and 39 layers took 4.3 s, with a shortcut that we describe [below](#ftm-voigt-tables-code), and the table takes 0.010 s. A plain sum of all shapes is slower still.

:::{note} What the table can't do
Outside its range a table has nothing to say, and `radtrax` uses the value at the edge. Our lowest pressure is 0.01 atm, about 31 km up, and 1.2 % of the air is above that. There the width comes from the speed anyway, so the edge is a good answer.
:::

(ftm-voigt-tables-use)=
## What the table is for

With one table for each gas, the whole short-wave infrared is a matter of seconds. This is what the gases of the standard atmosphere take from the light, down and up again:

::::{figure}
:label: fig-ftm-voigt-tables-whole

:::{anywidget} figures/voigt_tables.mjs
:css: figures/start.css

{
  "figure": "whole",
  "alt": "The light taken by methane, water, carbon dioxide, nitrous oxide and carbon monoxide between 1540 and 2500 nanometres. Water takes everything between 1800 and 1950. Methane has its places near 1660 and 2300 nanometres, where water leaves windows"
}
:::

Switch the gases on and off, and zoom into the two places where satellites look for methane.
::::

Between 1.8 and 1.95 µm water leaves almost nothing. Methane's two places are in the windows on both sides, and without that luck nobody would see it from space in this light. Even there, water has lines among those of methane. A retrieval has to fit both.

(ftm-voigt-tables-code)=
## The code

The block builds a small table from four strong lines and reads it back with `radtrax`. It needs no download:

:::{dropdown} From four lines to a table to a column of air
```python
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jax.scipy.special import wofz
from radtrax.atmosphere.afgl import afgl_us_standard
from radtrax.spectroscopy import TableOpacity

jax.config.update("jax_enable_x64", True)


def voigt(offset, sigma, gamma):
    """The shape of a line, with area one [cm]."""
    scale = sigma * jnp.sqrt(2.0)
    return jnp.real(wofz((offset + 1j * gamma) / scale)) / (scale * jnp.sqrt(jnp.pi))


# four strong lines of methane, from HITRAN
nu0 = jnp.array([4315.684704, 4333.669577, 4239.250718, 4254.480078])  # cm⁻¹
S = jnp.array([5.450e-21, 4.295e-21, 5.175e-21, 3.875e-21])  # cm per molecule, at 296 K
E_low = jnp.array([62.8782, 0.0, 62.8782, 219.9199])  # cm⁻¹
gamma_air = jnp.array([0.0670, 0.0622, 0.0588, 0.0582])  # cm⁻¹ atm⁻¹
n = jnp.array([0.81, 0.75, 0.74, 0.76])


def cross_section(nu, T, p, wing=25.0):
    """k(ν) [cm² per molecule], a sum over the lines."""
    heat = (296 / T) ** 1.5 * jnp.exp(-1.4387769 * E_low * (1 / T - 1 / 296))
    gamma = gamma_air * p * (296 / T) ** n
    sigma = nu0 / 299792458.0 * jnp.sqrt(8.314462618 * T / 16.0313e-3)
    offset = nu[:, None] - nu0                                           # (colour, line)
    shape = voigt(offset, sigma, gamma)
    return jnp.where(jnp.abs(offset) <= wing, S * heat * shape, 0.0).sum(-1)


# the table: every knot of (T, p)
nu = np.arange(4310.0, 4320.0, 0.01)
T, p = np.linspace(180, 320, 8), np.geomspace(0.01, 1.1, 16)             # K, atm
knots = jax.vmap(jax.vmap(lambda T, p: cross_section(nu, T, p), (None, 0)), (0, None))
table = xr.Dataset(
    {"absorption_cross_section": (("temperature", "pressure", "wavenumber"), np.asarray(knots(T, p)))},
    coords={"temperature": T, "pressure": p, "wavenumber": nu},
)

# read it back between the knots, as radtrax does: straight lines in ln(p) and in T
opacity = TableOpacity.from_datasets({"CH4": table})
at = opacity.tables["CH4"](jnp.array([0.45 * 101325.0]), jnp.array([230.0]))[0]
true = cross_section(nu, 230.0, 0.45)
print(f"at the peak: table {at.max():.3e}, sum {true.max():.3e} cm²")

# and for a whole column of air
air = afgl_us_standard(z_top_km=70.0, gases=["CH4"])
tau = opacity(air)                                                       # (layer, colour)
light = jnp.exp(-2.414 * tau.sum(0))                                     # down and up again
print(f"{tau.shape[0]} layers, {100 * (1 - light.mean()):.1f} % of the light is gone")
```
:::

It prints 6.10 × 10⁻²⁰ against 6.08 × 10⁻²⁰ cm² at the peak: the table is a little too high here. For the real thing,

```bash
python -m radtrax.spectroscopy.hitran CH4 --grid v0
```

downloads HITRAN's lines and builds the full table with HAPI [@hapi2016], and `load_table("CH4")` reads it. That takes hours for this grid. Our report has a faster sum, which keeps the feet of the lines on a coarse grid and only does their heads in full. It needs two minutes per gas, and over a test stretch the areas agree with HAPI's to 4 parts in 100,000 or better.

(ftm-voigt-tables-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the speed and the collisions have nothing to do with each other | the spectrum is very good | a small wave near the middle of each line | shapes that know the speed. HITRAN has the numbers for some bands |
| lines simply add up | they are crowded and the pressure is high | a crowd narrower than its sum | line mixing |
| feet like a Lorentz shape out to 25 cm⁻¹ | water, everywhere | light missing between the lines | the continuum, in [7.3](#ftm-line-by-line) |
| methane only bumps into dry air | a very wet layer, since water makes methane's lines wider | a small error over warm seas | a width for bumps with water |
| the lines are right | always, to some percent | the same share of error in the gas | [7.3](#ftm-line-by-line) |

If you remember one thing: **sample the lines, not the sensor, and then never do the sum twice.**

Next, in [7.3](#ftm-line-by-line), we do the sum once more on purpose, in JAX, and ask which of HITRAN's numbers our methane hangs on.

(ftm-voigt-tables-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\nu$ | a wavenumber; in a shape, the distance from the middle of the line | $\mathbb{R}$ | cm⁻¹ |
| $u$ | the Doppler shift of one molecule | $\mathbb{R}$ | cm⁻¹ |
| $G$, $L$, $V$ | the bell, the Lorentz shape and the Voigt shape, each with area one | $\mathbb{R}_{\geq 0}$ | cm |
| $\sigma_D$ | the standard deviation of the bell | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $\gamma$, $\gamma_D$, $\gamma_V$ | half widths at half the height: of $L$, $G$ and $V$ | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $w(z)$ | the Faddeeva function | $\mathbb{C}$ | — |
| $k(\nu; T, p)$ | the cross-section | $\mathbb{R}_{\geq 0}$ | cm² per molecule |
| $\nu_l$, $S_l$ | the place and the strength of line $l$ | $\mathbb{R}_{>0}$ | cm⁻¹, cm per molecule |
| $p_i$, $T_j$ | the knots of the table | $\mathbb{R}_{>0}^{16}$, $\mathbb{R}_{>0}^{8}$ | atm, K |
| $a_i$, $b_j$ | the weights between the knots | $[0, 1]$ | — |

:::

:::{dropdown} Words

- **Voigt shape**: a bell blurred by a Lorentz shape.
- **Feet**, or wings: the parts of a line far from its middle.
- **Line by line**: adding up all lines at each colour, with no shortcut.
- **Look-up table**: a sum that was done before, stored at some knots.
- **Knot**: a pressure and a temperature at which the table is exact.
- **Aliasing**: a coarse grid that takes a fast signal for a slow one.
:::

The fits, the fast sum and the drawing code are in GeoBench, in [`reports/ftm-spectroscopy/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-spectroscopy).
