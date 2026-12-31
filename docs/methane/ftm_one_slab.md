---
title: "8.1 · One slab of gas: how much light does methane take?"
subtitle: "Follow the methane · the light through the gas"
short_title: "8.1 One slab of gas"
description: "All the methane above a square metre of ground weighs 11 grams, and it takes 13 % of the light in a band near 2.3 µm. We get there from one sheet of gas, we see why twice the gas isn't twice the darkness, and we go back from the darkness to the gas."
label: "ftm-one-slab"
date: "2026-12-31"
keywords: ["methane", "Beer-Lambert", "optical depth", "transmittance", "HITRAN", "SWIR", "saturation", "band average", "radtrax"]
abbreviations:
  HITRAN: a public database of the lines of gases
  SWIR: short-wave infrared
  FWHM: full width at half maximum
---

+++ {"part": "abstract"}

A satellite can't see methane. It sees that some light is missing. This page is about the law that connects the two. We take all the methane above one square metre of ground (11 g), press it into one slab, and send light through it. For a single colour the law is one exponential. A band of a real sensor holds many colours, and then the darkness grows slower than any exponential says: 16 times today's methane takes 60 % of the light, and somebody who treats the band as one colour would read it as 6 times. With the right curve you get the gas back exactly.

+++

(ftm-one-slab-problem)=
## The problem

Methane has no colour that you can see. But near 2.3 µm, in the short-wave infrared, it swallows sunlight at thousands of narrow colours. A satellite that looks at the ground there finds less light than it should, and that shadow is all we ever get.

So everything in this series rests on one question: **how much gas is a given shadow?**

If you come from oceanography, you know this problem already. The light at depth $z$ in the sea is $e^{-K_d z}$ of what came in, and chlorophyll makes $K_d$ larger. You also know the catch. Red light is gone after a few metres and blue goes on, so the *sum* over all colours doesn't fall like one exponential. Methane does both of these things too.

### Running example: the column of air

We take the simplest scene there is, one column of air with one square metre of ground below it.

- **The gas.** 1.9 ppm of methane, all the way up. The whole column of air weighs 10,332 kg, and the methane in it weighs only **11 g**. We press it into one slab at 288 K and the pressure of the ground.
- **The colours.** The lines of methane come from HITRAN [@hitran2020], and we compute how strongly each colour is absorbed with `radtrax`.
- **The band.** One band at 2317 nm that is 8.5 nm wide, about as wide as a band of EMIT [@emit]. Methane is strong there.

::::{figure}
:label: fig-ftm-one-slab-colours

:::{anywidget} figures/one_slab.mjs
:css: figures/start.css

{
  "figure": "colours",
  "alt": "The light that is left between 4311 and 4321 inverse centimetres. Left of 4318 there are about twenty dark lines, the darkest at 4315.68 with 29 percent of the light left. Right of 4319 almost nothing is absorbed. With ten times the gas the left side is nearly black, and the right side is still bright"
}
:::

Move the slider to add gas, and point at a colour.
::::

This is only a small piece of the band, 10 cm⁻¹ wide. At the darkest line 29 % of the light is left, and a few steps to the right 99.7 % is. Same gas, same slab.

(ftm-one-slab-idea)=
## The idea

**ELI5: tinted glass.** Put a sheet of tinted glass in front of a lamp, and half of the light is gone. Put a second sheet behind it. It doesn't take the other half. It takes half of *what is left*. After ten sheets there's still a little light, and the tenth sheet had almost nothing to do.

Gas works like that. Each kilogram takes a **share** of the light that reaches it, and not a fixed amount.

:::{prf:algorithm} From gas to light, and back
:label: ftm-one-slab-alg

**Input:** a column of gas $X$, and how strongly each colour is absorbed, $k(\nu)$.

1. Cut the gas into thin sheets, and let each one take its share ([Step 1](#ftm-one-slab-step-1)).
2. Get the optical depth and the transmittance of each colour ([Step 2](#ftm-one-slab-step-2)).
3. Average the light, not the gas, over the colours of a band ([Step 3](#ftm-one-slab-step-3)).
4. Read the curve of the band backwards ([Step 4](#ftm-one-slab-step-4)).

**Output:** the light that a band keeps, and the gas for a darkness that was measured.
:::

(ftm-one-slab-steps)=
## One colour

(ftm-one-slab-step-1)=
### Step 1: One sheet, then many

Take one colour $\nu$, and a thin sheet with $\mathrm{d}X$ kilograms of methane on each square metre. It takes a small share of the light $I$ that reaches it:

$$
\begin{aligned}
\mathrm{d}I &= -k(\nu) \, I \, \mathrm{d}X
\end{aligned}
$$ (ftm-one-slab-eq-sheet)

Here $k(\nu)$ says how strongly a kilogram absorbs, in m² kg⁻¹. You can read it as an area: it's the shadow that one kilogram of methane throws at that colour. At the darkest line of the figure that's 113 m² for each kilogram.

Now stack $n$ sheets, and give each of them the same share of the gas. If the whole stack has an optical depth $\tau$, each sheet lets $1 - \tau/n$ through:

::::{figure}
:label: fig-ftm-one-slab-sheets

:::{anywidget} figures/one_slab.mjs
:css: figures/start.css

{
  "figure": "sheets",
  "alt": "Light against the depth in the gas. With two sheets the light falls in two steps to 25 percent. The smooth curve of infinitely thin sheets ends at 37 percent. With more sheets the stairs come closer to the curve"
}
:::

Cut the gas into more sheets.
::::

One thick sheet of $\tau = 1$ would take *all* the light. Two sheets leave 25 %, eight leave 34 %, and 100 leave 36.6 %. The stairs settle on a curve, and the curve is the exponential:

$$
\begin{aligned}
\left(1 - \frac{\tau}{n}\right)^n &\to e^{-\tau} \quad \text{as } n \to \infty
\end{aligned}
$$ (ftm-one-slab-eq-limit)

(ftm-one-slab-step-2)=
### Step 2: Optical depth and transmittance

So we get the law of Beer and Lambert, with two names that you'll meet on every page from here:

:::{important} The law, for one colour

$$
\begin{aligned}
\tau(\nu) &= k(\nu) \, X \\
\mathcal{T}(\nu) &= \frac{I(\nu)}{I_0(\nu)} = e^{-\tau(\nu)}
\end{aligned}
$$ (ftm-one-slab-eq-law)

$\tau$ is the **optical depth** and $\mathcal{T}$ the **transmittance**, the share of the light that gets through.
:::

The full story, with the light that the air itself adds, is in the [derivation of Beer–Lambert](https://jejjohnson.github.io/geostack/beer-lambert/).

**Check the units.** $k$ is in m² kg⁻¹ and $X$ in kg m⁻², so $\tau$ has no unit. Good, it's in an exponent.

**Check the number.** At the darkest line $\tau = 112.6 \times 0.01087 = 1.22$, and $e^{-1.22} = 0.29$. That's the 29 % from the figure.

Three rules of thumb come from this:

| $\tau$ | What's left | What it means |
|:--|:--|:--|
| 0.01 | 99 % | thin: the darkness *is* the optical depth, twice the gas is twice the darkness |
| 1 | 37 % | the most useful place to be: dark enough to see, light enough to change |
| 5 | 0.7 % | black: more gas changes almost nothing |

The last row is called **saturation**. A black line can't tell you if there's a lot of gas or a whole lot of gas.

(ftm-one-slab-band)=
## A band

(ftm-one-slab-step-3)=
### Step 3: Average the light, not the gas

A sensor doesn't see one colour. Our band collects some 8,600 of the steps in our table, and among them there are black lines, grey flanks and clear gaps. What it reports is the mean of the light:

$$
\begin{aligned}
\langle \mathcal{T} \rangle &= \frac{\int B(\nu) \, e^{-k(\nu) X} \, \mathrm{d}\nu}{\int B(\nu) \, \mathrm{d}\nu}
\end{aligned}
$$ (ftm-one-slab-eq-band)

where $B(\nu)$ says how much the band listens to each colour. It would be nice to use the mean of $k$ instead and write $e^{-\bar{k} X}$. That's wrong, and always in the same direction:

$$
\begin{aligned}
\langle e^{-k X} \rangle &\geq e^{-\langle k \rangle X}
\end{aligned}
$$ (ftm-one-slab-eq-jensen)

It's Jensen's inequality, because the exponential is curved upwards. The reason is easier than the name: once the lines are black, new gas has nothing to take there, and the light in the gaps keeps getting through.

::::{figure}
:label: fig-ftm-one-slab-growth

:::{anywidget} figures/one_slab.mjs
:css: figures/start.css

{
  "figure": "growth",
  "alt": "The light that is lost against the methane, both in powers of ten. Up to a tenth of today's methane the band, one colour and a straight line agree. At today's methane the band loses 12.5 percent. After that the band falls behind: at ten times today's it loses 52 percent, one colour with the same mean absorption 78"
}
:::

Point at an amount of methane.
::::

Follow the blue curve from the left:

- **Almost no gas.** At 1 % of today's methane the band loses 0.15 % of its light. Twice the gas is twice the darkness.
- **Today's air.** The band loses 12.5 %. Doubling it now gives 1.7 times the darkness, not 2. So the air that you're breathing is already on the bend.
- **A lot of gas.** At 10 times today's methane the band loses 52 %, and doubling it adds only a fifth.

That middle line matters for the rest of the part. A plume never comes alone. It comes on top of 11 g that have already taken the easy light. [8.3](#ftm-light-path) puts a number on it.

(ftm-one-slab-step-4)=
### Step 4: Back from the light to the gas

The band's curve only goes down, so you can read it backwards. Compute it once for many amounts of gas, keep it as a table, and look up the darkness that you measured.

::::{figure}
:label: fig-ftm-one-slab-back

:::{anywidget} figures/one_slab.mjs
:css: figures/start.css

{
  "figure": "back",
  "alt": "The methane against the light that the band lost. Read from the curve of the band, 60 percent of darkness is 16 times today's methane. Read as if the band had one colour it's 6 times. Below 10 percent the two are close"
}
:::

Choose how much light is missing.
::::

Here is what each way says when we know the truth:

| Methane, × today's | The band lost | Read from its curve | Read as one colour | An error of 0.5 % in the light moves it by |
|--:|--:|--:|--:|--:|
| 1 | 12.5 % | 1.0 | 0.90 | 4.8 % |
| 2 | 21.6 % | 2.0 | 1.6 | 3.2 % |
| 4 | 33.8 % | 4.0 | 2.8 | 2.6 % |
| 8 | 47.3 % | 8.0 | 4.3 | 2.6 % |
| 16 | 59.6 % | 16.0 | 6.1 | 3.1 % |
| 64 | 77.6 % | 64.0 | 10.0 | 4.4 % |

Look at the last column. It's best in the middle. With little gas there's little to see, and with a lot of gas the lines are black, so a small error in the light becomes a larger one in the gas. The table can undo the bend. It can't bring back the light.

(ftm-one-slab-code)=
## The code

`radtrax.slab.forward_nonlinear` is the law for one slab. It wants the gas as a share of the molecules along a path, so we first turn our 11 g into a path: 1.9 ppm over 8.4 km of air as dense as at the ground.

The block runs as it is, on `synthetic_table()`, a made-up spectrum that comes with `radtrax` and needs no download. So its numbers aren't the ones on this page. For methane's own lines, build a table with `radtrax.spectroscopy.hitran.build_table`, which asks HITRAN for them.

:::{dropdown} One slab, one band, and back
```python
import numpy as np
from radtrax.instrument.srf import SpectralResponseFunction
from radtrax.slab import forward_nonlinear, number_density_cm3
from radtrax.spectroscopy.synthetic import synthetic_table

table = synthetic_table()                       # σ(ν; T, p), cm² a molecule
nu = np.linspace(4240.0, 4360.0, 12001)          # cm⁻¹
T, p, vmr = 288.0, 1.0, 1.9e-6                  # K, atm, share of the molecules

air = 101325 / 9.80665 / 28.9647e-3             # mol m⁻² of air above the ground
X0 = vmr * air * 16.0425e-3                     # kg m⁻² of methane
path = air * 6.02214076e23 / 1e4 / number_density_cm3(p, T)  # cm
print(f"{1000 * X0:.1f} g of methane, as {path / 1e5:.1f} km of air")

# the light, colour by colour, for 0 to 40 times today's methane
times = np.linspace(0, 1, 161) ** 2 * 40
light = np.stack([
    forward_nonlinear(table, nu, T_K=T, p_atm=p, vmr=vmr * t, path_length_cm=path,
                      amf=1.0).transmittance
    for t in times
])                                              # (gas, colour)

# the mean over one band, 8.5 nm wide
wavelength = 1e7 / nu[::-1]                     # nm, rising
band = SpectralResponseFunction(wavelength, np.array([2317.0]), np.array([8.5]), ("band",))
share = band.matrix[0] / band.matrix[0].sum()
curve = light[:, ::-1] @ share                  # (gas,)

# and back: what darkness means how much gas?
for truth in (1, 4, 16):
    dark = 1 - np.interp(truth, times, curve)
    print(f"{truth:2d} × today's: the band loses {100 * dark:.1f} %,",
          f"read back {np.interp(dark, 1 - curve, times):.2f}")
```
:::

(ftm-one-slab-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| all the gas at the pressure of the ground | always: half of the air is above 5.5 km, where lines are narrow and tall | the slab takes too much light in a band | layers, in [chapter 9](#ftm-ch9) |
| light goes straight | haze, thin clouds, dust | light that never reached the ground fills the lines | scattering, also in chapter 9 |
| only methane absorbs | near 2.3 µm water vapour and nitrous oxide do too | a wet day looks like a leak | all the gases together |
| straight down, once | always: the Sun is at an angle, and the light goes up again | a shadow that is too weak | the light path, in [8.3](#ftm-light-path) |
| the lines are known | strengths are good to a few percent | the same share of error in the gas | [chapter 7](#ftm-ch7) |

If you remember one thing: **average the light and not the absorption, because black lines stop counting.**

Next, in [8.2](#ftm-where-it-bends), we ask when you can get away with a straight line.

(ftm-one-slab-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\nu$ | the colour of the light, as a wavenumber | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $k(\nu)$ | how strongly a kilogram of methane absorbs a colour | $\mathbb{R}_{\geq 0}$ | m² kg⁻¹ |
| $X$ | the methane above a square metre of ground | $\mathbb{R}_{\geq 0}$ | kg m⁻² |
| $I_0$, $I$ | the light before and after the gas | $\mathbb{R}_{\geq 0}$ | W m⁻² sr⁻¹ cm |
| $\tau(\nu)$ | the optical depth | $\mathbb{R}_{\geq 0}$ | — |
| $\mathcal{T}(\nu)$ | the transmittance, the share of the light that is left | $[0, 1]$ | — |
| $n$ | the number of sheets | $\mathbb{N}$ | — |
| $B(\nu)$ | how much a band listens to a colour | $\mathbb{R}_{\geq 0}$ | — |
| $\langle \cdot \rangle$ | the mean over the colours of a band | | |

:::

:::{dropdown} Words

- **Optical depth**: how much absorber the light meets, counted so that 1 leaves 37 %.
- **Transmittance**: the share of the light that gets through.
- **Saturation**: a line is black already, and more gas makes no difference.
- **Line**: a narrow range of colours that a molecule absorbs.
- **Band**: the range of colours that one channel of a sensor adds up.
- **HITRAN**: a public list of the lines of many gases.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-beer-lambert/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-beer-lambert). The formula and `radtrax` agree to the last digit there.
