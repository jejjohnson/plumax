---
title: "7.1 · The lines of methane, from HITRAN"
subtitle: "Follow the methane · the light through the gas"
short_title: "7.1 Lines from HITRAN"
description: "HITRAN lists 125,509 narrow colours at which methane swallows light, between 1.54 and 2.5 µm. We read one record, and then we let heat and pressure change it: heat moves strength from line to line, and pressure makes a line low and wide without touching its area."
label: "ftm-lines"
date: "2026-12-31"
keywords: ["methane", "HITRAN", "line list", "line strength", "pressure broadening", "Doppler broadening", "lower state energy", "SWIR", "spectroscopy"]
abbreviations:
  HITRAN: a public database of the lines of gases
  AFGL: Air Force Geophysics Laboratory, which published the standard atmospheres we use
  SWIR: short-wave infrared
---

+++ {"part": "abstract"}

A satellite recognises methane by the colours that are missing from the sunlight. Which colours those are is written in a public list, HITRAN, with 125,509 lines of methane between 1.54 and 2.5 µm. This page is about that list. We read one record of it, number by number. Then we take the line from the ground up to 30 km and watch it change. Warm air moves strength from some lines to others. Thick air smears each line out. At 30 km our line is 19 times taller than near the ground, and a tenth as wide. Every number that a forward model says about methane starts here, and so does every error of a few percent.

+++

(ftm-lines-problem)=
## The problem

In [8.1](#ftm-one-slab) we put a slab of methane in front of a lamp and used a function $k(\nu)$ that says how strongly each colour is absorbed. We didn't ask where it comes from. It isn't one curve that somebody measured once. It changes with the temperature and the pressure of the air, so the same methane absorbs differently at the ground and at 12 km.

Nobody can measure that curve for every temperature and every pressure. So people measured something smaller, and it's enough: **a list of lines, and two or three rules for how a line changes.**

You know this trick from the ocean. A tide gauge gives you a long, complicated curve, and nobody stores the curve. You store the harmonic constants: M2, S2, K1 and so on, each with a frequency and an amplitude. From that short list you can write the tide at any hour. HITRAN is the table of harmonic constants of a gas. Its frequencies are fixed by the molecule, and the rules for heat and pressure play the part of the nodal corrections.

### Running example: the column of air

We stay with the column of air of this part of the series, from the ground to 70 km.

- **The air.** The US standard atmosphere of AFGL [@afgl1986], in 39 layers. It's 285 K and 0.94 atm in the lowest layer, and 217 K and 0.19 atm at 12 km.
- **The gas.** 1.9 ppm of methane, 4.1 × 10¹⁹ molecules above each square centimetre.
- **The lines.** All of HITRAN2024 [@hitran2024] between 4000 and 6500 cm⁻¹, which is 2.5 to 1.54 µm, downloaded on 31 December 2026. For this edition about 80,000 lines of methane were replaced and 44,000 added [@hitran2024methane].
- **The line we follow.** The strongest one in TROPOMI's window, at 4315.68 cm⁻¹, or 2317.13 nm.

:::{note} Wavenumbers
Spectroscopists count waves per centimetre, $\nu = 10^7 / \lambda$ with $\lambda$ in nm. A larger number means a shorter wave. Near 2.3 µm, one cm⁻¹ is about half a nanometre.
:::

::::{figure}
:label: fig-ftm-lines-gases

:::{anywidget} figures/lines.mjs
:css: figures/start.css

{
  "figure": "gases",
  "alt": "The strength of the lines of methane between 1540 and 2500 nanometres, on a log scale. Methane has one hump near 1665 nanometres and a hump about four times higher near 2300 to 2400. Water has its hump between them, near 1870 nanometres, and rises again beyond 2400"
}
:::

Choose another gas, and point at a colour. The grey stretches are where Sentinel-2's bands B11 and B12 and TROPOMI look.
::::

Methane has two places that a satellite can use, near 1.65 µm and near 2.3 µm. In TROPOMI's window at 2.3 µm the lines add up to 4.4 × 10⁻¹⁹ cm per molecule, eleven times as much as in Sentinel-2's B11, which stops just short of methane's peak at 1666 nm. That's one good reason to look there, and TROPOMI and Sentinel-2's B12 do.

The figure also shows who else is there. Molecule for molecule, methane is 600 times stronger than water in TROPOMI's window. But the column holds about 1,200 water molecules for each one of methane, so you can't ignore them.

(ftm-lines-idea)=
## The idea

**ELI5: a wine glass.** A wine glass rings at one note, and if you sing that note, it shakes. A methane molecule is a tiny glass with thousands of notes, and light at one of them disappears into it. Three things change what you hear:

- **How warm it is.** Some notes only work if the molecule was already turning fast. Warm air has more molecules like that.
- **How fast the molecules fly.** A molecule that flies towards the light meets a slightly different colour, like the siren of a passing ambulance. The note gets blurred a little.
- **How often they bump.** Near the ground a molecule is hit so often that it never rings for long. A short ring has no clear pitch, so the note is blurred a lot.

None of these three changes how many notes there are. And the last two don't change how much a note swallows, summed over all its colours.

:::{prf:algorithm} One line, at any height
:label: ftm-lines-alg

**Input:** a record of HITRAN, the temperature $T$ and the pressure $p$.

1. Read the numbers of the record ([Step 1](#ftm-lines-step-1)).
2. Take the strength from 296 K to $T$ ([Step 2](#ftm-lines-step-2)).
3. Get the two widths, one from collisions and one from speed ([Step 3](#ftm-lines-step-3)).
4. Move the line a little, and spread its strength over its width ([Step 4](#ftm-lines-step-4)).

**Output:** where the line is, how strong it is, and how wide.
:::

(ftm-lines-steps)=
## Step by step

(ftm-lines-step-1)=
### Step 1: Read a record

HITRAN keeps each line in 160 characters, a format from the days when disks were small. There are no spaces between some of the numbers, so you have to know where each one starts.

::::{figure}
:label: fig-ftm-lines-record

:::{anywidget} figures/lines.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "The 160 characters of the record of one line of methane, coloured by field. The chosen field is explained below the record, for example the strength, 5.45 times ten to the minus 21 centimetres per molecule at 296 kelvin"
}
:::

Tap a coloured field to see what it means.
::::

You need seven of these numbers. For our line they are:

| Number | Symbol | Our line | In words |
|:--|:--|--:|:--|
| place | $\nu_0$ | 4315.684704 cm⁻¹ | the colour, in a vacuum and at rest |
| strength | $S_{\text{ref}}$ | 5.450 × 10⁻²¹ cm | how much it absorbs at 296 K, summed over its colours |
| lower energy | $E''$ | 62.8782 cm⁻¹ | what the molecule must have before it can absorb |
| width in air | $\gamma_{\text{air}}$ | 0.0670 cm⁻¹ atm⁻¹ | half the width, for 1 atm of air at 296 K |
| width in methane | $\gamma_{\text{self}}$ | 0.084 cm⁻¹ atm⁻¹ | the same in pure methane |
| heat exponent | $n$ | 0.81 | how the width changes with heat |
| shift | $\delta$ | −0.006718 cm⁻¹ atm⁻¹ | how far pressure pushes the line |

The strength has a strange unit. You can read "cm per molecule" as an area times a width: cm² per molecule, times cm⁻¹ of spectrum. It's the total shadow of a molecule at this line, all its colours added up.

The record also says what the molecule does. The four digits `0 0 1 1` count the quanta of its four vibrations after the light is gone: one in the third and one in the fourth. So the light sets off *two* vibrations at once. Of the 100 strongest lines of our window, 99 do that: 38 set off this pair, and 61 the first and the fourth. A molecule rarely does two things at once, so these lines are much weaker than those of a single vibration, which sit further in the infrared, at 3.3 and 7.7 µm.

**How many lines do you need?** Few lines do most of the work. Of the 125,509 lines, 342 hold half of the strength, 3,904 hold 90 % and 23,911 hold 99 %.

(ftm-lines-step-2)=
### Step 2: Heat moves the strength

A molecule can only absorb at a line if it's in the state where that line starts, with an energy $E''$. In cold air most molecules turn slowly and sit in states with a low energy. In warm air more of them are higher up. So the strength of a line follows the share of molecules that are in its lower state:

$$
\begin{aligned}
S(T) &= S_{\text{ref}} \; \frac{Q(T_{\text{ref}})}{Q(T)} \; e^{-c_2 E'' \left( \frac{1}{T} - \frac{1}{T_{\text{ref}}} \right)} \; r(T)
\end{aligned}
$$ (ftm-lines-eq-strength)

with $T_{\text{ref}} = 296$ K and $c_2 = hc / k_B = 1.4388$ cm K. Piece by piece:

- **The exponential** is Boltzmann's factor. The larger $E''$, the more the line gains when it gets warm.
- **$Q(T)$** is the partition sum. It counts how many states the molecules spread over. In warm air there are more, so each one gets a smaller share. For methane in our atmosphere $Q$ grows almost exactly like $T^{3/2}$.
- **$r(T)$** is what light gives back by pushing excited molecules down again,

$$
\begin{aligned}
r(T) &= \frac{1 - e^{-c_2 \nu_0 / T}}{1 - e^{-c_2 \nu_0 / T_{\text{ref}}}}
\end{aligned}
$$ (ftm-lines-eq-emitted)

At 2.3 µm this is 1 to nine digits. We only write it down because at longer waves it isn't.

**Check the units.** $c_2$ is in cm K and $E''$ in cm⁻¹, so $c_2 E'' / T$ has no unit.

**Check the number.** At 220 K our line has $c_2 E'' \left( \frac{1}{220} - \frac{1}{296} \right) = 0.106$, and $e^{-0.106} = 0.90$. The partition sums give $(296 / 220)^{3/2} = 1.56$. Together the line is 1.41 times as strong as at 296 K.

::::{figure}
:label: fig-ftm-lines-heat

:::{anywidget} figures/lines.mjs
:css: figures/start.css

{
  "figure": "heat",
  "alt": "The strength of 1500 lines of methane relative to 296 kelvin against their lower energy, on a log scale. At 220 kelvin the dots fall along a straight line, from 1.57 at zero energy, through 1 near 270 per centimetre, down to 0.1 near 1600"
}
:::

Cool the air and warm it up. The figure shows the 1,500 strongest lines of TROPOMI's window.
::::

On this scale all the lines sit on one straight line, and heat tilts it. There is a point where the two effects cancel. Take the logarithm of [](#ftm-lines-eq-strength), use $Q \propto T^{3/2}$, and ask where a small change of $T$ does nothing:

$$
\begin{aligned}
\frac{\partial \ln S}{\partial T} &= \frac{c_2 E''}{T^2} - \frac{3}{2 T} = 0 \\
E''_\star &= \frac{3 T}{2 c_2}
\end{aligned}
$$ (ftm-lines-eq-calm)

At 220 K that's 229 cm⁻¹. Lines below it get weaker when the air warms up, and lines above it get stronger. For 10 K more at 220 K:

| Lines with $E''$ of | Change in strength |
|:--|--:|
| 0 to 100 cm⁻¹ | −5.2 % |
| 200 to 300 cm⁻¹ | +0.4 % |
| 800 to 900 cm⁻¹ | +18 % |
| 1400 to 1500 cm⁻¹ | +40 % |
| all lines of TROPOMI's window | −0.9 % |

The last row is good news. The sum over many lines moves much less than the lines do, because what one line loses another one gains. Over the whole range from 1.54 to 2.5 µm it changes by less than 0.4 % between 200 and 310 K. So a sensor that adds up a whole band feels the temperature of the air only a little. A sensor that looks at a single line does, and it can choose a line near $E''_\star$ to be left in peace.

:::{tip} Heat as information
What's a nuisance here is a thermometer elsewhere. If two lines aren't black, the ratio of their absorptions depends only on $T$, once you know their $E''$. That's how people take the temperature of a flame with a laser.
:::

(ftm-lines-step-3)=
### Step 3: Two widths

A line would be infinitely sharp if molecules stood still and were left alone. They do neither.

**Collisions.** Every bump cuts the ringing short, and a short ring can't have a sharp pitch. Half of the width at half of the height is

$$
\begin{aligned}
\gamma(p, T) &= \gamma_{\text{air}} \; p \, \left( \frac{T_{\text{ref}}}{T} \right)^{n}
\end{aligned}
$$ (ftm-lines-eq-collisions)

Twice the pressure means twice the bumps and twice the width. In pure methane you'd use $\gamma_{\text{self}}$, but at 1.9 ppm a methane molecule practically only meets nitrogen and oxygen.

**Speed.** The molecules fly in all directions with a spread of speeds of $\sqrt{RT/M}$, some 380 m/s, and each one sees its own Doppler shift. Together they make a bell with the standard deviation

$$
\begin{aligned}
\sigma_D(T) &= \frac{\nu_0}{c} \sqrt{\frac{R \, T}{M}}
\end{aligned}
$$ (ftm-lines-eq-speed)

To compare it with $\gamma$ we take half of its width at half of its height too, which is $\sqrt{2 \ln 2} \, \sigma_D = 1.18 \, \sigma_D$.

**Check the numbers.** In the lowest layer $\gamma = 0.067 \times 0.942 \times 1.03 = 0.065$ cm⁻¹. For the speed, $380 / (3 \times 10^8) \times 4316 = 0.0055$ cm⁻¹, and 1.18 times that is 0.0065 cm⁻¹. Collisions win by a factor of ten.

::::{figure}
:label: fig-ftm-lines-widths

:::{anywidget} figures/lines.mjs
:css: figures/start.css

{
  "figure": "widths",
  "alt": "Half widths of the line against height, on a log scale. The width from collisions falls from 0.065 per centimetre near the ground to below 0.0001 at 50 kilometres. The width from the speed stays near 0.006 at every height. They cross at 19 kilometres"
}
:::

Point at a height.
::::

The width from collisions falls with the pressure, by a factor of 1,000 up to 50 km. The width from the speed hardly changes, because the temperature hardly does. They cross at **19 km**. Below that, where most of the methane is, collisions write the shape of the line, and above it the speed does. In between you need both, and [7.2](#ftm-voigt-tables) puts them together.

(ftm-lines-step-4)=
### Step 4: A small push, and the same area

Pressure also moves the line, to $\nu_0 + \delta \, p$. For our line that's −0.006 cm⁻¹ at the ground, a tenth of its half width. It's small, and it's the reason why the lines of a tall column are slightly lopsided.

Now spread the strength over the width. The cross-section of one line is

$$
\begin{aligned}
k(\nu) &= S(T) \; V(\nu - \nu_0 - \delta p) \\
\int V(\nu) \, \mathrm{d}\nu &= 1
\end{aligned}
$$ (ftm-lines-eq-shape)

where $V$ is a shape with area one. So the area under a line is its strength, *whatever the pressure is*. If collisions make it wider, it has to get lower.

::::{figure}
:label: fig-ftm-lines-levels

:::{anywidget} figures/lines.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "The cross-section of one line at five heights on a log scale. At the ground it's low and wide, with a peak of 2.8 times ten to the minus 20 square centimetres. At 30 kilometres it's a sharp peak 19 times higher, and it falls off quickly to the sides"
}
:::

Go up, and then look at the neighbours too.
::::

| Height | Pressure | From collisions | From speed | Peak |
|--:|--:|--:|--:|--:|
| 0.5 km | 0.94 atm | 0.065 cm⁻¹ | 0.0065 cm⁻¹ | 2.8 × 10⁻²⁰ cm² |
| 5 km | 0.53 atm | 0.040 | 0.0062 | 5.1 × 10⁻²⁰ |
| 12 km | 0.19 atm | 0.017 | 0.0057 | 1.4 × 10⁻¹⁹ |
| 20 km | 0.05 atm | 0.0047 | 0.0057 | 3.4 × 10⁻¹⁹ |
| 30 km | 0.01 atm | 0.0010 | 0.0058 | 5.2 × 10⁻¹⁹ |

With its neighbours you see why this matters. Near the ground the lines run into each other, and the gaps between them fill up. At 30 km they stand apart like the teeth of a comb.

:::{important} What to take along
Pressure makes a line lower and wider and leaves its area alone. Heat changes its area, up for some lines and down for others.
:::

Does the same area mean the same light lost? Only if the gas is thin. A tall, narrow line goes black in its middle, and then the rest of its strength is wasted. A wide one keeps working on its flanks. So the methane near the ground takes *more* light than the same methane high up, and we'll put numbers on that in [7.2](#ftm-voigt-tables).

(ftm-lines-doubt)=
## How sure are these numbers?

The record carries its own error bars, as one digit per number. For our window they are almost the same for every line:

| Number | Digit | Its error |
|:--|:-:|:--|
| place | 4 | 0.0001 to 0.001 cm⁻¹ |
| strength | 4 | 10 to 20 % |
| width in air | 5 | 5 to 10 % |
| heat exponent | 4 | 10 to 20 % |
| shift | 4 | 0.0001 to 0.001 cm⁻¹ atm⁻¹ |

Look at the second row. HITRAN only promises the strengths to 10 or 20 %, line by line. Methane satellites are asked to be right to about 1 %. In [7.3](#ftm-line-by-line) we send these errors all the way through to the methane, and find out what a satellite can live with.

(ftm-lines-code)=
## The code

The laws of this page are a few lines of JAX. The block has our record in it, so it runs without a download:

:::{dropdown} One record, at any height
```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# one line of methane as HITRAN stores it, 160 characters
record = (
    " 61 4315.684704 5.450E-21 1.772E+00.06700.084   62.87820.81-.006718"
    "    0 0 1 1 1F2    0 0 0 0 1A1    3A1  8         3A2  1     "
    "445544736151161415    35.0   35.0"
)
read = lambda a, b: float(record[a:b])
nu0, S_ref, gamma_air = read(3, 15), read(15, 25), read(35, 40)
E_low, n, delta = read(45, 55), read(55, 59), read(59, 67)

T_REF, C2 = 296.0, 1.4387768775     # K, cm K
LIGHT, R, M = 299792458.0, 8.314462618, 16.0313e-3  # m/s, J/mol/K, kg/mol


def line(T, p):                     # K, atm
    """Strength, place, and the two half widths of the line."""
    Q = (T_REF / T) ** 1.5          # good to 0.5 % for methane between 200 and 310 K
    heat = jnp.exp(-C2 * E_low * (1 / T - 1 / T_REF))
    emitted = jnp.expm1(-C2 * nu0 / T) / jnp.expm1(-C2 * nu0 / T_REF)
    S = S_ref * Q * heat * emitted                      # cm per molecule
    gamma = gamma_air * p * (T_REF / T) ** n            # cm⁻¹
    speed = nu0 / LIGHT * jnp.sqrt(2 * jnp.log(2) * R * T / M)  # cm⁻¹
    return S, nu0 + delta * p, gamma, speed


for name, T, p in (("ground", 284.95, 0.9423), ("12 km ", 216.7, 0.1910)):
    S, at, gamma, speed = line(T, p)
    print(f"{name}: S = {S:.2e} cm, ν = {at:.4f} cm⁻¹,",
          f"collisions {gamma:.4f}, speed {speed:.4f} cm⁻¹")

# how much stronger does the line get for each kelvin?
print(f"{100 * jax.grad(lambda T: jnp.log(line(T, 0.2)[0]))(220.0):.2f} % per kelvin")
```
:::

It prints 5.70 × 10⁻²¹ cm for the lowest layer and 7.78 × 10⁻²¹ cm at 12 km, where the exact partition sums give 5.71 and 7.81. For the exact ones, and for all the other lines, use HAPI [@hapi2016], HITRAN's own Python library. `hapi.fetch` downloads a range of lines and `hapi.partitionSum` has the sums of every gas. We checked our strengths against HAPI's for all 125,509 lines at 220 K, and they agree to about 1 part in 10,000.

(ftm-lines-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| each line stands alone | lines sit almost on top of each other and the pressure is high | a crowd that is narrower than the sum of its lines | line mixing, which HITRAN has for some bands |
| one width for all speeds | the spectrum is very good | a small wave in what's left after a fit, near the middle of each line | shapes that know the speed, beyond Voigt. HITRAN has the numbers for some bands |
| the list is complete | the gas is hot, as in a flare | light that is missing where no line is listed | a list for hot gas, HITEMP |
| the usual mix of isotopes | methane from another source | a small error, since HITRAN's strengths have Earth's mix built in | fit the isotopologues one by one |
| the numbers are right | always, to some percent | the same share of error in the gas | [7.3](#ftm-line-by-line) |

If you remember one thing: **pressure changes the shape of a line and heat changes its size, and the list has the numbers for both.**

Next, in [7.2](#ftm-voigt-tables), we give every line its shape, add up thousands of them, and store the sum in a table.

(ftm-lines-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\nu$, $\nu_0$ | a wavenumber, and the listed place of a line | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $S(T)$, $S_{\text{ref}}$ | the strength of a line, and its value at 296 K | $\mathbb{R}_{>0}$ | cm per molecule |
| $T$, $T_{\text{ref}}$ | temperature, and HITRAN's 296 K | $\mathbb{R}_{>0}$ | K |
| $p$ | pressure | $\mathbb{R}_{>0}$ | atm |
| $E''$ | the energy of the lower state | $\mathbb{R}_{\geq 0}$ | cm⁻¹ |
| $E''_\star$ | the energy at which heat does nothing | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $c_2$ | $hc / k_B$, the second radiation constant | 1.4388 | cm K |
| $Q(T)$ | the partition sum | $\mathbb{R}_{>0}$ | — |
| $r(T)$ | the correction for light that is given back | $\mathbb{R}_{>0}$ | — |
| $\gamma$ | half width from collisions | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $\gamma_{\text{air}}$, $\gamma_{\text{self}}$ | the same for 1 atm, in air and in pure methane | $\mathbb{R}_{>0}$ | cm⁻¹ atm⁻¹ |
| $n$ | how the width changes with heat | $\mathbb{R}$ | — |
| $\delta$ | the shift with pressure | $\mathbb{R}$ | cm⁻¹ atm⁻¹ |
| $\sigma_D$ | the standard deviation from the speed | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $c$, $R$, $M$ | the speed of light, the gas constant, the molar mass | $\mathbb{R}_{>0}$ | m s⁻¹, J mol⁻¹ K⁻¹, kg mol⁻¹ |
| $k(\nu)$ | the cross-section | $\mathbb{R}_{\geq 0}$ | cm² per molecule |
| $V(\nu)$ | the shape of a line, with area one | $\mathbb{R}_{\geq 0}$ | cm |

:::

:::{dropdown} Words

- **Line**: a narrow range of colours that a molecule absorbs.
- **Cross-section**: the shadow that one molecule throws at one colour, as an area.
- **Lower state**: how the molecule turns and vibrates before it takes the light.
- **Partition sum**: how many states the molecules spread over, each weighed by its Boltzmann factor.
- **Broadening**: whatever makes a line wider than nature left it.
- **Isotopologue**: the same molecule with a heavier or lighter atom in it, such as ¹³CH₄.
- **HITRAN**: a public list of the lines of many gases. **HAPI** is its Python library.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-spectroscopy/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-spectroscopy).
