---
title: "31.3 · Isotopes: microbes, fossil gas or fire?"
subtitle: "Follow the methane · the whole globe"
short_title: "31.3 Isotopes"
description: "Microbes make light methane and gas fields heavy methane. The air has become lighter since 2007, so microbes gave 61 Tg a year more, 88 percent of the rise. But how much fossil gas there is in all stays uncertain by 60 Tg."
label: "ftm-isotopes"
date: "2027-01-02"
keywords: ["methane", "isotopes", "carbon-13", "source signature", "fractionation", "isotopic disequilibrium"]
---

+++ {"part": "abstract"}

Carbon comes in a light and a heavy kind. Microbes leave more of the heavy one behind than gas fields do, and fires leave the least. So the mix in the air says who made the methane. Since 2007 the air has become lighter while the level rose. We put both kinds of carbon into the box of 31.1 and fit two taps to the record. Microbes let out 61 Tg a year more in 2020 to 2024 than in 2001 to 2006, and fossil gas 9 Tg more. So microbes made 88 % of the rise (79 to 96 %), if the drain stayed as it was. The totals are much less sure: 215 Tg of fossil gas, give or take 60. Most of that comes from a single number, how much the drain prefers light carbon.

+++

(ftm-isotopes-problem)=
## The problem

In [31.1](#ftm-one-box) we found that the world's tap opened by 71 Tg a year since the pause of 2000 to 2006. In [31.2](#ftm-two-boxes) we found that both halves of the planet took part. But who did it? Gas fields, cows, rice, landfills, swamps, fires?

It matters. A gas field can be fixed with a wrench. A swamp that gives more because it's warmer can't.

The level can't say. A molecule of methane is a molecule of methane. Or is it? About one carbon atom in a hundred is a little heavier than the others. And living things are picky.

If you've worked with water masses, you know the trick. You can't see where a parcel of water came from. But it has a temperature and a salinity, and if you know the end members, you can say how much of each went in. Here the end members are kinds of sources, and the tracer is heavy carbon.

**Did microbes, fossil gas or fires make the methane rise?**

### Running example: the same flasks, weighed

NOAA's flasks go to the University of Colorado, where a mass spectrometer counts the heavy carbon [@michel2024]. We use the yearly means from 2000 to 2025, together with the level.

(ftm-isotopes-idea)=
## The idea

**ELI5: three paints and one bucket.** Blue, red and white run into the same bucket. You don't see who pours, only the colour. If the bucket turns bluer while it fills up, somebody is pouring more blue. But the drain also has a favourite colour. It lets blue through a bit more easily. So the bucket is always redder than what was poured in, and you must know by how much.

:::{prf:algorithm} Who opened the tap?
:label: ftm-isotopes-alg

**Input:** yearly levels, yearly $\delta$, the mark of each kind of source, and the fires from satellites.

1. Follow two gases in the box: all methane, and the heavy part of it ([Step 2](#ftm-isotopes-step-2)).
2. Find the taps of microbes and fossil gas, year by year, that give both records ([Step 3](#ftm-isotopes-step-3)).
3. Draw new marks, a new lifetime and a new taste of the drain, and do it again, 300 times ([Step 4](#ftm-isotopes-step-4)).
4. Report the change, and be modest about the totals.
:::

(ftm-isotopes-paints)=
## Three paints

(ftm-isotopes-step-1)=
### Step 1: Mix your own air

We count heavy carbon against a standard, in parts per thousand, and call it $\delta$:

$$
\delta = \left( \frac{R_\text{sample}}{R_\text{standard}} - 1 \right) \times 1000
$$

$R$ is heavy carbon over light carbon. All methane is below the standard, so $\delta$ is negative. More negative is lighter.

| Made by | $\delta$, ‰ | Why |
|---|---|---|
| microbes: swamps, cows, rice, waste | −61.7 | they prefer light carbon, which costs them less energy |
| fossil gas and coal | −44.8 | cooked deep down, where heat is less picky |
| fires | −24.3 | they burn what's there |

The mix has the mean of the three, each with its weight. Then comes the drain. All in all it takes light methane 0.6 % faster, so what stays behind is heavier by about $\varepsilon_s$ = 6.3 ‰ [@schwietzke2016]:

$$
\delta_\text{air} \approx \frac{\sum_k E_k\,\delta_k}{\sum_k E_k} + \varepsilon_s
$$

::::{figure}
:label: fig-ftm-isotopes-mix

:::{anywidget} figures/isotopes.mjs
:css: figures/start.css

{
  "figure": "mix",
  "alt": "Three sliders for microbes, fossil gas and fires, as circles on a line of heavy carbon at minus 62, minus 45 and minus 24. Their mean is at minus 53.9, and the air settles six steps to the right of it at minus 47.9, near the measured minus 47.7"
}
:::

The size of a circle is its tap. The purple mark is the air of 2025.
::::

Play with it for a minute, and you'll see two problems. One: pull microbes up and fires up together, and the air doesn't change. Three paints and one colour leave one thing open. We close it with satellites, which see how much burns. Two: everything hangs on that 6.3.

(ftm-isotopes-step-2)=
### Step 2: The box with two gases

That formula holds once everything has settled. Ours hasn't. So we follow the heavy part $H$ as a gas of its own in the same box, with a drain that's a little slower:

$$
\begin{aligned}
\frac{\mathrm{d}B}{\mathrm{d}t} &= \sum_k E_k - \frac{B}{\tau} \\
\frac{\mathrm{d}H}{\mathrm{d}t} &= \sum_k E_k \Big(1 + \frac{\delta_k}{1000}\Big) \\
&\quad - \frac{H}{\tau} \Big(1 - \frac{\varepsilon_s}{1000}\Big)
\end{aligned}
$$

Why bother? Because $\delta$ has its own clock. Let 30 Tg more come in from one day on, and watch.

::::{figure}
:label: fig-ftm-isotopes-wait

:::{anywidget} figures/isotopes.mjs
:css: figures/start.css

{
  "figure": "wait",
  "alt": "Heavy carbon after 30 Tg a year more, from microbes or from gas fields. With microbes it falls fast, goes past where it settles, and comes back. With gas fields it climbs slowly, and is halfway after eleven years"
}
:::

The second button shows the level, which is the same for both.
::::

The level is halfway after 6.3 years, whoever poured. But $\delta$ is halfway after 3 years with microbes, and after 11 with gas fields. With microbes it even goes too far, and then comes back. Pieter Tans worked this out in 1997, and it has fooled people since [@tans1997]. If you take each year as if the air had settled, you put the blame on the wrong year.

(ftm-isotopes-who)=
## Who poured?

(ftm-isotopes-step-3)=
### Step 3: The record

::::{figure}
:label: fig-ftm-isotopes-air

:::{anywidget} figures/isotopes.mjs
:css: figures/start.css

{
  "figure": "air",
  "alt": "Heavy carbon in the methane of the air from 2000 to 2025, measured and in the box. It is near minus 47.1 until 2008, falls to minus 47.8 in 2023, and then turns up a little"
}
:::

Dots are the flasks, and the line is the box with the taps that fit best.
::::

Until 2007 nothing much happens. Then the level climbs *and* the air becomes lighter, by 0.7 ‰. For two hundred years it had been the other way round: more methane, heavier carbon, because we dug up gas and coal. Lighter means that something light is being added. That's microbes.

Now we fit. Each year has two unknowns, microbes and fossil gas. The fires come from satellites, plus 10 Tg for wood and dung that people burn at home.

::::{figure}
:label: fig-ftm-isotopes-taps

:::{anywidget} figures/isotopes.mjs
:css: figures/start.css

{
  "figure": "taps",
  "alt": "The taps of microbes and fossil gas from 2000 to 2025, with ranges, and the fires. Microbes go from about 290 to 369 Tg a year in 2021 and back to 344. Fossil gas stays between 205 and 226. EDGAR counts about half as much fossil gas"
}
:::

Press "the growth" to see how each tap changed.
::::

| Tg a year | 2001–2006 | 2020–2024 | Change |
|---|---|---|---|
| microbes | 298 (247 to 349) | 360 (303 to 416) | **+61** (54 to 69) |
| fossil gas | 215 (154 to 275) | 223 (155 to 285) | **+9** (2 to 15) |

(We start in 2001 here, and not in 2000, because the first year of a fit is its weakest.)

**Microbes made 88 % of the rise** (79 to 96 %). Michel and others come to the same view with the same flasks and two boxes. They raise microbes in steps: 14 Tg in 2008, 22 more in 2014 and 32 more in 2020 [@michel2024].

But isotopes only say *microbes*. They don't tell a cow from a swamp. EDGAR, which counts herds, rice fields and waste, has those three up by 36 Tg until 2024. Our microbes are up by more, so some of it may be swamps. That's a guess, and it takes a map to check.

(ftm-isotopes-step-4)=
### Step 4: What we don't know

Look at the table again. The changes are sharp and the totals are blurred. We asked each doubt by itself how much it costs.

::::{figure}
:label: fig-ftm-isotopes-doubts

:::{anywidget} figures/isotopes.mjs
:css: figures/start.css

{
  "figure": "doubts",
  "alt": "How much each doubt alone moves the fossil tap. For its size the taste of the drain counts most, 23 Tg, then the lifetime with 16, and the amount of fire and the mark of microbes with 13 each. For its growth all of them stay below 3 Tg"
}
:::

Orange: how much fossil gas there is. Blue: how much it grew.
::::

The worst one is the taste of the drain. It's known as 6.3 ‰, give or take 0.8, and that alone moves the fossil tap by 23 Tg. And there may be worse ones that we didn't draw. Cows eat more maize than they used to, and that makes their methane heavier. If the marks drift, the change isn't safe either.

Look also at the dashed line in the figure before. EDGAR's count of fossil gas goes from 90 to 119 Tg, and the isotopes want about 215. Two honest methods, and a factor of two. They don't agree on the growth either: EDGAR has 25 Tg more since 2001–2006, and the isotopes 2 to 15. Schwietzke and others found the same gap in 2016 [@schwietzke2016]. Some of it is gas that seeps out of the ground by itself, which EDGAR doesn't count. For the rest there's no agreement.

Does our error bar hold? We made 100 worlds with taps that we know, and ran the same fit. The range that should hold the truth in 90 % of them held it in 84 for the total and in 89 for the change. So for the totals, think of the bar as a little wider.

(ftm-isotopes-step-5)=
### Step 5: The turn of 2023

One last look at the end of the record. In 2024 and 2025 the air became heavier again. Are the microbes slowing down? Or is this just the overshoot of Step 2, which comes back by itself?

::::{figure}
:label: fig-ftm-isotopes-turn

:::{anywidget} figures/isotopes.mjs
:css: figures/start.css

{
  "figure": "turn",
  "alt": "Heavy carbon until 2025 with the taps that fit, and with the taps of 2020 to 2022 kept as they were. With the kept taps it falls on to minus 47.87. The record turns up to minus 47.72"
}
:::

If nothing had changed after 2022, the blue line says what we'd have seen.
::::

With the same taps, $\delta$ would have gone on falling to −47.87 ‰. The flasks have −47.72. That's 0.15 ‰ apart, five times the error that we give a year. So it isn't an echo. **The tap of microbes did close a little after 2021–2022**, by about 25 Tg. Those were three La Niña years in a row, with much rain over tropical Africa, and wet swamps are a good explanation. But a box can't prove it.

(ftm-isotopes-code)=
## The code

The box with two gases, and the two taps that keep a given level and $\delta$ in balance. This block runs on its own.

:::{dropdown} Two gases in one box
```python
import diffrax as dfx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

TG, TAU, TASTE = 2.75, 9.1, 6.3               # Tg for a ppb; years; permil
MARKS = jnp.array([-61.7, -44.8, -24.3])      # microbes, fossil gas, fires


def box(t, y, taps):
    """All methane and its heavy part   [Tg/yr]."""
    mass, heavy = y
    return (taps.sum() - mass / TAU,
            (taps * (1 + MARKS / 1000)).sum() - heavy / TAU * (1 - TASTE / 1000))


def run(level, delta, taps, years):
    """The level   [ppb] and delta   [permil] at each time in `years`."""
    start = (TG * level, TG * level * (1 + delta / 1000))
    mass, heavy = dfx.diffeqsolve(dfx.ODETerm(box), dfx.Tsit5(), 0.0, years[-1], 0.1, start,
                                  taps, saveat=dfx.SaveAt(ts=years)).ys
    return mass / TG, 1000 * (heavy / mass - 1)


def split(level, delta, fires):
    """Microbes and fossil gas of an air that has settled   [Tg/yr]."""
    total = TG * level / TAU
    poured = 1000 * ((1 + delta / 1000) * (1 - TASTE / 1000) - 1)
    rest, have = total - fires, total * poured - fires * MARKS[2]
    fossil = (have - rest * MARKS[0]) / (MARKS[1] - MARKS[0])
    return jnp.array([rest - fossil, fossil, fires])


taps = split(1774.0, -47.1, 28.0)
print("taps of 2000 to 2006 (microbes, fossil gas, fires):", taps.round(0))
years = jnp.array([3.0, 6.0, 12.0, 24.0, 60.0])
for name, more in dict(microbes=jnp.array([30.0, 0, 0]), fossil=jnp.array([0, 30.0, 0])).items():
    level, delta = run(1774.0, -47.1, taps + more, years)
    print(f"30 Tg more from {name:8s}: level {level.round(0)}, delta {delta.round(2)}")
```
:::

(ftm-isotopes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one mark for each kind | two swamps, or two gas fields, can differ by 10 ‰ and more | a tap with the wrong name | maps of marks, and a globe |
| marks don't change | feeds change, and new gas fields open | a slow drift of the taps | measure them again |
| the drain is always the same | less OH also makes the air a bit lighter at first | microbes that aren't there | [31.4](#ftm-leaks-or-oh) |
| fires are what satellites see | small fires | 10 Tg more fire means 22 Tg less fossil gas and 12 Tg more microbes | add a doubt, as we did |
| the air is one box | the gap between the halves | nothing bad for the total | two boxes, with $\delta$ in each |

If you remember one thing: **the air became lighter while it filled up, so microbes did most of it. Isotopes are good at change and bad at totals.**

Next: we kept the drain fixed on this page. What if it wasn't the tap at all? That's [31.4](#ftm-leaks-or-oh).

(ftm-isotopes-words)=
## Words and symbols

:::{dropdown} Words

- **$\delta$**: how much heavy carbon there is compared with a standard, in ‰. For methane usually written δ¹³C-CH₄.
- **Mark, or signature $\delta_k$**: the $\delta$ of what source $k$ lets out.
- **$E_k$**: the tap of kind $k$, in Tg a year.
- **$B$, $H$**: the mass of all methane, and its heavy part in the same units.
- **$\varepsilon_s$**: how much the drain prefers light carbon, in ‰. The word for it is fractionation.
- **$\tau$**: the lifetime, 9.1 years.
- **End member**: a pure source in a mix, as in a diagram of temperature and salinity.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-boxes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-boxes). The flasks are from NOAA GML and the University of Colorado (Michel and others, [doi:10.15138/9p89-1x02](https://doi.org/10.15138/9p89-1x02), CC0), averaged by hemisphere in [S. Pandey's two-box model](https://github.com/sudshu/methane-2-box-model). Fires are from GFED and the count of sources from EDGAR, both as gathered by [Indicators of Global Climate Change](https://github.com/ClimateIndicator).
