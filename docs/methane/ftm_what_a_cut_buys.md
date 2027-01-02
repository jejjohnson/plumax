---
title: "31.5 · What a cut buys: forcing, GWP and the delay"
subtitle: "Follow the methane · the whole globe"
short_title: "31.5 What a cut buys"
description: "A tonne of methane counts as 79 tonnes of CO₂ over 20 years and 26 over 100. Cutting people's methane by 30 percent until 2030 lowers the air by 309 ppb in 2040, and cools the planet by about 0.1 °C in 2050, or 0.15 against a tap that keeps rising."
label: "ftm-what-a-cut-buys"
date: "2027-01-02"
keywords: ["methane", "global warming potential", "radiative forcing", "climate response", "Global Methane Pledge", "emission cuts"]
---

+++ {"part": "abstract"}

We follow a cut from the tap to the thermometer. A tonne of methane pushes on the climate more than a hundred times as hard as a tonne of CO₂, but it's mostly gone after twenty years. So it counts as 79 tonnes of CO₂ if you look 20 years ahead, and as 26 if you look 100. Then we cut people's methane by 30 % until 2030, as many countries have promised. The level is 309 ppb lower in 2040 than without, and the planet is 0.06 °C cooler then and 0.10 °C in 2050, against a tap that stays as it is. Against one that keeps rising it's 0.15 °C. The air would show such a cut by 2027. And our one station of 1,500 kg/h counts as much as 236,000 cars over 20 years, or 85,000 over 100.

+++

(ftm-what-a-cut-buys-problem)=
## The problem

We know how the planet's methane works now. There's a tap, a drain and nine years ([31.1](#ftm-one-box)). We know that the tap opened, most likely through microbes ([31.3](#ftm-isotopes), [31.4](#ftm-leaks-or-oh)).

Now somebody wants to close a part of it. That could be one leaking station, or 160 countries that promised to cut 30 % by 2030. They all ask the same: what do I get, and when?

The usual answer is a single number: "a tonne of methane is 28 tonnes of CO₂". Or 80, or 84, depending on who you ask. Those numbers hide a choice, and a delay. We take the long way: from the tap to the level, from the level to the push, from the push to the temperature.

If you know the ocean's part in climate, the last step is familiar. The mixed layer warms within a few years, and the deep ocean takes centuries.

**What does a cut of methane buy, and how long do I have to wait for it?**

### Running example: a pledge, and a station

For the world we take the promise of 2021: people's methane 30 % lower by 2030. For one leak, the compressor station that we have followed through this series, with 1,500 kg/h.

(ftm-what-a-cut-buys-idea)=
## The idea

**ELI5: two blankets.** Somebody puts a blanket on your bed. One is thick, and it falls apart in the course of the night. The other is thin and stays for good. Which one is warmer? At midnight the thick one. In the morning it's hard to say. And if somebody throws a thin one on you every night, you end up under a mountain. That's CO₂. With methane you lie under the last few blankets only.

```text
 tap           Tg a year
  │   12 years
  ▼
 level         ppb
  │   at once
  ▼
 push          W/m²
  │   4 years for the top of the
  │   ocean, centuries for the deep
  ▼
 temperature   °C
```

:::{prf:algorithm} From a cut to a temperature
:label: ftm-what-a-cut-buys-alg

**Input:** a tap for each year, with the cut and without.

1. Run the box for both, and subtract the levels ([Step 3](#ftm-what-a-cut-buys-step-3)).
2. Times $5.7 \times 10^{-4}$ W/m² for each ppb: that's the push.
3. Run the push through the planet's own memory of heat ([Step 1](#ftm-what-a-cut-buys-step-1)).
4. Repeat with other lifetimes, pushes and climates. That's the range.
5. To compare with CO₂, say how many years you look ahead ([Step 2](#ftm-what-a-cut-buys-step-2)).
:::

(ftm-what-a-cut-buys-tonne)=
## One tonne

(ftm-what-a-cut-buys-step-1)=
### Step 1: Follow a tonne

Let one tonne of each gas go, and watch three things: what's left of it, how hard it pushes, and what it does to the temperature.

A tonne of methane fades with the 11.8 years of a puff. A tonne of CO₂ goes into the ocean and the plants, fast at first and then ever more slowly, and a fifth stays for thousands of years [@joos2013]. The push is what the gas holds back of the planet's heat, in watts per square metre. With methane we count its helpers too, because its remains make ozone, and water high up. That adds almost half.

The temperature comes from a simple planet with two memories, one of 3.4 years and one of 285 [@forster2021]:

$$
\begin{aligned}
\frac{\mathrm{d}T_k}{\mathrm{d}t} &= \frac{c_k\,F(t) - T_k}{d_k} \\
T &= T_1 + T_2
\end{aligned}
$$

::::{figure}
:label: fig-ftm-what-a-cut-buys-tonne

:::{anywidget} figures/what_a_cut_buys.mjs
:css: figures/start.css

{
  "figure": "tonne",
  "alt": "The warming by a tonne of each gas over a century. Methane peaks after about six years and has faded to a twentieth after sixty. The warming by carbon dioxide is hardly seen at the bottom, but it stays"
}
:::

One tonne of each, let go in year zero.
::::

Methane's warming peaks after six years. Even after fifty years, when nearly all of the gas is gone, the tonne has still warmed the planet ten times as much as a tonne of CO₂. That's the ocean, which keeps the heat.

(ftm-what-a-cut-buys-step-2)=
### Step 2: What's the price?

To trade one gas for the other you need one number. The usual one is the GWP. Add up the push of a tonne until year $H$, and divide by the same for CO₂:

$$
\text{GWP}(H) = \frac{\int_0^H F_{\text{CH}_4}(t)\,\mathrm{d}t}{\int_0^H F_{\text{CO}_2}(t)\,\mathrm{d}t}
$$

::::{figure}
:label: fig-ftm-what-a-cut-buys-price

:::{anywidget} figures/what_a_cut_buys.mjs
:css: figures/start.css

{
  "figure": "price",
  "alt": "How many tonnes of CO2 a tonne of methane counts for, against how many years you look ahead. By added push it falls from 117 to 79 after 20 years and 26 after 100. By the warming of the last year it falls faster, to 50 and 5"
}
:::

Pick how far you look ahead.
::::

| Years ahead | 20 | 50 | 100 |
|---|---|---|---|
| GWP, our small model | 79 | 45 | 26 |
| GWP, IPCC | 80 | – | 27 |
| GTP, our small model | 50 | 9.5 | 4.9 |
| GTP, IPCC | – | 10.4 | 4.7 |

So a tonne of methane is 79 or 26 or 5 tonnes of CO₂, and all of them are right. They answer different questions. **The number is a choice of how far you look, so always say which one you took.** (Gas from a field counts a little more, 82.5 and 29.8, because it ends up as new CO₂.)

And there's a deeper problem than the choice of years. A price for a tonne doesn't see whether a tap is opened or has always been open.

::::{figure}
:label: fig-ftm-what-a-cut-buys-flows

:::{anywidget} figures/what_a_cut_buys.mjs
:css: figures/start.css

{
  "figure": "flows",
  "alt": "Warming by a tap of methane and a tap of CO2 with the same price, open for a hundred years and then shut. Methane's warming rises fast and bends over, and falls by three quarters within thirty years after the end. That of CO2 climbs in a straight line, and stays"
}
:::

Two taps with the same GWP over 100 years, both shut in year 100.
::::

Same price, and very different lives. A steady tap of methane holds a nearly steady temperature. A steady tap of CO₂ makes it warmer every year. Shut both, and methane gives most of the warming back within a few decades. CO₂ keeps it.

(ftm-what-a-cut-buys-world)=
## The world's tap

(ftm-what-a-cut-buys-step-3)=
### Step 3: Four futures

The tap gives 609 Tg a year now. For people's part we take 369, the budget's mean for 2010 to 2019 [@saunois2025]. Today it's probably a bit more. We draw four futures: it keeps rising by 1 % a year as in the inventories, nothing changes, people cut 30 % by 2030, or they cut half. (We cut from today's tap. The pledge itself counts from 2020.)

::::{figure}
:label: fig-ftm-what-a-cut-buys-paths

:::{anywidget} figures/what_a_cut_buys.mjs
:css: figures/start.css

{
  "figure": "paths",
  "alt": "Methane until 2100 in four futures. If the tap keeps rising it passes 2,500 ppb. If nothing changes it still climbs, to 2,051. With 30 percent less from people by 2030 it falls to 1,582, and with half to 1,286"
}
:::

The last button has the warming, against a tap that stays as it is.
::::

| | 2030 | 2040 | 2050 | 2100 |
|---|---|---|---|---|
| level if nothing changes, ppb | 1,975 | 2,018 | 2,037 | 2,051 |
| level with the pledge, ppb | 1,888 | 1,710 | 1,635 | 1,582 |
| cooler with the pledge, °C | 0.01 | 0.06 | **0.10** | 0.13 |
| 9 in 10 | 0.00 to 0.01 | 0.04 to 0.10 | 0.06 to 0.16 | 0.08 to 0.22 |
| cooler with half, °C | 0.01 | 0.11 | 0.16 | 0.22 |

Look at the first row. Even if nothing changes, methane climbs by another 114 ppb. The tap opened faster than the tub could fill, and it's still catching up. The pledge has to beat that before it gains anything.

Is 0.10 °C much? The [people behind the pledge](https://www.ccacoalition.org/content/global-methane-pledge) say that it could avoid more than 0.2 °C by 2050. They compare it with a world where emissions go on rising, and that's only fair, because that's what they do. Against our rising tap we get 0.15 °C (0.09 to 0.24). So their promise lies near the top of our range, once you ask both the same question. **Before you compare two numbers for a cut, ask: compared with what?**

The extra methane in the air pushes with 0.57 W/m² today, a quarter of what CO₂ does. Count its helpers, and all else that methane changes, and the IPCC gets about 1.2, more than half of CO₂'s [@szopa2021]. So methane won't solve the problem alone. But it acts fast: about a tenth of a degree by 2050.

(ftm-what-a-cut-buys-step-4)=
### Step 4: Would we see it?

Say the countries report that they did it. Would the air agree? In 31.1 we made forecasts from every year since 1997, and noted how far off they usually were. A cut shows once it's clearly larger than that.

::::{figure}
:label: fig-ftm-what-a-cut-buys-seen

:::{anywidget} figures/what_a_cut_buys.mjs
:css: figures/start.css

{
  "figure": "seen",
  "alt": "How far the level falls below a world where nothing changes, for a cut of 30 percent and one of half, against twice the usual miss of a forecast. The pledge crosses it in 2027, with 15 ppb against 14"
}
:::

Above the dashed line the cut stands out.
::::

The pledge crosses the line in **2027**, about two years after it starts, when the level is 15 ppb lower than it would have been. By then the forecast is usually off by 7. It's a narrow win in 2027, and a clear one in 2028, with 33 ppb against 19. That's fast, and it's good news for anyone who wants to check a promise. But remember 31.4: the flasks would show that the level fell, and not why. A wet year in the Congo can eat a good part of it. For the *who* you need maps, and that's where the satellites come back in.

(ftm-what-a-cut-buys-step-5)=
### Step 5: And our station?

Back to one leak. 1,500 kg/h for a year are 13,149 tonnes of methane.

::::{figure}
:label: fig-ftm-what-a-cut-buys-leak

:::{anywidget} figures/what_a_cut_buys.mjs
:css: figures/start.css

{
  "figure": "leak",
  "alt": "A leak of 1,500 kilograms an hour for a year, as tonnes of CO2 on an axis in powers of ten. It counts as 1.08 million tonnes over 20 years, or 236,000 cars, and as 392,000 tonnes over 100 years, or 85,000 cars"
}
:::

Pick a leak, and how many days it lasts.
::::

At the prices for gas from a field, 29.8 and 82.5, it counts as 392,000 tonnes of CO₂ over 100 years, and 1.08 million over 20. That's as much as 85,000 or 236,000 cars put out in a year, at 4.6 tonnes each. And it's one pipe.

On the level of the whole planet it does 0.06 ppb, if it goes on for decades. Nobody will ever see that in a flask. That's the gap this series tries to close: a leak is huge next to a town and nothing next to the planet. You can only find it from close by, and only the sum of them counts.

(ftm-what-a-cut-buys-code)=
## The code

The price of a tonne, and a pledge, from the same few constants. This block runs on its own.

:::{dropdown} From a tonne to a price, and from a cut to a temperature
```python
import diffrax as dfx
import jax.numpy as jnp

AIR = 5.1352e18 / 0.02897                      # mol in the whole air
CH4 = (3.89e-4 + 1.4e-4 + 0.4e-4) / (AIR * 0.01604e-9)   # W/m2 for a kg: itself, ozone, water
CO2 = 1.33e-5 / (AIR * 0.04401e-9)
t = jnp.arange(0, 100.05, 0.1)                 # years
left = {"CH4": jnp.exp(-t / 11.8),
        "CO2": 0.2173 + 0.2240 * jnp.exp(-t / 394.4) + 0.2824 * jnp.exp(-t / 36.54)
               + 0.2763 * jnp.exp(-t / 4.304)}
for years in (20, 100):
    k = slice(0, years * 10 + 1)
    print(f"GWP over {years} years: {CH4 * jnp.trapezoid(left['CH4'][k]) / (CO2 * jnp.trapezoid(left['CO2'][k])):.0f}")

TG, LIFE, PUSH = 2.75, 9.13, 5.7e-4            # Tg for a ppb; years at 1,936 ppb; W/m2 for a ppb
SIZE, DELAY = jnp.array([0.444, 0.314]), jnp.array([3.42, 285.0])    # degC for a W/m2; years


def planet(time, y, cut):
    """The level with a cut and without   [ppb], and the two parts of the warming   [degC]."""
    level, warm = y
    tap = 609.5 - jnp.array([cut, 0.0]) * 369 * jnp.clip((time - 2025) / 5, 0, 1)
    life = LIFE * (level / 1936.3) ** 0.229
    return tap / TG - level / life, (SIZE * PUSH * (level[0] - level[1]) - warm) / DELAY


at = jnp.array([2030.0, 2040.0, 2050.0, 2100.0])
level, warm = dfx.diffeqsolve(dfx.ODETerm(planet), dfx.Tsit5(), 2025.0, 2100.0, 0.25,
                              (jnp.full(2, 1936.3), jnp.zeros(2)), 0.3, saveat=dfx.SaveAt(ts=at)).ys
for year, (a, b), w in zip(at, level, warm.sum(1)):
    print(f"{year:.0f}: {a:.0f} ppb with the pledge, {b:.0f} without, {w:+.2f} °C")
```
:::



(ftm-what-a-cut-buys-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| methane's push stays the same for each ppb | the level changes a lot | the last ppb counts a little less at high levels | the IPCC's formula, which bends |
| nature's tap stays as it is | swamps and thawing ground warm up | a cut that buys less than it should | a tap that follows the temperature |
| nothing else changes | cuts of coal also cut soot and other gases | a cooler or warmer answer than ours | a climate model with all of them |
| the planet has two memories | you ask for a region, or for rain | nothing: one number has no map | a real model of the climate |
| a tonne is a tonne | you add up CO₂ and methane over decades | a price that misleads | GWP*, or two separate sums |

If you remember one thing: **a cut of methane pays back within the time of a career, and you can see it in the air within a few years. What it's worth against CO₂ depends on how far you look.**

That's the planet as a few boxes. In [chapter 32](#ftm-ch32) it gets winds, seasons and a map.

(ftm-what-a-cut-buys-words)=
## Words and symbols

:::{dropdown} Words

- **Push, or radiative forcing $F$**: how much less heat leaves the planet because of a gas, in W/m².
- **GWP**: the push of a tonne, added up over some years, over that of a tonne of CO₂.
- **GTP**: the warming in one year, long after a tonne came out, over that of a tonne of CO₂.
- **$H$**: the number of years that you look ahead.
- **$c_k$, $d_k$**: how much each memory of the planet warms for a W/m², and how many years it takes. Here 0.44 and 0.31 °C, and 3.4 and 285 years.
- **Global Methane Pledge**: the promise of 2021, now by about 160 countries, to cut people's methane by 30 % from 2020 to 2030.
- **CO₂ equivalent**: tonnes of a gas times its GWP.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-boxes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-boxes). The level and the push of 2025 are from [Indicators of Global Climate Change 2025](https://github.com/ClimateIndicator/data) (CC BY 4.0) [@igcc2025]. The constants of CO₂, methane and the climate's response are from the IPCC's sixth report [@forster2021].
